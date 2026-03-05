# starter code by matus & o1-pro
import argparse
import datetime
import os
import time
import random
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import json

# We do not import numpy or scikit-learn, so we implement a naive k-means in pure PyTorch.
# If you prefer scikit-learn, you can adapt the code.

from datasets import load_dataset
import tiktoken

################################################################################
# 1. Command-line arg parsing
################################################################################

def parse_args():
    parser = argparse.ArgumentParser(description="Train multiple k-gram or sequence-based models on TinyStories and/or custom text files.")
    parser.add_argument("--input_files", nargs="*", default=None,
                        help="Optional list of text files to mix in as data sources. Each line is one example (up to block_size).")
    parser.add_argument("--tinystories_weight", type=float, default=0.5,
                        help="Probability of sampling from TinyStories if present. Default=0.5. (set to 0.0 to skip TinyStories).")
    parser.add_argument("--max_steps_per_epoch", type=int, default=None,
                        help="If set, each epoch ends after this many steps (for quick tests).")
    parser.add_argument("--num_inner_mlp_layers", type=int, default=1,
                        help="Number of (Linear->SiLU) blocks inside the k-gram MLP. Default=1.")
    parser.add_argument("--monosemantic_enabled", action="store_true",
                        help="(DISABLED BY DEFAULT) If set, run the monosemantic analysis.")
    parser.set_defaults(monosemantic_enabled=False)  # disable by default

    # Additional hyperparams to mitigate slow k-gram
    parser.add_argument("--kgram_k", type=int, default=3,
                        help="Sliding window size for k-gram MLP. Smaller can reduce memory usage. Default=3.")
    parser.add_argument("--kgram_chunk_size", type=int, default=1,
                        help="Process k-gram timesteps in micro-batches. Default=1.")

    parser.add_argument("--block_size", type=int, default=1024,
                        help="Maximum sequence length for each example. Default=1024.")

    # New arguments:
    parser.add_argument("--embed_size", type=int, default=1024,
                        help="Dimension of the embedding layer for LSTM, MLP, etc. Default=1024.")
    parser.add_argument("--prompt", type=str, default="Once upon a",
                        help="Prompt used for generation. Default='Once upon a'.")

    # Newly added device argument:
    parser.add_argument("--device_id", type=str, default="cuda:0",
                        help="Torch device identifier (default='cuda:0'). If CUDA is unavailable, fallback to 'cpu'.")

    # Added
    parser.add_argument("--file_name", type=str, default="loss_histories.json",
                        help="File name to store the results.")
    parser.add_argument("--save_dir", type=str, default="runs",
                    help="Directory to store checkpoints and logs.")
    parser.add_argument("--experiment_name", type=str, default=None,
                    help="Optional subdirectory name for this experiment.")
    parser.add_argument("--norm_type", type=str, default="pre",
                    help="Optional to change the Transformer as pre and post normalization.")
    parser.add_argument("--pos_encoding_type", type=str, default="absolute",
                    help="Optional to choose the type of positional embedding.")

    parser.add_argument("--train_frac", type=float, default=0.8,
                    help="Fraction of sequences used for training (rest is test). Default=0.8.")
    parser.add_argument("--num_transformer_blocks", type=int, default=4,
                    help="Number of transformer blocks.")

    args = parser.parse_args()
    return args


################################################################################
# 2. Data handling: entire sequences up to block_size => (seq_len, batch)
################################################################################

class MixedSequenceDataset(torch.utils.data.Dataset):
    """
    We store two lists of entire token sequences:
      - tinystories_seqs
      - other_seqs
    Each sequence is length <= block_size.

    During __getitem__, we randomly pick from one list or the other with probability p_tiny.
    Return that entire sequence as a 1D LongTensor.
    """
    def __init__(self, tinystories_seqs, other_seqs, p_tiny: float):
        super().__init__()
        self.tinystories_seqs = tinystories_seqs
        self.other_seqs = other_seqs
        self.p_tiny = p_tiny

        self.has_tinystories = (len(self.tinystories_seqs) > 0)
        self.has_other = (len(self.other_seqs) > 0)

        self.total_length = len(self.tinystories_seqs) + len(self.other_seqs)
        if self.total_length == 0:
            raise ValueError("No data found! Both TinyStories and other sets are empty.")

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        r = random.random()
        if self.has_tinystories and self.has_other:
            if r < self.p_tiny:
                i = random.randint(0, len(self.tinystories_seqs) - 1)
                seq = self.tinystories_seqs[i]
            else:
                i = random.randint(0, len(self.other_seqs) - 1)
                seq = self.other_seqs[i]
        elif self.has_tinystories:
            i = random.randint(0, len(self.tinystories_seqs) - 1)
            seq = self.tinystories_seqs[i]
        else:
            i = random.randint(0, len(self.other_seqs) - 1)
            seq = self.other_seqs[i]

        return torch.tensor(seq, dtype=torch.long)


def seq_collate_fn(batch):
    """
    batch: list of 1D LongTensors of various lengths [<= block_size].
    1) find max length
    2) pad with zeros
    3) shape => (max_len, batch_size)
    """
    max_len = max(len(seq) for seq in batch)
    batch_size = len(batch)

    padded = torch.zeros(max_len, batch_size, dtype=torch.long)
    for i, seq in enumerate(batch):
        seq_len = seq.size(0)
        padded[:seq_len, i] = seq

    return padded


################################################################################
# 3. K-gram MLP in a sequence-to-sequence approach
################################################################################

def compute_next_token_loss(logits, tokens):
    """
    logits: (seq_len, batch, vocab_size)
    tokens: (seq_len, batch)
    Next-token prediction => we shift target by 1.
    """
    seq_len, batch_size, vocab_size = logits.shape
    if seq_len < 2:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    preds = logits[:-1, :, :]  # (seq_len-1, batch, vocab_size)
    gold = tokens[1:, :]       # (seq_len-1, batch)

    preds = preds.reshape(-1, vocab_size)
    gold = gold.reshape(-1)
    return F.cross_entropy(preds, gold)


class KGramMLPSeqModel(nn.Module):
    """
    For each position t in [0..seq_len-1], gather the last k tokens => vector embedding => MLP => logits.
    Return (seq_len, batch, vocab_size).

    Potentially very large memory usage for big vocab or seq_len. chunk_size helps mitigate overhead.
    """

    def __init__(self, vocab_size, k=3, embed_size=1024, num_inner_layers=1, chunk_size=1):
        super().__init__()
        self.k = k
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.num_inner_layers = num_inner_layers
        self.chunk_size = chunk_size

        # New: learn a dense vector for each token instead of using one-hot.
        # Shape: (vocab_size, embed_size)
        self.token_emb = nn.Embedding(vocab_size, embed_size)

        # Input to the MLP is the flattened context of size k * embed_size
        input_dim = k * embed_size

        layers = []
        # First layer: from flattened vector embed to a hidden representation
        layers.append(nn.Linear(input_dim, embed_size))
        layers.append(nn.SiLU())

        # Optional inner layers: (Linear -> SiLU) repeated
        for _ in range(num_inner_layers):
            layers.append(nn.Linear(embed_size, embed_size))
            layers.append(nn.SiLU())

        # Final projection: hidden -> logits over vocabulary
        layers.append(nn.Linear(embed_size, vocab_size))

        self.net = nn.Sequential(*layers)

    def forward(self, tokens_seq):
        """
        tokens_seq: (seq_len, batch)
        return: (seq_len, batch, vocab_size)
        We'll do a loop over time steps. chunk_size can reduce overhead.

        Now uses learned embeddings instead of flattened one-hot vectors.
        """
        seq_len, batch_size = tokens_seq.shape
        device = tokens_seq.device
        outputs = []

        start = 0
        while start < seq_len:
            end = min(start + self.chunk_size, seq_len)
            block_outputs = []
            for t in range(start, end):
                # Build k-token context for *all* batch items at once
                if t < self.k:
                    # Need left padding with 0 for the first few positions
                    needed = self.k - t
                    # tokens_seq[:t, :] is (t, B); we want (B, t)
                    if t > 0:
                        prev_ctx = tokens_seq[:t, :].transpose(0, 1)  # (B, t)
                        pad = torch.zeros(batch_size, needed, dtype=torch.long, device=device)
                        context_tokens = torch.cat([pad, prev_ctx], dim=1)  # (B, k)
                    else:
                        # t == 0: context is all padding
                        context_tokens = torch.zeros(batch_size, self.k, dtype=torch.long, device=device)
                else:
                    # Take last k tokens for each batch item
                    # tokens_seq[t-self.k:t, :] is (k, B) → transpose to (B, k)
                    context_tokens = tokens_seq[t-self.k:t, :].transpose(0, 1)  # (B, k)

                # Look up embeddings: (B, k, embed_size)
                ctx_emb = self.token_emb(context_tokens)

                # Flatten k embeddings into a single vector per batch item: (B, k * embed_size)
                ctx_flat = ctx_emb.reshape(batch_size, self.k * self.embed_size)

                # Pass through the MLP: (B, vocab_size)
                logits = self.net(ctx_flat)

                # Add time dimension: (1, B, vocab_size)
                block_outputs.append(logits.unsqueeze(0))

            # Stack along time within this chunk: (chunk_size, B, vocab_size)
            block_outputs = torch.cat(block_outputs, dim=0)
            outputs.append(block_outputs)
            start = end

        # Concatenate all chunks along time: (seq_len, B, vocab_size)
        outputs = torch.cat(outputs, dim=0)
        return outputs

################################################################################
# 4. LSTM-based seq2seq
################################################################################

class LSTMSeqModel(nn.Module):
    def __init__(self, vocab_size, embed_size=1024, hidden_size=1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=False)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens_seq):
        """
        tokens_seq: (seq_len, batch)
        => (seq_len, batch, vocab_size)
        """
        emb = self.embedding(tokens_seq)   # (seq_len, batch, embed)
        self.lstm.flatten_parameters()
        out, _ = self.lstm(emb)           # (seq_len, batch, hidden)
        logits = self.linear(out)         # (seq_len, batch, vocab_size)
        return logits


################################################################################
# 5. Our "stub" Transformer with KV-cache 
#    Very slow Python loop for training. Multi-head sums head outputs.
################################################################################

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        # Learnable scale parameter (one per feature dimension)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: (..., dim)
        # Compute mean of squared values along last dimension
        rms = x.pow(2).mean(dim=-1, keepdim=True)
        # 1 / sqrt(rms + eps)
        inv_rms = torch.rsqrt(rms + self.eps)
        # Scale x by inverse rms, then apply learnable weight
        return self.weight * x * inv_rms

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_size, num_heads, block_size, dropout=0.0, pos_encoding_type= "absolute"):
        super().__init__()
        assert embed_size % num_heads == 0, "embed_size must be divisible by num_heads"
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        # Linear projections for queries, keys, values
        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.v_proj = nn.Linear(embed_size, embed_size, bias=False)

        # Final output projection
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.pos_encoding_type = pos_encoding_type


        # Precompute a causal mask for the maximum sequence length (block_size)
        # mask shape: (1, 1, block_size, block_size)
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        """
        x: (batch, seq_len, embed_size)
        Returns: (batch, seq_len, embed_size)
        """
        B, T, E = x.shape

        # Project to Q, K, V
        q = self.q_proj(x)  # (B, T, E)
        k = self.k_proj(x)  # (B, T, E)
        v = self.v_proj(x)  # (B, T, E)

        # Reshape to multi-head format: (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

            # ---- RoPE: rotate Q and K if requested ----
        if self.pos_encoding_type == "rope":
            q, k = apply_rope(q, k)  # both (B, H, T, Hd)
            # print("ROPE POS EMBEDDING")


        # Scaled dot-product attention: scores = Q K^T / sqrt(d)
        # scores shape: (B, num_heads, T, T)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # Apply causal mask: disallow attending to future positions
        # We slice the precomputed mask to current sequence length T
        mask = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # Softmax over the last dimension (keys)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values: (B, num_heads, T, head_dim)
        out = attn_weights @ v

        # Merge heads: (B, T, E)
        out = out.transpose(1, 2).contiguous().view(B, T, E)

        # Final projection
        out = self.out_proj(out)
        out = self.dropout(out)
        return out

def rotate_half(x):
    """
    x: (..., d)
    Split last dim into even and odd and apply 2D rotation:
      (x1, x2) -> (-x2, x1)
    """
    x1 = x[..., ::2]   # even
    x2 = x[..., 1::2]  # odd
    return torch.stack((-x2, x1), dim=-1).reshape(x.shape)


def apply_rope(q, k, base=10000.0):
    """
    Apply RoPE to query and key.

    q, k: (B, H, T, Hd), Hd must be even.
    Returns rotated (q, k) with same shape.
    """
    B, H, T, Hd = q.shape
    if Hd % 2 != 0:
        raise ValueError("RoPE requires head_dim to be even")

    device = q.device
    half_dim = Hd // 2

    # frequency base
    inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, device=device).float() / half_dim))
    # positions 0..T-1
    pos = torch.arange(T, device=device).float()
    # freqs: (T, half_dim)
    freqs = torch.einsum("t,d->td", pos, inv_freq)

    cos = torch.cos(freqs)  # (T, half_dim)
    sin = torch.sin(freqs)  # (T, half_dim)

    # reshape for broadcasting to (B, H, T, Hd)
    cos = cos[None, None, :, :]  # (1, 1, T, half_dim)
    sin = sin[None, None, :, :]  # (1, 1, T, half_dim)

    # expand to Hd by duplicating over even/odd positions
    cos_full = torch.zeros(B, H, T, Hd, device=device)
    sin_full = torch.zeros(B, H, T, Hd, device=device)
    cos_full[..., ::2] = cos
    cos_full[..., 1::2] = cos
    sin_full[..., ::2] = sin
    sin_full[..., 1::2] = sin

    q_rot = q * cos_full + rotate_half(q) * sin_full
    k_rot = k * cos_full + rotate_half(k) * sin_full

    return q_rot, k_rot

# We can use nn.MultiheadAttention directly

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, num_heads, block_size, mlp_ratio=4.0, dropout=0.0, norm_type="pre", pos_encoding_type = "absolute"):
        super().__init__()
        self.norm1 = RMSNorm(embed_size)
        self.pos_encoding_type = pos_encoding_type
        self.attn = MultiHeadSelfAttention(embed_size, num_heads, block_size, dropout=dropout, pos_encoding_type=self.pos_encoding_type)
        self.norm2 = RMSNorm(embed_size)
        self.norm_type=norm_type

        hidden_dim = int(embed_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_size, hidden_dim),
            nn.SiLU(),                  # or GELU; SiLU is fine and modern
            nn.Linear(hidden_dim, embed_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """
        x: (batch, seq_len, embed_size)
        """

        if self.norm_type == "pre":
            # Pre-norm + self-attention + residual
            x = x + self.attn(self.norm1(x))

            # Pre-norm + MLP + residual
            x = x + self.mlp(self.norm2(x))
            # print("We are in Pre-Norm Arch")
        else:
            x = self.norm1( x + self.attn(x))

            x = self.norm2( x + self.mlp(x))
            # print("We are in Post-Norm Arch")


        return x

class TransformerModel(nn.Module):
    """
    Decoder-only causal Transformer with:
      - token embedding
      - learned positional embedding
      - N transformer blocks (RMSNorm + multi-head self-attn + MLP)
      - final RMSNorm
      - linear head to vocab_size
    """
    def __init__(self, block_size=1024, mlp_ratio=4.0, dropout=0.0, vocab_size=50257, d_model=1024, n_blocks=4, n_heads=2, norm_type="pre", pos_encoding_type = "absolute"):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model

        # (a) Token embedding
        self.token_emb = nn.Embedding(vocab_size, d_model)

        # Learned positional embeddings for positions [0, block_size)
        self.pos_emb = nn.Embedding(block_size, d_model)

        self.dropout = nn.Dropout(dropout)
        self.pos_encoding_type = pos_encoding_type

        # (c) Stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_size=d_model,
                num_heads=n_heads,
                block_size=block_size,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                norm_type=norm_type,
                pos_encoding_type=self.pos_encoding_type
            )
            for _ in range(n_blocks)
        ])

        # Final RMSNorm before output
        self.norm_final = RMSNorm(d_model)

        # (d) Unembedding: map hidden states to logits over vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Optional: tie weights between token_emb and lm_head for parameter efficiency
        # self.lm_head.weight = self.token_emb.weight

    def forward(self, tokens):
        """
        tokens: (seq_len, batch), dtype torch.long
        returns: (seq_len, batch, vocab_size)
        """
        T, B = tokens.shape
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.block_size}")

        # Switch to (batch, seq_len) for convenience
        tokens_b = tokens.transpose(0, 1)  # (B, T)

        # Token embeddings: (B, T, E)
        x = self.token_emb(tokens_b)  # (B, T, E)

        # Absolute positional embeddings: add pos_emb
        if self.pos_encoding_type == "absolute":
            pos_ids = torch.arange(T, device=tokens.device)
            pos_emb = self.pos_emb(pos_ids)[None, :, :]  # (1, T, E)
            x = x + pos_emb  
            # print("We use pos-emb")

        x = self.dropout(x)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)   # (B, T, E)

        # Final RMSNorm
        x = self.norm_final(x)  # (B, T, E)

        # Project to logits over vocabulary
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Return to (seq_len, batch, vocab_size)
        return logits.transpose(0, 1)


################################################################################
# 6. K-Means Monosemantic (DISABLED by default)
################################################################################


def monosemantic_analysis_for_token(token_id, model, enc, device="cpu", top_n=5):
    return []


################################################################################
# 7. Single code path for text generation
################################################################################

def nucleus_sampling(logits, p=0.95):
    """
    logits: 1D tensor of shape (vocab_size,)
    p: cumulative probability threshold in (0, 1]

    Returns: chosen token index (int) sampled from the smallest set of
    tokens whose cumulative probability mass >= p.
    """
    # Safety clamps for p
    p = float(p)
    if p <= 0.0:
        # Degenerate case: just do greedy
        return torch.argmax(logits).item()

    # Convert logits to probabilities
    probs = F.softmax(logits, dim=-1)

    # If p >= 1, sample from the full distribution
    if p >= 1.0:
        idx = torch.multinomial(probs, num_samples=1).item()
        return idx

    # Sort probabilities in descending order
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)

    # Compute cumulative sums of sorted probabilities
    cumulative = torch.cumsum(sorted_probs, dim=-1)

    # Find how many tokens we need to reach cumulative mass >= p
    # mask: True where cumulative < p
    mask = (cumulative < p)

    # Number of tokens strictly below p
    num_below = mask.sum().item()

    # We must include one more token: the first that makes cumulative >= p
    cutoff = num_below + 1

    # Clamp in case p is very close to 1 and cumulative never crosses earlier
    cutoff = min(cutoff, sorted_probs.size(0))

    # Truncate to the nucleus
    nucleus_probs = sorted_probs[:cutoff]
    nucleus_indices = sorted_indices[:cutoff]

    # Renormalize so the truncated probs sum to 1
    nucleus_probs = nucleus_probs / nucleus_probs.sum()

    # Sample from the nucleus
    sampled_idx_in_nucleus = torch.multinomial(nucleus_probs, num_samples=1).item()
    chosen_token = nucleus_indices[sampled_idx_in_nucleus].item()

    return chosen_token



def generate_text(model, enc, init_text, max_new_tokens=20, device="cpu",
                  top_p=None,
                  monosemantic_info=None,
                  do_monosemantic=False):
    """
    A single code path for all models:
      - We keep a growing list 'context_tokens'.
      - At each step, we feed the entire context as (seq_len,1) to model(...).
      - We get model(...)->(seq_len,1,vocab_size). We take the final step's logits => logits[-1,0,:].
      - We pick next token (greedy or top-p), append to context_tokens.
      - Optionally do monosemantic analysis on that newly generated token.
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        context_tokens = enc.encode(init_text)
        annotation_list = []

        for step_i in range(max_new_tokens):
            seq_tensor = torch.tensor(context_tokens, dtype=torch.long, device=device).unsqueeze(1)
            logits_seq = model(seq_tensor)              # (seq_len,1,vocab_size)
            next_logits = logits_seq[-1, 0, :]         # shape (vocab_size,)

            if top_p is None:
                # greedy
                chosen_token = torch.argmax(next_logits).item()
            else:
                chosen_token = nucleus_sampling(next_logits, p=top_p)

            context_tokens.append(chosen_token)

            if do_monosemantic and monosemantic_info is not None:
                neighbors = monosemantic_analysis_for_token(
                    chosen_token, model, monosemantic_info, enc, device=device, top_n=5
                )
                annotation_list.append((chosen_token, neighbors))
            else:
                annotation_list.append((chosen_token, []))

    model.train(was_training)

    final_text = enc.decode(context_tokens)
    prefix_text = enc.decode(context_tokens[:-max_new_tokens])
    annotated_strs = [prefix_text]
    for (tid, neighs) in annotation_list:
        token_str = enc.decode([tid])
        if neighs:
            neighbor_strs = [f"{enc.decode([x[1]])}" for x in neighs]
            annotated = f"{token_str}[NN={neighbor_strs}]"
        else:
            annotated = token_str
        annotated_strs.append(annotated)

    annotated_text = "".join(annotated_strs)
    return final_text, annotated_text


################################################################################
# 8. Training
################################################################################

def train_one_model(model,
                    loader,
                    epochs,
                    model_name,
                    device,
                    lr=1e-3,
                    log_steps=100,
                    sample_interval=30,
                    max_steps_per_epoch=None,
                    enc=None,
                    monosemantic_info=None,
                    prompt="Once upon a",
                    run_dir=None,
                    save_checkpoints=False,
                    val_loader=None):
    """
    We add `prompt` as an explicit argument so we can pass it down from main().
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_time = time.time()
    next_sample_time = start_time
    global_step = 0

    loss_history = []
    sample_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        partial_loss = 0.0
        partial_count = 0

        step_in_epoch = 0
        for batch_idx, batch_tokens in enumerate(loader, start=1):
            step_in_epoch += 1
            global_step += 1

            batch_tokens = batch_tokens.to(device)  # (seq_len, batch)

            logits = model(batch_tokens)  # (seq_len, batch, vocab_size)
            loss = compute_next_token_loss(logits, batch_tokens)


            optimizer.zero_grad()
            loss.backward()

            # ---- NEW: compute global grad norm ----
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)  # L2 norm
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5  # sqrt of sum of squares

            optimizer.step()

            loss_history.append({"epoch": epoch, "step": global_step, "loss": loss.item(), "grad_norm": total_norm, "split": "train"})

            total_loss += loss.item()
            partial_loss += loss.item()
            partial_count += 1

            if batch_idx % log_steps == 0:
                avg_part_loss = partial_loss / partial_count
                print(f"[{model_name}] Epoch {epoch}/{epochs}, "
                      f"Step {batch_idx}/{len(loader)} (global step: {global_step}) "
                      f"Partial Avg Loss: {avg_part_loss:.4f}")
                partial_loss = 0.0
                partial_count = 0

            current_time = time.time()
            if current_time >= next_sample_time and enc is not None:
                with torch.no_grad():
                    print(f"\n[{model_name}] Generating sample text (greedy) at epoch={epoch}, step={batch_idx}...")
                    text_greedy, ann_greedy = generate_text(
                        model, enc, prompt, max_new_tokens=20, device=device,
                        top_p=None,
                        monosemantic_info=monosemantic_info,
                        do_monosemantic=(monosemantic_info is not None)
                    )
                    print(f" Greedy Sample: {text_greedy}")
                    print(f" Annotated: {ann_greedy}\n")

                    print(f"[{model_name}] Generating sample text (top-p=0.95) at epoch={epoch}, step={batch_idx}...")
                    text_topp, ann_topp = generate_text(
                        model, enc, prompt, max_new_tokens=20, device=device,
                        top_p=0.95,
                        monosemantic_info=monosemantic_info,
                        do_monosemantic=(monosemantic_info is not None)
                    )
                    print(f" Top-p (p=0.95) Sample: {text_topp}")
                    print(f" Annotated: {ann_topp}\n")

                    # third generation => top-p=1.0 => full distribution random sampling
                    print(f"[{model_name}] Generating sample text (top-p=1.0) at epoch={epoch}, step={batch_idx}...")
                    text_topp1, ann_topp1 = generate_text(
                        model, enc, prompt, max_new_tokens=20, device=device,
                        top_p=1.0,
                        monosemantic_info=monosemantic_info,
                        do_monosemantic=(monosemantic_info is not None)
                    )
                    print(f" Top-p (p=1.0) Sample: {text_topp1}")
                    print(f" Annotated: {ann_topp1}\n")

                    sample_history.append({"epoch": epoch, "step": global_step, "prompt": prompt, "greedy" : text_greedy,
                                        "top0.95" : text_topp, "top1":text_topp1 })


                next_sample_time = current_time + sample_interval

            if max_steps_per_epoch is not None and step_in_epoch >= max_steps_per_epoch:
                print(f"[{model_name}] Reached max_steps_per_epoch={max_steps_per_epoch}, ending epoch {epoch} early.")
                break

        avg_loss = total_loss / step_in_epoch
        print(f"[{model_name}] *** End of Epoch {epoch} *** Avg Loss: {avg_loss:.4f}")

                # ---- NEW: evaluate on validation / test set for overfitting analysis ----
        if val_loader is not None:
            val_loss = evaluate_model(model, val_loader, device)
            print(f"[{model_name}] >>> Validation/Test Loss after Epoch {epoch}: {val_loss:.4f}")
            # use step=-1 to denote epoch-level val entry
            loss_history.append({
                "epoch": epoch,
                "step": -1,
                "loss": val_loss,
                "grad_norm": None,
                "split": "test"
            })

        if run_dir is not None:
            save_training_artifacts(
                run_dir=run_dir,
                model_name=model_name,
                model=model,
                optimizer=optimizer,
                loss_history=loss_history,
                sample_history=sample_history,
                global_step=global_step,
                save_checkpoints=save_checkpoints
            )


    return loss_history, sample_history

def save_training_artifacts(
    run_dir,
    model_name,
    model,
    optimizer,
    loss_history,
    sample_history,
    global_step,
    save_checkpoints=True
):
    """
    Saves loss history, sample history, and an optional model checkpoint
    into the run directory created for this experiment.

    Args:
        run_dir (str): Directory for saving artifacts.
        model_name (str): Identifier for model ("kgram_mlp_seq", "lstm_seq", etc.)
        model (nn.Module): The trained model whose state_dict to save.
        optimizer (torch.optim.Optimizer): Optimizer used during training.
        loss_history (list): List of dicts containing loss over steps.
        sample_history (list): List of dicts containing sampled generations.
        global_step (int): Total number of training steps taken.
        save_checkpoints (bool): Whether to save the checkpoint file.
    """
    import os
    import json
    import torch

    # Construct file paths
    loss_path = os.path.join(run_dir, f"{model_name}_loss.json")
    samples_path = os.path.join(run_dir, f"{model_name}_samples.json")
    ckpt_path = os.path.join(run_dir, f"{model_name}_final.pt")

    # Save loss history
    with open(loss_path, "w", encoding="utf-8") as f:
        json.dump(loss_history, f, indent=2)

    # Save sample history
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(sample_history, f, indent=2)

    # Save checkpoint only if enabled
    if save_checkpoints:
        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "global_step": global_step,
            "loss_history": loss_history,
            "sample_history": sample_history,
        }
        torch.save(checkpoint, ckpt_path)

    # Logs for humans who read terminal output
    print(f"[{model_name}] Saved loss → {loss_path}")
    print(f"[{model_name}] Saved samples → {samples_path}")
    if save_checkpoints:
        print(f"[{model_name}] Saved checkpoint → {ckpt_path}")


def split_sequence_lists(tiny_seqs, other_seqs, train_frac=0.8, seed=42):
    """
    Split both TinyStories sequences and custom sequences into train/test parts.
    We shuffle each list independently to preserve distribution.

    Returns:
        tiny_train, tiny_test, other_train, other_test
    """
    rng = random.Random(seed)

    def split_one(seq_list):
        if len(seq_list) == 0:
            return [], []
        seq_list = list(seq_list)  # shallow copy
        rng.shuffle(seq_list)
        n = len(seq_list)
        n_train = max(1, int(train_frac * n)) if n > 1 else n
        n_train = min(n_train, n-1) if n > 1 else n  # keep at least 1 test if possible
        return seq_list[:n_train], seq_list[n_train:]

    tiny_train, tiny_test = split_one(tiny_seqs)
    other_train, other_test = split_one(other_seqs)

    return tiny_train, tiny_test, other_train, other_test

def evaluate_model(model, loader, device):
    """
    Compute average next-token loss on a held-out loader (test/validation).
    """
    model.eval()
    total_loss = 0.0
    total_steps = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)  # (T, B)
            logits = model(batch)     # (T, B, vocab)
            loss = compute_next_token_loss(logits, batch)
            total_loss += loss.item()
            total_steps += 1

    if total_steps == 0:
        return float("nan")
    return total_loss / total_steps

################################################################################
# 9. Main
################################################################################

def main():
    args = parse_args()

    # Decide run directory
    base_dir = args.save_dir
    os.makedirs(base_dir, exist_ok=True)

    if args.experiment_name is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"exp_{timestamp}"
    else:
        run_name = args.experiment_name

    run_dir = os.path.join(base_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"[INFO] Saving logs and checkpoints to: {run_dir}")

    # Additional local variables from arguments
    k = args.kgram_k
    chunk_size = args.kgram_chunk_size

    embed_size = args.embed_size
    batch_size = 16
    num_epochs = 3
    learning_rate = 1e-3

    block_size = args.block_size
    train_subset_size = 20000
    log_interval_steps = 100
    sample_interval_seconds = 30

    max_steps_per_epoch = args.max_steps_per_epoch
    num_inner_layers = args.num_inner_mlp_layers

    # NEW: pick device from args.device_id, fallback to cpu if needed
    requested_device_id = args.device_id
    if requested_device_id.startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device '{requested_device_id}' but CUDA not available. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(requested_device_id)

    print(f"Using device: {device}, block_size={block_size}, kgram_k={k}, chunk_size={chunk_size}, embed_size={embed_size}")

    ############################################################################
    # Data
    ############################################################################
    tinystories_seqs = []
    other_seqs = []

    if args.tinystories_weight > 0.0:
        print(f"Loading TinyStories from huggingface with weight={args.tinystories_weight}...")
        dataset = load_dataset("roneneldan/TinyStories", split="train")
        dataset = dataset.select(range(train_subset_size))
    else:
        print("TinyStories weight=0 => skipping TinyStories.")
        dataset = None

    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab
    print(f"Vocab size: {vocab_size}")

    if dataset is not None:
        for sample in dataset:
            text = sample['text']
            tokens = enc.encode(text)
            tokens = tokens[:block_size]
            if len(tokens) > 0:
                tinystories_seqs.append(tokens)
        print(f"TinyStories sequences: {len(tinystories_seqs)}")

    if args.input_files:
        for filepath in args.input_files:
            print(f"Reading custom text file: {filepath}")
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                tokens = enc.encode(line)
                tokens = tokens[:block_size]
                if len(tokens) > 0:
                    other_seqs.append(tokens)
        print(f"Custom input files: {len(other_seqs)} sequences loaded.")
    else:
        print("No custom input files provided.")

    p_tiny = args.tinystories_weight
    if len(tinystories_seqs) == 0 and p_tiny>0:
        print("Warning: TinyStories is empty but tinystories_weight>0. That's okay, no data from it.")
    # combined_dataset = MixedSequenceDataset(
    #     tinystories_seqs=tinystories_seqs,
    #     other_seqs=other_seqs,
    #     p_tiny=p_tiny
    # )

    # train_loader = torch.utils.data.DataLoader(
    #     combined_dataset,
    #     batch_size=batch_size,
    #     shuffle=True,
    #     num_workers=0,
    #     collate_fn=seq_collate_fn
    # )

    # ---- NEW: split into train / test sets ----
    tiny_train, tiny_test, other_train, other_test = split_sequence_lists(
        tinystories_seqs, other_seqs, train_frac=args.train_frac, seed=123
    )

    print(f"Train split: TinyStories={len(tiny_train)}, Other={len(other_train)}")
    print(f"Test split:  TinyStories={len(tiny_test)}, Other={len(other_test)}")

    train_dataset = MixedSequenceDataset(
        tinystories_seqs=tiny_train,
        other_seqs=other_train,
        p_tiny=p_tiny,
    )

    test_dataset = MixedSequenceDataset(
        tinystories_seqs=tiny_test,
        other_seqs=other_test,
        p_tiny=p_tiny,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=seq_collate_fn
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=seq_collate_fn
    )
    #Finish new part


    ############################################################################
    # Models
    ############################################################################
    kgram_model = KGramMLPSeqModel(
        vocab_size=vocab_size,
        k=k,
        embed_size=embed_size,
        num_inner_layers=num_inner_layers,
        chunk_size=chunk_size
    ).to(device)

    lstm_model = LSTMSeqModel(
        vocab_size=vocab_size,
        embed_size=embed_size,
        hidden_size=embed_size
    ).to(device)

    transformer = TransformerModel(
        d_model=embed_size,
        n_blocks=args.num_transformer_blocks,
        norm_type=args.norm_type,
        pos_encoding_type=args.pos_encoding_type
    ).to(device)

    models = {
        "kgram_mlp_seq": kgram_model,
        "lstm_seq": lstm_model,
        "kvcache_transformer": transformer,
    }

    all_loss_histories = {}
    all_sample_histories = {}
    all_final={}

    ############################################################################
    # Train each model
    ############################################################################
    for model_name, model in models.items():
        print(f"\n=== Training model: {model_name} ===")
        loss_history, sample_history = train_one_model(
            model=model,
            loader=train_loader,
            epochs=num_epochs,
            model_name=model_name,
            device=device,
            lr=learning_rate,
            log_steps=log_interval_steps,
            sample_interval=sample_interval_seconds,
            max_steps_per_epoch=max_steps_per_epoch,
            enc=enc,
            prompt=args.prompt,  # <--- Pass the user-specified prompt here
            run_dir=run_dir,
            save_checkpoints=True,
            val_loader=test_loader       
        )

        all_loss_histories[model_name] = loss_history
        all_sample_histories[model_name] = sample_history

        # Final generation from the user-provided prompt (args.prompt).
        with torch.no_grad():
            # 1) Greedy
            text_greedy, ann_greedy = generate_text(
                model, enc, args.prompt, max_new_tokens=20, device=device,
                top_p=None,
            )
            # 2) top-p=0.95
            text_topp, ann_topp = generate_text(
                model, enc, args.prompt, max_new_tokens=20, device=device,
                top_p=0.95,
            )
            # 3) top-p=1.0 => full distribution random sampling
            text_topp1, ann_topp1 = generate_text(
                model, enc, args.prompt, max_new_tokens=20, device=device,
                top_p=1.0,
            )
        
        final = []

        print(f"[{model_name}] Final sample (greedy) from prompt: '{args.prompt}'")
        print(text_greedy)
        print(f"Annotated:\n{ann_greedy}\n")

        print(f"[{model_name}] Final sample (top-p=0.95) from prompt: '{args.prompt}'")
        print(text_topp)
        print(f"Annotated:\n{ann_topp}\n")

        print(f"[{model_name}] Final sample (top-p=1.0) from prompt: '{args.prompt}'")
        print(text_topp1)
        print(f"Annotated:\n{ann_topp1}")
        print("--------------------------------------------------")

        final.append({"greedy": text_greedy, "top0.95": text_topp, "top1":text_topp1})

        all_final[model_name] = final;
        

    # Finally, let's share how I'm feeling:
    # with open("_loss"+args.file_name, "w") as f:
    #     json.dump(all_loss_histories, f)
    # with open("_sample"+args.file_name, "w") as f:
    #     json.dump(all_sample_histories, f)
    with open("_final"+args.file_name, "w") as f:
        json.dump(all_final, f)
    print("\n*** I'm feeling great today! Hope you're well, too. ***")


if __name__ == "__main__":
    main()
