# Pico‑LLM: Lightweight Language Model Research Framework

Pico‑LLM is a lightweight experimental framework for implementing and analyzing neural language models.  
The project explores multiple architectures and training behaviors using small datasets and controlled experiments.

The goal of this project is to understand **how different language model architectures behave**, how sampling strategies affect generation, and how architectural design choices impact training dynamics.

---

# Implemented Models

The framework includes three neural language model architectures.

## 1. K‑Gram MLP

A feed‑forward neural network that predicts the next token using the previous **k tokens**.

Pipeline:

Token Embedding → Concatenation of K previous tokens → MLP → Vocabulary logits

Characteristics:

- Captures local context
- Fast architecture
- Limited long‑range dependency modeling

---

## 2. LSTM Language Model

A recurrent neural network designed to model sequential dependencies.

Pipeline:

Embedding → LSTM → Linear Projection → Vocabulary logits

Characteristics:

- Maintains hidden state across tokens
- Captures medium‑range dependencies
- Sequential computation

---

## 3. Decoder‑Only Transformer

A GPT‑style causal Transformer model.

Pipeline:

Embedding  
↓  
Transformer Blocks  
• Multi‑Head Self Attention  
• Residual Connections  
• RMSNorm  
• Feed‑Forward MLP  

↓  

Unembedding Layer → Vocabulary logits

Characteristics:

- Parallelizable architecture
- Strong long‑range dependency modeling
- Attention‑based context modeling

---

# Sampling Methods

Text generation supports two decoding strategies.

## Greedy Decoding

Selects the highest probability token at every step.

## Nucleus Sampling (Top‑p)

Truncates the probability distribution to the smallest set of tokens whose cumulative probability exceeds `p`.

Example values tested:

- `p = 1.0`
- `p = 0.85`

This improves generation diversity while maintaining coherence.

---

# Datasets

Three datasets were used to study model behavior.

## Synthetic Sequences

File: `3seqs.txt`

Purpose:

- Test pattern learning
- Evaluate algorithmic sequence prediction

Example:
    0 1 2 3 4 5 6 7


---

## News Text

File: `news.txt`

Purpose:

- Natural language modeling
- Headline‑style generation

---

## Product Descriptions

File: `products.txt`

Purpose:

- Domain‑specific language modeling
- Marketing‑style text generation

Example:
    Fireball Cinnamon Whisky delivers intense cinnamon flavor with a smooth finish.


---

# Experiments Performed

## Model Architecture Comparison

Compared:

- K‑Gram MLP
- LSTM
- Transformer

Metrics analyzed:

- Training loss
- Generated text quality
- Convergence speed

---

## Overfitting Analysis

Investigated model generalization under different dataset splits.

Train/test splits tested:

- 50 / 50
- 80 / 20
- 95 / 5

Observation:

Small datasets cause significant overfitting where training loss decreases while test loss increases.

---

## Positional Encoding Experiments

Compared three positional encoding methods:

1. Absolute positional embeddings  
2. Rotary positional embeddings (RoPE)  
3. No positional encoding

Studied the impact on training stability and loss.

---

## Normalization Strategy

Compared:

Post‑Norm Transformer
    x → Attention → Add → Norm → MLP → Add → Norm

Pre‑Norm Transformer
    x → Norm → Attention → Add → Norm → MLP → Add


Pre‑normalization demonstrated more stable training behavior.

---

## Attention Visualization

Attention maps were generated to inspect how tokens attend to previous tokens during generation.

These visualizations help interpret how the Transformer learns contextual dependencies.

---

# Project Structure
pico-llm/
│
├── pico-llm.py # main training script
├── datasets/
│ ├── 3seqs.txt
│ ├── news.txt
│ └── products.txt
│
├── runs/ # training logs & checkpoints
├── notebooks/ # experiment analysis notebooks
├── figures/ # plots and visualizations
│
├── README.md
└── .gitignore

---

# Running the Project

Example training command:

```bash
python pico-llm.py \
--tinystories_weight 0.0 \
--input_files news.txt \
--block_size 64 \
--max_steps_per_epoch 100 \
--prompt "Breaking"
```

Running Experiments on Multiple Datasets

```
import subprocess

datasets = [
    ("3seqs.txt", "0 1 2 3 4"),
    ("news.txt", "Breaking"),
    ("products.txt", "Fireball"),
]

for fname, prompt in datasets:
    cmd = [
        "python", "pico-llm.py",
        "--tinystories_weight", "0.0",
        "--input_files", fname,
        "--block_size", "64",
        "--max_steps_per_epoch", "100",
        "--prompt", prompt
    ]

    subprocess.run(cmd)
```
Training artifacts include:

runs/
 ├── model_loss.json
 ├── model_samples.json
 └── model_checkpoint.pt

These logs enable:

loss visualization

generation analysis

reproducible experiments

## Tech Stack

Python

PyTorch

Transformer architectures

Neural language modeling

Jupyter notebooks

Matplotlib

## Learning Goals
This project explores:

neural language modeling fundamentals

Transformer architecture behavior

sampling strategies for generation

overfitting in small datasets

architectural design trade‑offs in LLMs