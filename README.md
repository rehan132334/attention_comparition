# Football Tactical Language Model: Attention Mechanisms Comparison

This project builds a custom decoder-only Transformer (`FootballLM`) from scratch in PyTorch to model and generate tactical football commentary/scenarios. The primary goal is to implement and benchmark **four different causal self-attention mechanisms** side-by-side over **500 epochs**:

1. **Single-Head Self-Attention** (`self_attention`)
2. **Multi-Head Attention (MHA)** (`Multihead_attention`, 8 heads)
3. **Multi-Query Attention (MQA)** (`Multi_quer`, 8 query heads, 1 KV head)
4. **Grouped-Query Attention (GQA)** (`grouper_query`, 8 query heads, 2 KV groups)

## 1. Dataset Overview

The model is trained on the `context` column of a custom tactical football dataset (`/content/train.csv`).

* **Total Rows:** 348 tactical scenarios
* **Columns:** `id`, `context`, `reasoning`, `next_action` (e.g., *Long shot*, *Through ball*, *Dribble*, *Cross*)
* **Text Preprocessing:**
  * Tokenized using NLTK's `word_tokenize` (lowercased)
  * Wrapped with `<bos>` (beginning of sequence) and `<eos>` (end of sequence) tokens
  * Special tokens: `["<Pad>", "<bos>", "<eos>", "<unk>"]`
* **Vocabulary Size:** `1,562` unique tokens
* **Max Sequence Length:** `150` tokens (padded to `max_len`, giving input $x$ and target $y$ length of `149`)

### Sample Context

> *"Manchester City, in the 68th minute, faces a low-block 5-4-1 from Atletico Madrid, who are compact centrally. Kevin De Bruyne receives the ball in the right half-space, drawing two markers..."*

## 2. Model Architecture & Training Setup

Each attention module is plugged into the exact same `DecoderBlock` and `FootballLM` wrapper to ensure a fair comparison:

* **Embedding Dimension ($d_{\text{model}}$):** `128`
* **Architecture:** Token + Positional Embedding $\rightarrow$ Pre-LN Decoder Block (Causal Attention + 4x GELU FFN with residual connections) $\rightarrow$ Final LayerNorm $\rightarrow$ Linear LM Head
* **Optimizer:** `AdamW` ($\text{lr} = 3 \times 10^{-4}$)
* **Loss Function:** `CrossEntropyLoss(ignore_index=pad_id)`
* **Batch Size:** `32`
* **Epochs:** `500`
* **Hardware:** NVIDIA T4 GPU (Google Colab)

## 3. Attention Mechanism Implementations

Below are the exact PyTorch modules used in the benchmark. All mechanisms apply a causal lower-triangular mask (`150 x 150`) and scaled dot-product attention:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V
$$

### A. Single-Head Self-Attention (`self_attention`)

Projects the input into a single Query, Key, and Value space of dimension $d_{\text{model}} = 128$.

```python
from math import sqrt
import torch
import torch.nn as nn
import torch.nn.functional as F

class self_attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.d_model = d_model
        mask = torch.tril(torch.ones(150, 150))
        self.register_buffer("causal_mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        scores = (q @ k.transpose(-2, -1)) / sqrt(self.d_model)
        scores = scores.masked_fill(self.causal_mask[:T, :T] == 0, float("-inf"))
        att = F.softmax(scores, dim=-1)
        out = att @ v
        return self.out_proj(out)
```

### B. Multi-Head Attention (`Multihead_attention`)

Splits $d_{\text{model}} = 128$ into `8` parallel heads ($d_k = 16$ per head), each with its own Q, K, and V projections.

```python
class Multihead_attention(nn.Module):
    def __init__(self, d_module, n_head):
        super().__init__()
        if d_module % n_head != 0:
            raise ValueError
        self.nof_head = d_module // n_head
        self.n_head = n_head
        self.d_module = d_module

        self.q_proj = nn.Linear(self.d_module, self.d_module, bias=False)
        self.k_proj = nn.Linear(self.d_module, self.d_module, bias=False)
        self.v_proj = nn.Linear(self.d_module, self.d_module, bias=False)
        self.out_proj = nn.Linear(self.d_module, self.d_module, bias=False)

        mask = torch.tril(torch.ones(150, 150))
        self.register_buffer("causal_mask", mask.view(1, 1, 150, 150))

    def forward(self, x):
        B, T, C = x.shape
        self.q = self.q_proj(x).view(B, T, self.n_head, self.nof_head).transpose(1, 2)
        self.k = self.k_proj(x).view(B, T, self.n_head, self.nof_head).transpose(1, 2)
        self.v = self.v_proj(x).view(B, T, self.n_head, self.nof_head).transpose(1, 2)

        scores = (self.q @ self.k.transpose(-2, -1)) / sqrt(self.nof_head)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(scores, dim=-1)
        out = (att @ self.v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
```

### C. Multi-Query Attention (`Multi_quer`)

Uses `8` Query heads, but all heads share a **single** Key and Value head to drastically reduce KV-cache memory overhead.

```python
class Multi_quer(nn.Module):
    def __init__(self, d_module, n_head):
        super().__init__()
        self.d_module = d_module
        self.n_head = n_head
        if d_module % n_head != 0:
            raise ValueError
        self.nof_head = d_module // n_head

        self.q_proj = nn.Linear(self.d_module, self.d_module, bias=False)
        self.k_proj = nn.Linear(self.d_module, self.nof_head, bias=False)
        self.v_proj = nn.Linear(self.d_module, self.nof_head, bias=False)
        self.out_proj = nn.Linear(self.d_module, self.d_module, bias=False)

        mask = torch.tril(torch.ones(150, 150))
        self.register_buffer("causal_mask", mask.view(1, 1, 150, 150))

    def forward(self, x):
        B, T, C = x.shape
        self.q = self.q_proj(x).view(B, T, self.n_head, self.nof_head).transpose(1, 2)
        self.k = self.k_proj(x).view(B, T, 1, self.nof_head).transpose(1, 2)
        self.v = self.v_proj(x).view(B, T, 1, self.nof_head).transpose(1, 2)

        scores = (self.q @ self.k.transpose(-2, -1)) / sqrt(self.nof_head)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(scores, dim=-1)
        out = (att @ self.v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
```

### D. Grouped-Query Attention (`grouper_query`)

A middle ground between MHA and MQA. Uses `8` Query heads divided into `2` Key/Value groups (each KV head is shared by 4 Query heads via `repeat_interleave`).

```python
class grouper_query(nn.Module):
    def __init__(self, d_module, n_head, nof_gropus):
        super().__init__()
        self.d_module = d_module
        self.n_head = n_head
        self.nof_groups = nof_gropus
        if d_module % n_head != 0:
            raise ValueError
        self.nof_head = d_module // n_head
        self.n_rep = n_head // self.nof_groups

        self.q_proj = nn.Linear(self.d_module, self.d_module, bias=False)
        self.k_proj = nn.Linear(self.d_module, self.nof_head * self.nof_groups, bias=False)
        self.v_proj = nn.Linear(self.d_module, self.nof_head * self.nof_groups, bias=False)
        self.out_proj = nn.Linear(self.d_module, self.d_module, bias=False)

        mask = torch.tril(torch.ones(150, 150))
        self.register_buffer("causal_mask", mask.view(1, 1, 150, 150))

    def forward(self, x):
        B, T, C = x.shape
        self.q = self.q_proj(x).view(B, T, self.n_head, self.nof_head).transpose(1, 2)
        self.k = self.k_proj(x).view(B, T, self.nof_groups, self.nof_head).transpose(1, 2)
        self.v = self.v_proj(x).view(B, T, self.nof_groups, self.nof_head).transpose(1, 2)

        if self.n_rep > 1:
            self.k = self.k.repeat_interleave(self.n_rep, dim=1)
            self.v = self.v.repeat_interleave(self.n_rep, dim=1)

        scores = (self.q @ self.k.transpose(-2, -1)) / sqrt(self.nof_head)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(scores, dim=-1)
        out = (att @ self.v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
```

## 4. Training Results & Loss Comparison

All four models converged smoothly over 500 epochs on the 348 tactical scenarios. **Multi-Head Attention** achieved the lowest final loss (`0.0650`), closely followed by **Grouped-Query Attention** (`0.0658`).

![Training Loss and Loss Gradient Comparison](loss_gradient_comparison.png)

| Epoch | Single-Head | Multi-Head (MHA) | Multi-Query (MQA) | Grouped-Query (GQA) |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `7.3708` | `7.3833` | `7.3743` | `7.3681` |
| **50** | `2.7387` | `2.6277` | `2.7579` | `2.7377` |
| **100** | `1.5667` | `1.2411` | `1.5236` | `1.4453` |
| **200** | `0.3239` | `0.1423` | `0.2402` | `0.2037` |
| **300** | `0.1084` | `0.0798` | `0.0924` | `0.0888` |
| **400** | `0.0797` | `0.0688` | `0.0739` | `0.0720` |
| **500** | `0.0711` | **`0.0650`** | `0.0679` | `0.0658` |

### Text Generation Example (GQA Checkpoint)

Prompt: `"what is a low block"`

> *"`<unk>` is a low block is facing a high-press in the 55th ball from , the 55th minute , score 1-1 . rafael leão receives the opposition has set , dragging left-back has advanced by the central channel . a"*

## 5. Saved Artifacts

Training automatically saves the following structure to Google Drive (`/content/drive/MyDrive/football_attention_runs/`):

* `preprocessed_data.pt` – Padded input/target tensors (`x`, `y`)
* `vocab.json` – Vocabulary mappings (`stoi`, `itos`, `pad_id`, `max_len`)
* `all_losses_comparison.csv` – Epoch-by-epoch loss values for all 4 models
* `model_<name>/model.pt` & `loss_history.json` – Trained weights and metadata for `single`, `multihead`, `mqa`, and `gqa`
