"""
Transformer building blocks written from scratch (no nn.Transformer, no
nn.MultiheadAttention). Shape notation used in every comment:
    B = batch size, L = sequence length, D = d_model,
    H = number of heads, d_k = D // H (size of one head)

Mask convention used everywhere:  True = "may attend", False = "blocked".
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- masks
def make_pad_mask(ids, pad_id=0):
    """ids: (B, L) -> (B, 1, 1, L). Blocks attention TO padding tokens.
    The two singleton dims broadcast over heads and over query positions."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(L, device):
    """(1, 1, L, L) lower-triangular matrix. Row i (query) may only see
    columns 0..i (keys), so a token can never look at future tokens."""
    return torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))[None, None]


# ---------------------------------------------------- positional encoding
class PositionalEncoding(nn.Module):
    """Sinusoidal encoding from 'Attention Is All You Need':
        PE[pos, 2i]   = sin(pos / 10000^(2i/D))
        PE[pos, 2i+1] = cos(pos / 10000^(2i/D))
    Attention is permutation-invariant, so without this the model could not
    tell '12+3' from '21+3'."""

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)                       # (max_len, D)
        pos = torch.arange(max_len).unsqueeze(1).float()         # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))        # (D/2,)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))              # (1, max_len, D), not trained
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                        # x: (B, L, D)
        return self.dropout(x + self.pe[:, : x.size(1)])


# ------------------------------------------------- multi-head attention
class MultiHeadAttention(nn.Module):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V, run in H heads.
    Self-attention: q = k = v = x.  Cross-attention: q = decoder, k = v = encoder."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_attn = None  # stored for visualisation / viva demos

    def _split_heads(self, x):
        B, L, D = x.shape
        # (B, L, D) -> (B, L, H, d_k) -> (B, H, L, d_k)
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, q, k, v, mask=None):
        # q: (B, Lq, D), k and v: (B, Lk, D)
        Q = self._split_heads(self.W_q(q))                      # (B, H, Lq, d_k)
        K = self._split_heads(self.W_k(k))                      # (B, H, Lk, d_k)
        V = self._split_heads(self.W_v(v))                      # (B, H, Lk, d_k)

        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)  # (B, H, Lq, Lk)
        if mask is not None:
            # blocked positions get a huge negative score -> ~0 after softmax
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)                         # each row sums to 1
        self.last_attn = attn.detach()
        out = self.dropout(attn) @ V                             # (B, H, Lq, d_k)

        B, H, Lq, d_k = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Lq, H * d_k)  # concat heads
        return self.W_o(out)                                     # (B, Lq, D)


# ---------------------------------------------------------- feed-forward
class FeedForward(nn.Module):
    """Position-wise FFN: Linear(D -> d_ff) -> GELU -> Linear(d_ff -> D)."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------ layers
class EncoderLayer(nn.Module):
    """Pre-LN residual block:  x = x + Attn(LN(x));  x = x + FFN(LN(x)).
    (Pre-LN = LayerNorm before each sub-layer; trains more stably than the
    original Post-LN, which used x = LN(x + Attn(x)).)"""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, h, mask))   # residual 1
        x = x + self.drop(self.ffn(self.ln2(x)))       # residual 2
        return x


class DecoderLayer(nn.Module):
    """Masked self-attention (+ optional cross-attention) + FFN, all Pre-LN.
    cross=False -> GPT-style block.  cross=True -> T5/original decoder block."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, cross=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross = cross
        if cross:
            self.ln2 = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask, memory=None, mem_mask=None):
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, h, self_mask))
        if self.cross:
            # queries from the decoder, keys/values from the encoder output
            x = x + self.drop(self.cross_attn(self.ln2(x), memory, memory, mem_mask))
        x = x + self.drop(self.ffn(self.ln3(x)))
        return x
