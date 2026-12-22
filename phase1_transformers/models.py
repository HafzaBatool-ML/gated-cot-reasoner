"""The three Transformer variants required by Phase 1."""
import math

import torch
import torch.nn as nn

from modules import (DecoderLayer, EncoderLayer, PositionalEncoding,
                     make_causal_mask, make_pad_mask)


def init_weights(module):
    """GPT-2 style init: small normal weights (std 0.02), zero biases.
    PyTorch's default nn.Embedding init is N(0, 1); with weight tying that makes
    the initial logits huge (initial loss ~30 instead of ln(vocab) ~ 4.6)."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.Embedding) and module.padding_idx is not None:
        with torch.no_grad():
            module.weight[module.padding_idx].zero_()


class EncoderClassifier(nn.Module):
    """BERT-style: bidirectional self-attention (padding mask only), then the
    final vector of the [CLS] token (position 0) goes into a linear classifier."""

    def __init__(self, vocab_size, n_classes, d_model=128, n_heads=4, n_layers=2,
                 d_ff=512, max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.apply(init_weights)

    def forward(self, ids):                                   # ids: (B, L)
        mask = make_pad_mask(ids, self.pad_id)                # (B, 1, 1, L)
        x = self.pos(self.embed(ids) * math.sqrt(self.d_model))  # (B, L, D)
        for layer in self.layers:
            x = layer(x, mask)
        cls = self.ln_f(x)[:, 0]                              # (B, D) the [CLS] vector
        return self.head(cls)                                 # (B, n_classes) logits


class DecoderLM(nn.Module):
    """GPT-style: causal self-attention only, predicts the next token."""

    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, d_ff=512,
                 max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.d_model, self.max_len = pad_id, d_model, max_len
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout, cross=False) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight              # weight tying (as in GPT-2)
        self.apply(init_weights)

    def forward(self, ids):                                   # ids: (B, L)
        L = ids.size(1)
        # combine: no attending to padding AND no attending to the future
        mask = make_pad_mask(ids, self.pad_id) & make_causal_mask(L, ids.device)  # (B,1,L,L)
        x = self.pos(self.embed(ids) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, mask)
        return self.lm_head(self.ln_f(x))                     # (B, L, vocab)

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=100, eos_id=2):
        """Greedy decoding: append the argmax token one step at a time."""
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.max_len:])             # crop to context window
            nxt = logits[:, -1].argmax(-1, keepdim=True)      # (B, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if (nxt == eos_id).all():
                break
        return ids


class Seq2SeqTransformer(nn.Module):
    """T5-style encoder-decoder. Encoder reads the long CoT (bidirectional);
    decoder writes the short answer (causal) while cross-attending to the encoder."""

    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, d_ff=512,
                 max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)  # shared src/tgt
        self.pos = PositionalEncoding(d_model, max_len, dropout)
        self.enc_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.enc_ln = nn.LayerNorm(d_model)
        self.dec_layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout, cross=True) for _ in range(n_layers)])
        self.dec_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.apply(init_weights)

    def encode(self, src):                                    # src: (B, Ls)
        src_mask = make_pad_mask(src, self.pad_id)            # (B, 1, 1, Ls)
        x = self.pos(self.embed(src) * math.sqrt(self.d_model))
        for layer in self.enc_layers:
            x = layer(x, src_mask)
        return self.enc_ln(x), src_mask                       # memory: (B, Ls, D)

    def decode(self, tgt, memory, src_mask):                  # tgt: (B, Lt)
        Lt = tgt.size(1)
        tgt_mask = make_pad_mask(tgt, self.pad_id) & make_causal_mask(Lt, tgt.device)
        x = self.pos(self.embed(tgt) * math.sqrt(self.d_model))
        for layer in self.dec_layers:
            x = layer(x, tgt_mask, memory, src_mask)          # src_mask hides encoder padding
        return self.lm_head(self.dec_ln(x))                   # (B, Lt, vocab)

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def generate(self, src, bos_id=1, eos_id=2, max_new_tokens=30):
        self.eval()
        memory, src_mask = self.encode(src)                   # encode ONCE
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_new_tokens):
            nxt = self.decode(ys, memory, src_mask)[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
            if (nxt == eos_id).all():
                break
        return ys
