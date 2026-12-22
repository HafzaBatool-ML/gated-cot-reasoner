"""Unit tests for shapes and masks. Run before training and show in the viva:
    python test_masks.py
"""
import torch

from models import DecoderLM, EncoderClassifier, Seq2SeqTransformer
from modules import MultiHeadAttention, make_causal_mask, make_pad_mask

torch.manual_seed(0)
B, L, D, H, V = 2, 6, 32, 4, 100

# 1) mask shapes and values
ids = torch.tensor([[5, 6, 7, 0, 0, 0], [5, 6, 7, 8, 9, 10]])   # 0 = PAD
pad = make_pad_mask(ids)
causal = make_causal_mask(L, ids.device)
assert pad.shape == (B, 1, 1, L) and causal.shape == (1, 1, L, L)
assert pad[0, 0, 0].tolist() == [True, True, True, False, False, False]
assert causal[0, 0, 2].tolist() == [True, True, True, False, False, False]
print("combined decoder mask for sequence 0 (1 = may attend):")
print((pad & causal)[0, 0].int())

# 2) attention never puts weight on blocked positions
mha = MultiHeadAttention(D, H, dropout=0.0)
x = torch.randn(B, L, D)
y = mha(x, x, x, pad & causal)
attn = mha.last_attn                                    # (B, H, L, L)
assert y.shape == (B, L, D) and attn.shape == (B, H, L, L)
assert torch.allclose(attn.sum(-1), torch.ones(B, H, L))  # rows sum to 1
assert attn[0, :, :, 3:].abs().max() < 1e-6               # no weight on PAD keys
assert torch.triu(attn[1], diagonal=1).abs().max() < 1e-6  # no weight on the future

# 3) causality test: changing a FUTURE token must not change earlier outputs
lm = DecoderLM(V, d_model=D, n_heads=H, n_layers=2, max_len=32, dropout=0.0).eval()
a = torch.randint(5, V, (1, L)); b = a.clone(); b[0, -1] = (a[0, -1] + 1) % V
assert torch.allclose(lm(a)[0, :-1], lm(b)[0, :-1], atol=1e-5)

# 4) model output shapes
enc = EncoderClassifier(V, 3, d_model=D, n_heads=H, n_layers=2, max_len=32)
assert enc(ids).shape == (B, 3)
s2s = Seq2SeqTransformer(V, d_model=D, n_heads=H, n_layers=2, max_len=32)
assert s2s(ids, ids[:, :4]).shape == (B, 4, V)
print("All shape and mask tests passed.")
