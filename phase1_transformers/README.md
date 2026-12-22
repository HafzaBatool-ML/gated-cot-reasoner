# Phase 1 — Minimal Transformers from Scratch

Three Transformer variants written from scratch in PyTorch (no `nn.Transformer`,
no `nn.MultiheadAttention`).

| Variant | Script | Task | Metric |
|---|---|---|---|
| Encoder-only (BERT) | `train_encoder.py` | question -> math / code / logic | accuracy (seen vs held-out templates) |
| Decoder-only (GPT) | `train_decoder.py` | `Q:047+038 <think>...</think><answer>85</answer>` | answer accuracy, format compliance, length |
| Encoder-Decoder (T5) | `train_seq2seq.py` | verbose CoT -> `<answer>N</answer>` | exact match (all / self-correction / no explicit final) |

## Run (Colab, Runtime -> GPU)
```bash
pip install -r requirements.txt
python test_masks.py        # shape + mask + causality tests
python train_encoder.py
python train_decoder.py
python train_seq2seq.py
```
Every script accepts flags, e.g. `python train_decoder.py --epochs 25 --seed 1`.

## Outputs (`outputs/<variant>/`)
`loss_curve.png`, `sanity_checks.txt` (3 qualitative checks), `metrics.json`,
`model.pt`, and attention heatmaps (`attention_layer0_head0.png`, `cross_attention.png`).

## Design choices (defend these in the viva)
- **Masks:** boolean, `True` = may attend. Pad mask `(B,1,1,L)`, causal mask `(1,1,L,L)`,
  combined with `&` and broadcast to the score tensor `(B,H,Lq,Lk)`.
- **Pre-LN residual blocks:** `x = x + Sublayer(LN(x))`; more stable than Post-LN.
- **Weight tying + init std 0.02:** initial loss ~ ln(vocab=100) ~ 4.6.
- **Completion-only loss** in the decoder: prompt tokens get label -100 (same idea as SFT in Phase 2).
- **Zero-padded operands** (47 -> 047): fixed column positions make digit copying learnable.
- **Held-out templates** in the encoder task expose shortcut learning (seen vs unseen gap).
