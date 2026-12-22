# Gen AI Project: Large Reasoning Models (Track F, Gated Attention)

GIK Institute, AIXXX Generative AI. Author: **Hafza Batool (CS2659)**.

Question: does the attention-sink-free gate of Qiu et al. (NeurIPS 2025) help long chain-of-thought reasoning?

|Folder|Content|
|-|-|
|`phase1\_transformers/`|Encoder, decoder and encoder-decoder Transformers written from scratch|
|`gated-cot-reasoner/phase2\_peft\_adaptation/`|Phase 2: verified dataset, QLoRA/LoRA training, GRPO (written, not run)|
|`gated-cot-reasoner/phase3\_reasoning\_synthesis/`|Phase 3: gate retrofit, sink diagnostics, reproduction of the authors' checkpoints|
|`gated-cot-reasoner/outputs/`|Evaluation records, summaries, plots (weights are on Hugging Face)|
|`paper/`|IEEE paper (LaTeX)|

## Main findings

* Authors' checkpoints: first-token attention 0.457 -> 0.075 / 0.033; GSM8K 62.7% -> 65.0% / 66.2% (elementwise p = 0.012); perplexity did not improve.
* Retrofit into DeepSeek-R1-Distill-Qwen-1.5B: no reliable MATH-500 gain over a LoRA control (3 seeds), loops unchanged.
* Phase 2: QLoRA lifted GSM8K accuracy 46.5% -> 58.0% and format compliance 42.5% -> 100%.

## Reproduce

```
cd gated-cot-reasoner
python -m venv .venv \&\& .venv\\Scripts\\activate          # Windows; use source .venv/bin/activate on Linux
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python scripts/download\_weights.py --repo batool23/gated-cot-reasoner
.\\scripts\\eval\_all.ps1          # or: bash scripts/eval\_all.sh
```

Weights: https://huggingface.co/batool23/gated-cot-reasoner
Details: `gated-cot-reasoner/README.md` and the paper in `paper/`.



GitHub: https://github.com/HafzaBatool-ML/gated-cot-reasoner

Hugging Face: https://huggingface.co/batool23/gated-cot-reasoner

