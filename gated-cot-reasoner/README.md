# Gated-CoT Reasoner (Track F)

Phase 2: LoRA/QLoRA reasoning adaptation. Phase 3: reproduce Gated Attention
(Qiu et al., NeurIPS 2025, arXiv:2505.06708) and retrofit it into a pretrained reasoning LLM.

## Layout
    common/                          prompt format, verifier, model loading, data
    phase2_peft_adaptation/          prepare_data, train_lora, train_grpo (bonus)
    phase3_reasoning_synthesis/      gated_attention, train_gated, diagnose_sinks
      reproduction/                  authors' checkpoints (separate environment)
    evaluate.py, compare.py          shared evaluation and ablation table
    configs/                         all hyperparameters
    tests/                           CPU sanity tests

## 0. Setup
Edit in VS Code on your PC; train on a GPU (Colab/Kaggle T4 terminal, or a lab server).
`git push` from the PC, `git clone` on the GPU machine. Run every command from the repo root.
On Windows, activate with `.venv\Scripts\activate`.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m tests.test_gates

## 1. Phase 2: data
    python -m phase2_peft_adaptation.prepare_data --mode gsm8k --n 600           # quick pipeline check
    python -m phase2_peft_adaptation.prepare_data --mode distill --n 500         # final: verified teacher traces
Read 30 samples by hand before training, and record what you reject and why (viva).
Traces from the teacher can be long; check how many `train_lora` drops at `max_length`.

## 2. Phase 2: train and ablate
    python -m phase2_peft_adaptation.train_lora
    python evaluate.py --name base --n 200
    python evaluate.py --name sft  --n 200 --run outputs/phase2_sft
    python compare.py
Bonus (GRPO, +4):
    python -m phase2_peft_adaptation.train_grpo
    python evaluate.py --name grpo --n 200 --run outputs/phase2_grpo

## 3. Phase 3.2: reproduction
In a second environment:

    python -m venv .venv-repro && source .venv-repro/bin/activate
    pip install -r phase3_reasoning_synthesis/reproduction/requirements.txt
    python phase3_reasoning_synthesis/reproduction/reproduce_official.py
Also clone https://github.com/qiuzh20/gated_attention into `third_party/` and be able to explain
`Qwen3Attention` in `modeling_qwen3.py`. Record the commit hash you used.

The official repo has model code and a demo, but no training code. Its checkpoints are 1B models.
Ask your instructor whether this counts as the reproduction, since the handout expects
GSM8K/MATH on Qwen2.5 or Llama.

## 4. Phase 3.3: extension
    python -m phase2_peft_adaptation.prepare_data --mode distill --n 500 --out data/phase3
    python -m phase3_reasoning_synthesis.train_gated --gate none          # control
    python -m phase3_reasoning_synthesis.train_gated --gate headwise
    python -m phase3_reasoning_synthesis.train_gated --gate elementwise

    M=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
    A="--model $M --dataset math500 --n 100 --max_new_tokens 4096"
    python evaluate.py --name r1_base $A
    python evaluate.py --name r1_control     $A --run outputs/phase3/none_seed42
    python evaluate.py --name r1_headwise    $A --run outputs/phase3/headwise_seed42
    python evaluate.py --name r1_elementwise $A --run outputs/phase3/elementwise_seed42

    python -m phase3_reasoning_synthesis.diagnose_sinks --runs \
        control=outputs/phase3/none_seed42 headwise=outputs/phase3/headwise_seed42 \
        elementwise=outputs/phase3/elementwise_seed42
Repeat training with `--seed 43` and `--seed 44` if GPU time allows.

pass@k bonus (+4), for each model:

    python evaluate.py --name k_headwise --model $M --run outputs/phase3/headwise_seed42 \
        --dataset math500 --levels 4 5 --n 30 --k 64 --max_new_tokens 4096
This is expensive. Try `--k 16` first.

## Ablation table for the report
| Arm | Gate | LoRA | Answers |
|---|---|---|---|
| base | none | none | starting point |
| control | none | yes | what extra training alone does |
| headwise | 1 per head | yes | effect of the gate (compare with control) |
| elementwise | 1 per head dim | yes | does finer gating matter; note the extra parameters |

## Limitations to state honestly
1. The paper trains gated models from scratch. Retrofitting a frozen softmax model is our hypothesis,
   not a claim of the paper. A null result is a valid finding.
2. A gate does not change the softmax normalisation. Report raw AND effective (gate x attention)
   first-token mass.
3. A gate does not shrink the KV cache: K and V are stored exactly as before.
4. GSM8K training traces are far shorter than 4k-16k tokens. Report accuracy by output length
   (from `*.records.jsonl`) before claiming anything about long horizons.
5. With 100 problems, differences of a few points are noise. Use the same problems for every arm
   and report a paired bootstrap interval.

## Viva: be ready to explain
- LoRA: h = Wx + (alpha/r) B A x. Why is B initialised to zero? Count the trainable parameters.
- QLoRA: what NF4 stores, and why the adapters stay in higher precision.
- Gate shapes: (B,T,H) headwise, repeated head_dim times, against attention output (B,T,H*d).
- Why bias_init = 4, and why gates get a larger learning rate.
- Why the gate is computed from the block input and applied before W_o.
- `completion_only_loss`: which labels are -100.
- GRPO: advantage = (reward - group mean) / group std. No critic.
- pass@k estimator: 1 - C(n-c, k) / C(n, k).

## Status
Tested on CPU with a tiny random model (transformers 5.27.1, trl 1.20.0, peft 0.22.0):
data conversion, LoRA, GRPO, three gate arms, evaluation, gate save/load, sink diagnostics.
NOT tested: 4-bit QLoRA, teacher distillation, real model downloads, the reproduction script,
and the pass@k run at full size. Do a small run first. Training saves only at the end.
