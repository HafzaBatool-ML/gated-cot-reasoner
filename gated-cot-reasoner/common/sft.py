"""Data loading shared by Phase 2 and Phase 3 training."""
from datasets import Dataset

from common.config import read_jsonl
from common.formatting import to_prompt_completion


def load_split(path, tokenizer, max_length):
    rows = [to_prompt_completion(tokenizer, r) for r in read_jsonl(path)]
    kept = [r for r in rows
            if len(tokenizer(r["prompt"] + r["completion"],
                             add_special_tokens=False).input_ids) <= max_length]
    print(f"{path}: kept {len(kept)}/{len(rows)} (max_length={max_length})")
    if not kept:
        raise ValueError("All samples exceed max_length.")
    return Dataset.from_list(kept)


def sft_args(cfg, output_dir):
    import torch
    from trl import SFTConfig
    from common.modeling import compute_dtype
    t = cfg["train"]
    return SFTConfig(
        output_dir=output_dir, num_train_epochs=t["epochs"], learning_rate=float(t["lr"]),
        per_device_train_batch_size=t["batch_size"], per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"], gradient_checkpointing=True,
        max_length=t["max_length"], completion_only_loss=True, logging_steps=5,
        eval_strategy="epoch", save_strategy="no", lr_scheduler_type="cosine", warmup_steps=10,
        bf16=compute_dtype() == torch.bfloat16, fp16=compute_dtype() == torch.float16,
        use_cpu=not torch.cuda.is_available(), seed=cfg["seed"], report_to="none")


def plot_losses(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure()
    for key in ("loss", "eval_loss"):
        pts = [(h["step"], h[key]) for h in history if key in h]
        if pts:
            plt.plot(*zip(*pts), marker="o", label=key)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.savefig(path, dpi=150)
    plt.close()
