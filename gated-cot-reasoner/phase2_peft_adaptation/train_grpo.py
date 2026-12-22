"""Bonus: GRPO with verifiable rewards on top of the SFT adapter."""
import argparse

import torch
from datasets import Dataset
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer

from common.config import load_yaml, read_jsonl, write_json
from common.formatting import build_prompt, full_output
from common.modeling import compute_dtype, load_base, load_tokenizer
from common.verifier import extract_answer, format_ok, is_correct


def format_reward(prompts, completions, **kwargs):
    return [float(format_ok(full_output(p, c))) for p, c in zip(prompts, completions)]


def answer_reward(prompts, completions, gold, **kwargs):
    return [2.0 * is_correct(extract_answer(c, strict=True), g)
            for c, g in zip(completions, gold)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase2.yaml")
    cfg = load_yaml(ap.parse_args().config)
    g = cfg["grpo"]
    set_seed(cfg["seed"])

    tok = load_tokenizer(cfg["model_name"])
    tok.padding_side = "left"
    model = load_base(cfg["model_name"], four_bit=cfg["four_bit"])
    if cfg["four_bit"]:
        model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(model, g["sft_adapter"], is_trainable=True)

    data = Dataset.from_list([{"prompt": build_prompt(tok, r["question"]), "gold": r["answer"]}
                              for r in read_jsonl(cfg["train_file"])])
    args = GRPOConfig(
        output_dir=g["output_dir"], learning_rate=float(g["lr"]),
        per_device_train_batch_size=g["batch_size"], num_generations=g["num_generations"],
        max_completion_length=g["max_completion_length"], max_steps=g["max_steps"],
        gradient_checkpointing=True, logging_steps=5, save_strategy="no", report_to="none",
        bf16=compute_dtype() == torch.bfloat16, fp16=compute_dtype() == torch.float16,
        use_cpu=not torch.cuda.is_available(), seed=cfg["seed"])
    trainer = GRPOTrainer(model=model, args=args, processing_class=tok, train_dataset=data,
                          reward_funcs=[format_reward, answer_reward])
    trainer.train()

    out = g["output_dir"]
    trainer.model.save_pretrained(f"{out}/adapter")
    write_json(f"{out}/run_config.json", {**cfg, "gate": "none", "init_adapter": None})
    write_json(f"{out}/log_history.json", trainer.state.log_history)


if __name__ == "__main__":
    main()
