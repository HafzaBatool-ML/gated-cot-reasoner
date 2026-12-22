"""Phase 3.3: train gates + LoRA. --gate none is the control with the SAME data and budget."""
import argparse

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import set_seed
from trl import SFTTrainer

from common.config import load_yaml, write_json
from common.modeling import load_base, load_tokenizer
from common.sft import load_split, plot_losses, sft_args
from phase3_reasoning_synthesis.gated_attention import attach_gates, gate_parameters, save_gates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase3.yaml")
    ap.add_argument("--gate", choices=["none", "headwise", "elementwise"], default="headwise")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--bias_init", type=float, help="override the gate bias (default: from config)")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    cfg["seed"] = args.seed if args.seed is not None else cfg["seed"]
    set_seed(cfg["seed"])
    if args.bias_init is not None:
        cfg["gate"]["bias_init"] = args.bias_init
    tag = f"_b{args.bias_init:g}" if args.bias_init is not None else ""
    out = f"{cfg['output_dir']}/{args.gate}{tag}_seed{cfg['seed']}"

    tok = load_tokenizer(cfg["model_name"])
    model = load_base(cfg["model_name"])
    model.config.use_cache = False
    if cfg.get("init_adapter"):
        model = PeftModel.from_pretrained(model, cfg["init_adapter"]).merge_and_unload()
    if args.gate != "none":
        attach_gates(model, args.gate, cfg["gate"]["bias_init"])

    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    model.enable_input_require_grads()

    gates = gate_parameters(model)
    for _, p in gates:            # get_peft_model froze them
        p.requires_grad_(True)
    gate_ids = {id(p) for _, p in gates}
    groups = [{"params": [p for p in model.parameters()
                          if p.requires_grad and id(p) not in gate_ids],
               "lr": float(cfg["train"]["lr"])}]
    if gates:
        groups.append({"params": [p for _, p in gates], "lr": float(cfg["gate"]["lr"]),
                       "weight_decay": 0.0})
    n_trainable = sum(p.numel() for g in groups for p in g["params"])
    print(f"gate={args.gate}  trainable parameters={n_trainable:,}")

    max_len = cfg["train"]["max_length"]
    trainer = SFTTrainer(
        model=model, args=sft_args(cfg, out), processing_class=tok,
        train_dataset=load_split(cfg["train_file"], tok, max_len),
        eval_dataset=load_split(cfg["val_file"], tok, max_len),
        optimizers=(torch.optim.AdamW(groups), None))
    trainer.train()

    model.save_pretrained(f"{out}/adapter")
    if gates:
        save_gates(model, f"{out}/gates.pt")
    write_json(f"{out}/run_config.json", {**cfg, "gate": args.gate,
                                          "gate_bias_init": cfg["gate"]["bias_init"],
                                          "trainable_params": n_trainable})
    write_json(f"{out}/log_history.json", trainer.state.log_history)
    plot_losses(trainer.state.log_history, f"{out}/loss_curve.png")


if __name__ == "__main__":
    main()