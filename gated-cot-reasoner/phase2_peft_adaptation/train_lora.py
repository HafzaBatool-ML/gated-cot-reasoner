"""Phase 2.2: QLoRA / LoRA supervised fine-tuning."""
import argparse

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import set_seed
from trl import SFTTrainer

from common.config import load_yaml, write_json
from common.modeling import load_base, load_tokenizer
from common.sft import load_split, plot_losses, sft_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase2.yaml")
    cfg = load_yaml(ap.parse_args().config)
    set_seed(cfg["seed"])
    out = cfg["output_dir"]

    tok = load_tokenizer(cfg["model_name"])
    model = load_base(cfg["model_name"], four_bit=cfg["four_bit"])
    model.config.use_cache = False
    if cfg["four_bit"]:
        model = prepare_model_for_kbit_training(model)
    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    if not cfg["four_bit"]:
        model.enable_input_require_grads()
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    max_len = cfg["train"]["max_length"]
    trainer = SFTTrainer(
        model=model, args=sft_args(cfg, out), processing_class=tok,
        train_dataset=load_split(cfg["train_file"], tok, max_len),
        eval_dataset=load_split(cfg["val_file"], tok, max_len))
    trainer.train()

    model.save_pretrained(f"{out}/adapter")
    write_json(f"{out}/run_config.json", {**cfg, "gate": "none", "init_adapter": None,
                                          "trainable_params": trainable, "total_params": total})
    write_json(f"{out}/log_history.json", trainer.state.log_history)
    plot_losses(trainer.state.log_history, f"{out}/loss_curve.png")


if __name__ == "__main__":
    main()
