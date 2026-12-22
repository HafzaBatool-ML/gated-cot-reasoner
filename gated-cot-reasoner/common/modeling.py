import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def compute_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    # T4 (free Colab/Kaggle) has no bf16 support.
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(name, four_bit=False, attn="sdpa"):
    kwargs = {"dtype": compute_dtype(), "attn_implementation": attn, "use_kernels": False}
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype(), bnb_4bit_use_double_quant=True)
    return AutoModelForCausalLM.from_pretrained(name, **kwargs)


def load_for_eval(model_name, run=None, attn="sdpa", four_bit=False):
    """run = None (base), a Phase 2 output folder, or a Phase 3 output folder."""
    run_cfg = {}
    if run and (Path(run) / "run_config.json").exists():
        run_cfg = json.loads((Path(run) / "run_config.json").read_text())
        model_name = run_cfg.get("model_name", model_name)
    model = load_base(model_name, four_bit=four_bit, attn=attn)

    if run_cfg.get("init_adapter"):
        model = PeftModel.from_pretrained(model, run_cfg["init_adapter"]).merge_and_unload()
    gate_type = run_cfg.get("gate", "none")
    if gate_type != "none":
        from phase3_reasoning_synthesis.gated_attention import attach_gates, load_gates
        attach_gates(model, gate_type)
        load_gates(model, Path(run) / "gates.pt")
    if run:
        adapter = Path(run) / "adapter"
        if not adapter.exists():
            raise FileNotFoundError(f"No adapter folder in {run}")
        model = PeftModel.from_pretrained(model, str(adapter))
    return model.eval(), load_tokenizer(model_name)
