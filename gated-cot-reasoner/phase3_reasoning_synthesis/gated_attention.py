"""Retrofit the paper's G1 gate onto a pretrained Hugging Face decoder.

    y = sigmoid(x W_g + b) * SDPA(Q, K, V)      then      out = y W_o

x is the input of the attention block (batch, seq, hidden).
headwise:    one gate per head           -> (batch, seq, heads)
elementwise: one gate per head dimension -> (batch, seq, heads * head_dim)

Two hooks are used, so transformers' own attention code (SDPA, KV cache) is untouched:
  1. before self_attn: compute the gate from x
  2. before o_proj:    multiply the attention output by the gate
"""
import torch
from torch import nn

GATE_NAME = "ga_gate"


def _attention_modules(model):
    found = [m for n, m in model.named_modules()
             if n.endswith("self_attn") and hasattr(m, "o_proj")]
    if not found:
        raise ValueError("No self_attn blocks found (expected Qwen2/Qwen3/Llama).")
    return found


def _compute_gate(module, args, kwargs):
    x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
    gate = getattr(module, GATE_NAME)
    module._gate = torch.sigmoid(gate(x.to(gate.weight.dtype)))


def attach_gates(model, gate_type="headwise", bias_init=4.0):
    if gate_type not in ("headwise", "elementwise"):
        raise ValueError(f"unknown gate type: {gate_type}")
    cfg = model.config
    heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    out_dim = heads if gate_type == "headwise" else heads * head_dim

    for attn in _attention_modules(model):
        gate = nn.Linear(cfg.hidden_size, out_dim, bias=True)
        nn.init.zeros_(gate.weight)
        nn.init.constant_(gate.bias, bias_init)
        gate.to(next(attn.parameters()).device, torch.float32)
        attn.add_module(GATE_NAME, gate)

        def apply_gate(o_proj, args, attn=attn):
            y, g = args[0], attn._gate
            if gate_type == "headwise":
                g = g.repeat_interleave(head_dim, dim=-1)
            return (y * g.to(y.dtype),)

        attn.register_forward_pre_hook(_compute_gate, with_kwargs=True)
        attn.o_proj.register_forward_pre_hook(apply_gate)
    return model


def gate_parameters(model):
    return [(n, p) for n, p in model.named_parameters() if f".{GATE_NAME}." in n]


def _portable(name):
    """PEFT prefixes parameter names; strip that so gates load into an unwrapped model."""
    return name.replace("base_model.model.", "")


def save_gates(model, path):
    torch.save({_portable(n): p.detach().cpu() for n, p in gate_parameters(model)}, path)


def load_gates(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    params = {_portable(n): p for n, p in gate_parameters(model)}
    if set(saved) != set(params):
        raise ValueError("Gate checkpoint does not match this model (same load order needed).")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved[name])
