"""Runs on CPU with a tiny random model, no downloads:  python -m tests.test_gates"""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from common.verifier import extract_answer, format_ok, is_correct
from phase3_reasoning_synthesis.gated_attention import attach_gates, gate_parameters


def tiny():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2)).eval()


def main():
    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        reference = tiny()(ids).logits
        for kind in ("headwise", "elementwise"):
            open_gate = attach_gates(tiny(), kind, bias_init=40.0)
            assert torch.allclose(open_gate(ids).logits, reference, atol=1e-5), "open gate != base"
            half = attach_gates(tiny(), kind, bias_init=0.0)
            assert not torch.allclose(half(ids).logits, reference), "gate has no effect"

    model = attach_gates(tiny(), "headwise")
    model(ids, labels=ids).loss.backward()
    assert all(p.grad is not None for _, p in gate_parameters(model)), "no gate gradient"

    text = "<think>\n2+2=4\n</think>\n<answer>4</answer>"
    assert format_ok(text) and is_correct(extract_answer(text), "4")
    assert is_correct("\\frac{1}{2}", "0.5") and not is_correct("__import__('os')", "1")
    print("All tests passed.")


if __name__ == "__main__":
    main()
