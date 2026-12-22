"""One prompt/answer format shared by training and evaluation."""

SYSTEM = (
    "You are a careful math reasoner. Put your reasoning inside <think></think> "
    "and then only the final result inside <answer></answer>."
)


def build_prompt(tokenizer, question):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_completion(prompt, think, answer, eos):
    body = f"{think.strip()}\n</think>\n<answer>{answer}</answer>{eos}"
    # Some reasoning templates (DeepSeek-R1) already open <think> inside the prompt.
    return body if prompt.rstrip().endswith("<think>") else "<think>\n" + body


def full_output(prompt, completion):
    """Restore the opening tag when the chat template supplied it."""
    return "<think>\n" + completion if prompt.rstrip().endswith("<think>") else completion


def to_prompt_completion(tokenizer, row):
    prompt = build_prompt(tokenizer, row["question"])
    completion = build_completion(prompt, row["think"], row["answer"], tokenizer.eos_token)
    return {"prompt": prompt, "completion": completion}
