"""
Character tokenizer + three synthetic reasoning datasets (generated in code,
so they are reproducible from a seed and need no downloads):

  1. Classification  : reasoning question  -> {math, code, logic}
  2. Reasoning traces: "Q:47+38 <think>...</think><answer>85</answer>"
  3. CoT compression : verbose chain-of-thought -> "<answer>14</answer>"
"""
import random
import string

import torch
from torch.utils.data import Dataset

PAD, BOS, EOS, UNK, CLS = 0, 1, 2, 3, 4
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<cls>"]
IGNORE = -100  # label value that cross-entropy skips


# ------------------------------------------------------------ tokenizer
class CharTokenizer:
    """One token per character. Tiny vocab (100), no training needed, and
    digits are separate tokens, which makes arithmetic easy to learn."""

    def __init__(self):
        chars = list(string.printable[:95])  # digits, letters, punctuation, space
        self.itos = SPECIALS + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text, bos=False, eos=False, cls=False):
        ids = [self.stoi.get(c, UNK) for c in text]
        if cls:
            ids = [CLS] + ids
        if bos:
            ids = [BOS] + ids
        if eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(self.itos[i])
        return "".join(out)


def pad_batch(seqs, value=PAD):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (L - len(s)) for s in seqs], dtype=torch.long)


# ---------------------------------------------- 1. classification data
LABELS = ["math", "code", "logic"]
NAMES = ["Ali", "Sara", "Hina", "Omar", "Zoya", "Bilal", "Ayesha", "Hamza"]
NOUNS = ["cats", "birds", "robots", "students", "trees", "doctors", "poets", "planets"]
WORDS = ["apple", "graph", "matrix", "tensor", "loop", "model", "token"]
ITEMS = ["apples", "books", "pens", "coins", "marbles", "stickers"]


def _pick(r, templates):
    """Return (question, template_index) so we can hold whole templates out."""
    i = r.randrange(len(templates))
    return templates[i], i


def _math_q(r):
    a, b, c = r.randint(2, 99), r.randint(2, 99), r.randint(2, 99)
    return _pick(r, [
        f"What is {a} + {b}?",
        f"Compute {a} * {b}.",
        f"Solve for x: {a}x + {b} = {c}.",
        f"What is {a}% of {b}?",
        f"Find the remainder when {a} is divided by {b}.",
        f"What is the derivative of {a}x^2 + {b}x?",
        f"Calculate the sum of {a}, {b} and {c}.",
        f"Simplify the fraction {a}/{b}.",
        f"What is the integral of {a}x dx?",
        f"Solve the equation x^2 = {a * a}.",
        f"What is the product of {a} and {b} divided by {c}?",
        f"If a triangle has sides {a} and {b}, what is the hypotenuse?",
        f"How much is {a} minus {b} plus {c}?",
    ])


def _code_q(r):
    a, b, c = r.randint(2, 99), r.randint(2, 99), r.randint(2, 99)
    return _pick(r, [
        f"What does print({a} + {b}) output in Python?",
        f"What is the value of len('{r.choice(WORDS)}')?",
        f"def f(x): return x * {a}. What is f({b})?",
        f"s = 0; for i in range({a % 10 + 2}): s += i. What is s?",
        f"What does [{a}, {b}, {c}][1] return?",
        f"What is the output of '{r.choice(WORDS)}'.upper()?",
        f"What does the Python function sum([{a}, {b}]) return?",
        f"In Python, what is type({a} / {b})?",
        f"What will this code print: for i in range({a % 5 + 1}): print(i)",
        f"def g(s): return s[::-1]. What is g('{r.choice(WORDS)}')?",
        f"What is the output of print('{r.choice(WORDS)}'[0])?",
        f"x = {a}; x //= {b % 9 + 2}. What is x?",
        f"What does the code print(max({a}, {b})) display?",
    ])


def _logic_q(r):
    x, y, z = r.sample(NOUNS, 3)
    n1, n2, n3 = r.sample(NAMES, 3)
    a, b, c = r.randint(2, 99), r.randint(2, 99), r.randint(2, 99)
    t1, t2 = r.choice(["True", "False"]), r.choice(["True", "False"])
    return _pick(r, [
        f"If all {x} are {y} and all {y} are {z}, are all {x} {z}?",
        f"True or False: not ({t1} and {t2}).",
        f"{n1} is taller than {n2}. {n2} is taller than {n3}. Who is shortest?",
        f"If it rains, the ground is wet. The ground is not wet. Did it rain?",
        f"Is the statement '{a} > {b} or {b} > {c}' true?",
        f"Some {x} are {y}. Does it follow that some {y} are {x}?",
        f"If {n1} is older than {n2}, is {n2} younger than {n1}?",
        f"No {x} are {y}. All {z} are {x}. Can a {z[:-1]} be a {y[:-1]}?",
        f"True or False: if A implies B and B is false, then A is false.",
        f"Either {n1} or {n2} took the pen. {n1} did not. Who took it?",
        f"{n1} always lies. {n1} says '{n2} is honest'. Is {n2} honest?",
        f"If all {x} can fly and {n1} is one of the {x}, can {n1} fly?",
    ])


def gen_classification(n, seed=0, heldout_templates=(11, 12)):
    """Returns (seen, heldout). Templates 11-12 of every class never appears in
    training, so 'heldout' measures generalisation to NEW phrasings rather than
    memorisation of the templates."""
    r = random.Random(seed)
    makers = [_math_q, _code_q, _logic_q]
    seen, heldout = [], []
    while len(seen) < n:
        label = len(seen) % 3                  # balanced classes
        text, t = makers[label](r)
        (heldout if t in heldout_templates else seen).append((text, label))
    r.shuffle(seen)
    return seen, heldout


class ClassificationDataset(Dataset):
    def __init__(self, data, tok, max_len=128):
        self.items = [(tok.encode(t, cls=True)[:max_len], y) for t, y in data]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_cls(batch):
    ids, ys = zip(*batch)
    return pad_batch(list(ids)), torch.tensor(ys)


# ------------------------------------- 2. step-by-step reasoning traces
def addition_trace(a, b, width=3):
    """Column addition, right to left. Each step: x+y+carry=s wDigit cCarry.
    Operands are zero-padded to a fixed width (47 -> 047) so that column i of
    both numbers always sits at the same offset from the end of the prompt;
    this makes the 'which digit do I copy?' attention pattern much easier."""
    sa, sb = str(a).zfill(width), str(b).zfill(width)
    da, db = sa[::-1], sb[::-1]
    carry, steps = 0, []
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        s = x + y + carry
        steps.append(f"{x}+{y}+{carry}={s} w{s % 10} c{s // 10}")
        carry = s // 10
    prompt = f"Q:{sa}+{sb} <think>"
    completion = f"{'; '.join(steps)}</think><answer>{a + b}</answer>"
    return prompt, completion


def gen_traces(n, seed=0, exclude=None):
    r = random.Random(seed)
    data, seen = [], set(exclude or [])
    while len(data) < n:
        a, b = r.randint(10, 999), r.randint(10, 999)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        data.append((a, b) + addition_trace(a, b))
    return data  # list of (a, b, prompt, completion)


class TraceDataset(Dataset):
    """Next-token prediction. Loss only on the completion (the <think> trace
    and answer), not on the random question digits: same idea as
    completion-only SFT you will use in Phase 2."""

    def __init__(self, data, tok, max_len=128):
        self.items = []
        for _, _, prompt, completion in data:
            p = tok.encode(prompt, bos=True)
            c = tok.encode(completion, eos=True)
            seq = (p + c)[:max_len + 1]
            inp = seq[:-1]                                   # x_0 .. x_{n-1}
            labels = ([IGNORE] * len(p) + c)[1:len(seq)]     # x_1 .. x_n, prompt masked
            self.items.append((inp, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_lm(batch):
    inp, lab = zip(*batch)
    return pad_batch(list(inp)), pad_batch(list(lab), value=IGNORE)


# ------------------------------------------ 3. CoT -> concise answer
def cot_example(r):
    name, item = r.choice(NAMES), r.choice(ITEMS)
    val = r.randint(2, 40)
    parts = [f"{name} has {val} {item}."]
    corrected = False
    for _ in range(r.randint(1, 3)):
        op = r.choice(["+", "-", "*"])
        if op == "+":
            k = r.randint(1, 30); new = val + k; lead = f"Then {name} gets {k} more:"
        elif op == "-":
            k = r.randint(1, max(1, val - 1)); new = val - k; lead = f"Then {name} gives {k} away:"
        else:
            k = r.randint(2, 3); new = val * k; lead = f"Then it is multiplied by {k}:"
        if r.random() < 0.3:  # self-correction: a wrong step, then the fix
            wrong = new + r.choice([-2, -1, 1, 2])
            parts.append(f"{lead} {val} {op} {k} = {wrong}. Wait, no: {val} {op} {k} = {new}.")
            corrected = True
        else:
            parts.append(f"{lead} {val} {op} {k} = {new}.")
        val = new
    explicit = r.random() < 0.5
    parts.append(f"So the final answer is {val}." if explicit else "Let me stop here.")
    return {"src": " ".join(parts), "tgt": f"<answer>{val}</answer>",
            "answer": val, "corrected": corrected, "explicit": explicit}


def gen_cot(n, seed=0, max_len=256):
    r = random.Random(seed)
    data = []
    while len(data) < n:
        ex = cot_example(r)
        if len(ex["src"]) < max_len:
            data.append(ex)
    return data


class CoTDataset(Dataset):
    """Teacher forcing: decoder input = <bos> y, target = y <eos>."""

    def __init__(self, data, tok):
        self.items = []
        for ex in data:
            src = tok.encode(ex["src"])
            tgt = tok.encode(ex["tgt"], bos=True, eos=True)
            self.items.append((src, tgt[:-1], tgt[1:]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_s2s(batch):
    src, tin, tout = zip(*batch)
    return pad_batch(list(src)), pad_batch(list(tin)), pad_batch(list(tout), value=IGNORE)
