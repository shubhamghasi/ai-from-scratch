"""
Load the training text and turn characters into numbers ("tokens").

A model cannot read letters, only numbers. So we fix a small alphabet (the
"vocabulary") and give each character an id:  ' '->0, '.'->1, 'a'->2, ...
Turning text into ids is called encoding; turning ids back is decoding.
Real models use tokens that are pieces of words (stage 6); here one token is
one character, which keeps everything small enough to inspect by eye.
"""

import os
import re

VOCAB = list(" .abcdefghijklmnopqrstuvwxyz")   # 28 tokens
STOI = {ch: i for i, ch in enumerate(VOCAB)}   # string -> id
ITOS = {i: ch for i, ch in enumerate(VOCAB)}   # id -> string

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "alice.txt")


def load_text(path=DATA_PATH):
    raw = open(path, encoding="utf-8").read()

    # Keep only the book itself, not the Project Gutenberg licence around it.
    start = raw.find("*** START OF")
    end = raw.find("*** END OF")
    if start != -1 and end != -1:
        raw = raw[raw.find("\n", start) + 1:end]

    # Simplify to our 28-character alphabet: lowercase letters, space, and
    # '.' for any sentence end. Everything else is dropped.
    text = raw.lower()
    text = re.sub(r"[!?;]", ".", text)
    text = re.sub(r"\s+", " ", text)
    text = "".join(ch for ch in text if ch in STOI)
    text = re.sub(r" +", " ", text)
    return text.strip()


def encode(text):
    return [STOI[ch] for ch in text]


def decode(ids):
    return "".join(ITOS[i] for i in ids)


def train_val_split(ids, fraction=0.9):
    """
    Keep the last 10% of the book aside as "validation" data. The model never
    trains on it, so its loss there tells us how well the model does on text
    it has not seen, which is what we actually care about.
    """
    cut = int(len(ids) * fraction)
    return ids[:cut], ids[cut:]


if __name__ == "__main__":
    text = load_text()
    print(f"{len(text):,} characters, vocabulary of {len(VOCAB)}")
    print("First 200 characters:\n" + text[:200])
    print("\nAs token ids:\n", encode(text[:40]))
