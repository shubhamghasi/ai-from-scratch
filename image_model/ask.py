"""
Ask the trained model about a picture:

    python ask.py photo.jpg "kya ye car hai?"                  uses car_cat_dog
    python ask.py photo.jpg "kya ye car hai?" animals_128

Only the file in models/ is needed. The training pictures are not read here.
"""

import sys

import torch
from PIL import Image, ImageOps

from model import prepare
from questions import DATASETS, SIZES, encode, unknown_words
from train import load_model


def ask(image, question, name):
    model, vocab, answers = load_model(name)
    ids = encode(question, vocab)
    if not any(ids):
        return {"answer": None, "unknown": unknown_words(question, vocab)}
    pixels = prepare(ImageOps.exif_transpose(image).convert("RGB"), SIZES[name]).unsqueeze(0)
    with torch.no_grad():
        probs = model(pixels, torch.tensor([ids])).softmax(1)[0]   # scores -> add up to 1
    return {
        "answer": answers[int(probs.argmax())],
        "probs": sorted(([a, float(p)] for a, p in zip(answers, probs)), key=lambda x: -x[1]),
        "unknown": unknown_words(question, vocab),
    }


if __name__ == "__main__":
    name = sys.argv[3] if len(sys.argv) == 4 else "car_cat_dog"
    if len(sys.argv) not in (3, 4) or name not in DATASETS:
        sys.exit(f'Usage: python ask.py photo.jpg "kya ye car hai?" [{" or ".join(DATASETS)}]')
    result = ask(Image.open(sys.argv[1]), sys.argv[2], name)
    print("Answer:", result["answer"])
    for name, p in result.get("probs", [])[:3]:
        print(f"  {name}: {p:.1%}")
    if result["unknown"]:
        print("Words it never learned:", ", ".join(result["unknown"]))
