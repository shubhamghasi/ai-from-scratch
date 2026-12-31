"""
Look inside a saved model:  python look_inside.py [name of the model]

A .pth file is not text, so an editor cannot show it. PyTorch can read it back.
"""

import sys

import torch

from train import model_file

name = sys.argv[1] if len(sys.argv) > 1 else "car_cat_dog"
saved = torch.load(model_file(name), map_location="cpu")
weights = saved["weights"]
print("Answers it can give:", ", ".join(saved["answers"]))
print("Words it knows:", len(saved["words"]), "\n")

print(f"{'name':<28}{'shape':<20}how many numbers")
for part, numbers in weights.items():
    print(f"{part:<28}{str(list(numbers.shape)):<20}{numbers.numel():,}")
print(f"\nTotal: {sum(n.numel() for n in weights.values()):,} numbers")

print("\nOne small 3x3 filter from the first layer:")
print(weights["eye.0.0.weight"][0][0])
