"""Make new pictures:   python generate.py cat [seed]     (saves cat.png)"""

import random
import sys

import torch

from data import CLASSES
from diffusion import make_pictures, random_noise, to_pixels
from model import UNet
from train import MODEL_FILE, best_device, grid


def generate(name, seed, count=8, frames=10):
    """Returns the finished pictures, and the first one at `frames` moments between noise and finished."""
    device = best_device()
    model = UNet().to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device)["calm"])
    noise = random_noise(count, seed).to(device)
    labels = torch.full((count,), CLASSES.index(name), device=device)
    story = [noise[:1]]
    done = make_pictures(model, labels, noise, watch=lambda x: story.append(x[:1]))
    chosen = [story[round(i * (len(story) - 1) / (frames - 1))] for i in range(frames)]
    return to_pixels(done), to_pixels(torch.cat(chosen))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CLASSES:
        sys.exit(f"Usage: python generate.py {' or '.join(CLASSES)} [seed]")
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else random.randrange(1_000_000)
    pictures, story = generate(sys.argv[1], seed)
    sheet = grid(pictures, 4)
    sheet.resize((sheet.width * 4, sheet.height * 4), 0).save(f"{sys.argv[1]}.png")
    print(f"Saved {sys.argv[1]}.png (seed {seed}: the same seed gives the same pictures)")
