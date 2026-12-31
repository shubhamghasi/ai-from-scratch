"""
Teach the model to turn noise into pictures:   python train.py [epochs]

Run it again to continue where it stopped. The page (python app.py) uses the same train() function.
"""

import json
import os
import sys
import threading
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from data import CLASSES, load_pictures
from diffusion import make_pictures, mix, random_noise, to_pixels
from model import NO_CLASS, UNet

HERE = Path(__file__).parent
MODEL_FILE = HERE / "model.pth"
HISTORY_FILE = HERE / "history.json"
SAMPLES = HERE / "samples"
BATCH = 128
PER_CLASS = 6   # pictures of each class drawn after every epoch


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def grid(pictures, columns):
    """Many small pictures side by side in one image, with a 2 pixel gap."""
    n, _, h, w = pictures.shape
    rows = -(-n // columns)
    sheet = torch.zeros(3, rows * (h + 2) - 2, columns * (w + 2) - 2, dtype=torch.uint8)
    for i, p in enumerate(pictures):
        y, x = i // columns * (h + 2), i % columns * (w + 2)
        sheet[:, y:y + h, x:x + w] = p
    return Image.fromarray(sheet.permute(1, 2, 0).numpy())


def load_history():
    return json.loads(HISTORY_FILE.read_text()) if HISTORY_FILE.exists() else {"loss": [], "epochs": 0, "steps_per_epoch": 0}


def train(epochs, report=lambda event: None, should_stop=lambda: False, gpu=threading.Lock(), fresh=False):
    """`gpu` is held during each training step, so the page can draw a picture in between."""
    device = best_device()
    images, labels = load_pictures()
    images, labels = images.to(device), labels.to(device)

    model = UNet().to(device)
    # A second copy that follows the first one slowly. It is calmer, and draws better pictures.
    calm = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    history = {"loss": [], "epochs": 0, "steps_per_epoch": 0}
    if MODEL_FILE.exists() and not fresh:
        saved = torch.load(MODEL_FILE, map_location=device)
        model.load_state_dict(saved["model"])
        calm.load_state_dict(saved["calm"])
        optimizer.load_state_dict(saved["optimizer"])
        history = load_history()
    else:
        calm.load_state_dict(model.state_dict())
        SAMPLES.mkdir(exist_ok=True)
        for old in SAMPLES.glob("epoch_*.png"):
            old.unlink()

    # Lions are few, so they are picked more often: the pick chance falls with the square root of the count.
    counts = torch.bincount(labels.cpu())
    weight = (1 / counts.float().sqrt())[labels.cpu()]
    steps_per_epoch = len(images) // BATCH
    history["steps_per_epoch"] = steps_per_epoch
    # The same noise after every epoch, so you can see the same pictures getting better.
    noise = random_noise(len(CLASSES) * PER_CLASS, seed=7).to(device)
    wanted = torch.arange(len(CLASSES), device=device).repeat_interleave(PER_CLASS)

    def draw(epoch):
        with gpu:
            pictures = to_pixels(make_pictures(calm, wanted, noise))
        grid(pictures, PER_CLASS).save(SAMPLES / f"epoch_{epoch:04d}.png")
        report({"type": "epoch", "epoch": epoch})

    first = history["epochs"]
    report({"type": "start", "history": history, "goal": first + epochs, "pictures": len(images), "device": device,
            "counts": dict(zip(CLASSES, counts.tolist())), "weights": sum(p.numel() for p in model.parameters())})
    if first == 0:
        draw(0)

    step = first * steps_per_epoch
    for epoch in range(first + 1, first + epochs + 1):
        order = torch.multinomial(weight, steps_per_epoch * BATCH, replacement=True).to(device)
        losses = []
        for n, part in enumerate(order.split(BATCH), 1):
            if should_stop():
                return   # everything up to the last full epoch is already saved
            with gpu:
                model.train()
                clean = images[part].float() / 127.5 - 1
                flip = torch.rand(len(part), device=device) < 0.5
                clean = torch.where(flip[:, None, None, None], clean.flip(3), clean)
                # Sometimes hide the class, so the model also learns to draw without being told.
                label = torch.where(torch.rand(len(part), device=device) < 0.1, NO_CLASS, labels[part])

                noise_now = torch.randn_like(clean)
                noise_amount = torch.rand(len(part), device=device)
                guess = model(mix(clean, noise_now, noise_amount), noise_amount, label)   # 1. which way is the noise?
                loss = nn.functional.mse_loss(guess, noise_now - clean)                   # 2. how wrong was it?
                optimizer.zero_grad()
                loss.backward()                                          # 3. each weight's share of the error
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()                                         # 4. nudge every weight

                step += 1
                follow = min(0.999, (step + 1) / (step + 10))
                with torch.no_grad():
                    torch._foreach_lerp_(list(calm.parameters()), list(model.parameters()), 1 - follow)
                losses.append(loss.detach())
                if n % 20 == 0 or n == steps_per_epoch:
                    value = round(torch.stack(losses).mean().item(), 4)
                    losses = []
                    history["loss"].append([step, value])
                    report({"type": "loss", "step": step, "loss": value})

        history["epochs"] = epoch
        with gpu:
            temporary = MODEL_FILE.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "calm": calm.state_dict(), "optimizer": optimizer.state_dict()}, temporary)
        os.replace(temporary, MODEL_FILE)
        HISTORY_FILE.write_text(json.dumps(history))
        draw(epoch)


if __name__ == "__main__":
    def show(event):
        if event["type"] == "start":
            print(f"{event['pictures']:,} pictures {event['counts']}, {event['weights']:,} weights, {event['device']}")
        elif event["type"] == "loss":
            print(f"  step {event['step']}: loss {event['loss']}", flush=True)
        else:
            print(f"epoch {event['epoch']}: see samples/epoch_{event['epoch']:04d}.png", flush=True)

    train(int(sys.argv[1]) if len(sys.argv) > 1 else 20, show)
