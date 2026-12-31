"""
Mixing noise into a picture (for training), and walking back from noise to a picture (for making one).

noise_amount goes from 0 (clean picture) to 1 (pure noise). In between, the two are simply mixed:

    mixed = (1 - noise_amount) * picture + noise_amount * noise

The model learns the DIRECTION from the picture to the noise:  noise - picture.
To make a new picture, start at pure noise and walk the opposite way in small steps.

Why not ask only "which noise is in it"? The first version did. When almost everything is noise, that
question is too easy: "nearly all of it" is a good answer, and the model never learns to imagine the
picture. But that is exactly where it is decided whether we get a car or a cat. The result was
colourful blobs. The direction contains the picture too, so the model cannot skip it.
This method is called flow matching.
"""

import torch

from data import SIZE
from model import NO_CLASS


def mix(picture, noise, noise_amount):
    a = noise_amount[:, None, None, None]
    return (1 - a) * picture + a * noise


@torch.no_grad()
def make_pictures(model, labels, noise, steps=50, strength=2.5, watch=None):
    """
    Start from pure noise and walk towards a picture in `steps` small steps.

    strength: the model guesses twice, once knowing the class and once not. The difference
    between the two is "what makes it a cat", and we push further in that direction.
    `watch` is called with the picture after every step.
    """
    model.eval()
    x = noise
    nothing = torch.full_like(labels, NO_CLASS)
    for i in range(steps):
        now = torch.full((len(x) * 2,), 1 - i / steps, device=x.device)
        with_class, without = model(torch.cat([x, x]), now, torch.cat([labels, nothing])).chunk(2)
        direction = without + strength * (with_class - without)
        x = x - direction / steps
        if watch:
            watch(x)
    return x


def random_noise(count, seed):
    return torch.randn(count, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(seed))


def to_pixels(x):
    """Numbers from -1..1 back to 0..255."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
