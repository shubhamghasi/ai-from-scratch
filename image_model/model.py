"""
The model: a picture and a question go in, one score per possible answer comes out.

    picture  -> eye   -> 128 numbers  \
                                        join -> brain -> one score per answer (car, cat, ..., yes, no)
    question -> words ->  32 numbers  /

Every weight starts random. Nothing here is pretrained.
"""

import torch
from torch import nn
from torchvision import transforms

# How many filters each block has. Every block halves the picture, and both end at 4x4.
# A bigger picture needs more blocks, otherwise the last one would see only a small part of it.
BLOCKS = {
    32: [32, 64, 128],               # 32 -> 16 -> 8 -> 4
    128: [32, 64, 128, 128, 128],    # 128 -> 64 -> 32 -> 16 -> 8 -> 4
}


def shrink(image, size):
    """The middle square of any picture, size x size pixels."""
    return transforms.functional.center_crop(transforms.functional.resize(image, size), size)


def prepare(image, size):
    """Any picture -> 3 x size x size numbers between 0 and 1."""
    return transforms.functional.to_tensor(shrink(image, size))


def block(inp, out):
    # Conv2d slides small filters over the picture. MaxPool halves width and height.
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2))


class Model(nn.Module):
    def __init__(self, size, words, answers):   # how many words and answers it knows
        super().__init__()
        self.eye = nn.Sequential(
            *[block(inp, out) for inp, out in zip([3] + BLOCKS[size], BLOCKS[size])],
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
        )
        self.word_vectors = nn.Embedding(words + 1, 32)   # 32 learnable numbers per word
        self.brain = nn.Sequential(nn.Linear(128 + 32, 128), nn.ReLU(), nn.Linear(128, answers))

    def read(self, question_ids):
        # Average the vectors of the words, skipping empty places (id 0).
        # Word order is lost: that is the simplest version. Attention fixes it.
        real = (question_ids != 0).unsqueeze(-1).float()
        return (self.word_vectors(question_ids) * real).sum(1) / real.sum(1).clamp(min=1)

    def forward(self, images, question_ids):
        return self.answer(self.eye(images), question_ids)

    def answer(self, picture, question_ids):
        return self.brain(torch.cat([picture, self.read(question_ids)], dim=1))
