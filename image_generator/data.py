"""The pictures to learn from: the ones already downloaded for ../image_model, at 32x32 pixels."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

DATASETS = Path(__file__).parent.parent / "image_model" / "datasets"
CLASSES = ["car", "cat", "dog", "lion"]
SIZE = 32


def load_pictures():
    """All pictures as numbers 0-255, and their class numbers."""
    files = []
    for name in ("car_cat_dog", "animals_128"):
        for folder in sorted((DATASETS / name / "train").glob("*")):
            thing = folder.name.split("_")[0]   # cat_persian -> cat
            if thing in CLASSES:
                files += [(p, CLASSES.index(thing)) for p in sorted(folder.glob("*")) if p.suffix in (".png", ".jpg")]
    if not files:
        raise FileNotFoundError("No pictures. Run get_data.py in ../image_model first.")

    def read(file):
        return pil_to_tensor(Image.open(file[0]).convert("RGB").resize((SIZE, SIZE), Image.BOX))

    with ThreadPoolExecutor(8) as pool:
        images = torch.stack(list(pool.map(read, files)))
    return images, torch.tensor([label for _, label in files])
