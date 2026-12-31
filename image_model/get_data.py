"""
Create the picture folders for all five models:

    datasets/car_cat_dog/train/{car,cat,dog}      15,000 pictures, 5,000 per class
    datasets/apple_car_cat/train/{apple,car,cat}  10,000 pictures
    datasets/car_cat_dog_128/train/{car,cat,dog}  15,000 pictures, 5,000 per class, 128x128 pixels
    datasets/animals_128/train/...                car, cat, dog, lion, and 12 folders of cat breeds, 128x128
    datasets/animals_other_128/train/...          the same, plus 'other': things, animals, vehicles and food
    and a test/ folder beside each train/, with pictures the model never learns from.

car_cat_dog comes only from CIFAR-10: real photos, 32x32 pixels.

apple_car_cat needs more apples than CIFAR has (600), so it also uses Open Images,
where people drew a box around every object. We cut out the box and shrink it to 32x32.
All three classes mix the two sources in the SAME proportion. If only the apples came
from Open Images, the model could learn "sharp picture = apple" and never look at the fruit.

car_cat_dog_128 uses only Open Images, and only objects that are big in the photo, so they stay sharp.
animals_128 adds lions from Open Images, and cat breeds from the Oxford-IIIT Pet dataset. That one also
gives dogs, so that both cats and dogs come from both places.

    python get_data.py                 all five
    python get_data.py car_cat_dog     only this one (much faster)
"""

import csv
import io
import json
import random
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from model import shrink
from questions import BREEDS

HERE = Path(__file__).parent
DOWNLOADS = HERE / "downloads"
DATASETS = HERE / "datasets"

CIFAR_URL = "https://huggingface.co/datasets/uoft-cs/{}/resolve/main/{}/{}-00000-of-00001.parquet"
# our name -> (dataset, folder on the server, label column, label number in that dataset)
CIFAR = {
    "apple": ("cifar100", "cifar100", "fine_label", 0),
    "car": ("cifar10", "plain_text", "label", 1),
    "cat": ("cifar10", "plain_text", "label", 3),
    "dog": ("cifar10", "plain_text", "label", 5),
}

BOXES_URL = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
HIERARCHY_URL = "https://storage.googleapis.com/openimages/2018_04/bbox_labels_600_hierarchy.json"
NAMES_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
PETS_URL = "https://huggingface.co/api/datasets/timm/oxford-iiit-pet/parquet/default/{}/0.parquet"
PHOTO_URL = "https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg"
OPEN_IMAGES = {"/m/014j1m": "apple", "/m/0k4j": "car", "/m/01yrx": "cat", "/m/0bt9lr": "dog", "/m/096mb": "lion"}


def fetch(url, tries=4, **headers):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise


def cifar(name, split):
    """All pictures of one class, as PNG bytes."""
    dataset, server_folder, column, number = CIFAR[name]
    path = DOWNLOADS / f"{dataset}-{split}.parquet"
    if not path.exists():
        print("downloading", path.name, flush=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(CIFAR_URL.format(dataset, server_folder, split), timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        part.rename(path)
    return [image["bytes"] for image in pq.read_table(path, filters=[(column, "=", number)])["img"].to_pylist()]


def boxes_file(split):
    return DOWNLOADS / f"boxes-{split}.csv"


def read_box_list(split, labels, pieces=None):
    """The lines of one box list that are about `labels`. `pieces` = read only that many parts of the file."""
    url = BOXES_URL[split]
    size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])
    piece = 48_000_000
    starts = list(range(0, size, piece))
    if pieces and pieces < len(starts):
        starts = [0] + sorted(random.Random(42).sample(starts[1:], pieces - 1))   # the first one has the column names
    print(f"reading the {split} box list ({min(size, len(starts) * piece) / 1e9:.1f} GB)", flush=True)

    def read(start):
        end = min(size, start + piece)
        data = fetch(url, Range=f"bytes={start}-{min(size, end + 500) - 1}")
        first = 0 if start == 0 else data.index(b"\n") + 1      # a cut line belongs to the piece before
        last = data.find(b"\n", end - start) if end < size else len(data)
        return [l for l in data[first:last].decode().split("\n")
                if l.startswith("ImageID") or (l.count(",") > 3 and l.split(",", 3)[2] in labels)]

    with ThreadPoolExecutor(8) as pool:
        return [l for found in pool.map(read, starts) for l in found]


def other_labels():
    """Every Open Images class that is not one of ours, as {label: "other_animal"/"other_vehicle"/"other_food"/"other_thing"}."""
    names = dict(line.rstrip("\r").split(",", 1) for line in fetch(NAMES_URL).decode().split("\n") if "," in line)
    group, parents = {}, set()

    def walk(node, kind):
        label = node["LabelName"]
        kind = {"Animal": "other_animal", "Vehicle": "other_vehicle", "Food": "other_food", "Drink": "other_food",
                "Fruit": "other_food", "Vegetable": "other_food"}.get(names.get(label), kind)
        if node.get("Subcategory"):
            parents.add(label)
        if group.get(label, "other_thing") == "other_thing":
            group[label] = kind
        for child in node.get("Subcategory", []) + node.get("Part", []):
            walk(child, kind)

    walk(json.loads(fetch(HIERARCHY_URL)), "other_thing")
    # Leave out our own classes, near copies of them, parts of them, and vague groups such as "Animal".
    leave_out = {"Apple", "Car", "Cat", "Dog", "Lion", "Taxi", "Limousine", "Van", "Ambulance", "Wheel", "Tire",
                 "Vehicle registration plate", "Cat furniture", "Dog bed", "Toy", "Sculpture", "Bronze sculpture",
                 "Human hair", "Human beard", "Auto part", "Seat belt", "Animal", "Vehicle", "Food"}
    return {label: (kind, names[label]) for label, kind in group.items()
            if label in names and label not in parents and names[label] not in leave_out}


def boxes(split):
    """Every clear, single object of our classes in one part of Open Images, as {name: [row, ...]}."""
    path = boxes_file(split)
    if not path.exists():
        # The train list is 2.2 GB. Fetch it in pieces and keep only our classes.
        path.write_text("\n".join(read_box_list(split, OPEN_IMAGES)) + "\n")

    good = {name: [] for name in OPEN_IMAGES.values()}
    for row in csv.DictReader(open(path)):
        wide = float(row["XMax"]) - float(row["XMin"])
        high = float(row["YMax"]) - float(row["YMin"])
        # Skip groups, drawings, views from inside, and tiny objects.
        if row["IsGroupOf"] == row["IsDepiction"] == row["IsInside"] == "0" and min(wide, high) >= 0.04:
            good[OPEN_IMAGES[row["LabelName"]]].append({**row, "split": split, "small_side": min(wide, high)})
    return good


def cut_out(photo, row, size, margin):
    """A square around the box, shrunk to size x size. margin 1.2 = 20% bigger than the box."""
    w, h = photo.size
    left, right = float(row["XMin"]) * w, float(row["XMax"]) * w
    top, bottom = float(row["YMin"]) * h, float(row["YMax"]) * h
    side = min(max(right - left, bottom - top) * margin, w, h)
    x = min(max((left + right - side) / 2, 0), w - side)
    y = min(max((top + bottom - side) / 2, 0), h - side)
    return photo.crop((round(x), round(y), round(x + side), round(y + side))).resize((size, size), Image.BILINEAR, reducing_gap=3)


def save_open_images(wanted, size=32):
    """wanted = [(row, folder), ...]. Each photo is downloaded once, cut, and not kept."""
    by_photo = {}
    for row, folder in wanted:
        by_photo.setdefault((row["split"], row["ImageID"]), []).append((row, folder))

    def one(item):
        (split, photo_id), jobs = item
        try:
            photo = Image.open(io.BytesIO(fetch(PHOTO_URL.format(split, photo_id)))).convert("RGB")
        except OSError as error:
            print("skipped", photo_id, error)
            return
        for n, (row, folder) in enumerate(jobs):
            # The name starts with the photo id: train.py keeps cut-outs of one photo together.
            if size == 32:
                cut_out(photo, row, size, 1).save(folder / f"{photo_id}_{n}.png")
            else:
                # Leave some background around the object, like in a normal photo.
                margin = random.Random(photo_id).uniform(1, 1.4)
                cut_out(photo, row, size, margin).save(folder / f"{photo_id}_{n}.jpg", quality=92)

    with ThreadPoolExecutor(64) as pool:
        for done, _ in enumerate(pool.map(one, by_photo.items()), 1):
            if done % 500 == 0 or done == len(by_photo):
                print(f"  Open Images: {done}/{len(by_photo)} photos", flush=True)


def new_folder(*parts):
    folder = DATASETS.joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_cifar(images, folder):
    for n, png in enumerate(images):
        (folder / f"cifar{n:04d}.png").write_bytes(png)


def make_car_cat_dog():
    for name in ("car", "cat", "dog"):
        save_cifar(cifar(name, "train"), new_folder("car_cat_dog", "train", name))   # 5,000
        save_cifar(cifar(name, "test"), new_folder("car_cat_dog", "test", name))     # 1,000


def make_apple_car_cat(total=10_000):
    rng = random.Random(42)
    train_boxes, extra, test_boxes = boxes("train"), boxes("validation"), boxes("test")
    apples = train_boxes["apple"] + extra["apple"]   # every apple there is
    cifar_apples = cifar("apple", "train")
    apple_total = len(apples) + len(cifar_apples)
    share = len(cifar_apples) / apple_total          # how much of each class comes from CIFAR
    each = (total - apple_total) // 2

    wanted = []
    for name in ("apple", "car", "cat"):
        train_folder = new_folder("apple_car_cat", "train", name)
        test_folder = new_folder("apple_car_cat", "test", name)
        if name == "apple":
            small, rows = cifar_apples, apples
        else:
            small = cifar(name, "train")[:round(each * share)]
            rows = rng.sample(train_boxes[name], each - len(small))
        save_cifar(small, train_folder)
        wanted += [(row, train_folder) for row in rows]
        # Test: 100 from CIFAR, up to 200 from the separate test part of Open Images.
        save_cifar(cifar(name, "test")[:100], test_folder)
        wanted += [(row, test_folder) for row in rng.sample(test_boxes[name], min(200, len(test_boxes[name])))]
    save_open_images(wanted)


def make_car_cat_dog_128(each=5000, each_test=500):
    rng = random.Random(42)
    wanted = []
    for part, split, count in [("train", "train", each), ("test", "test", each_test)]:
        found = boxes(split)
        for name in ("car", "cat", "dog"):
            big = [row for row in found[name] if row["small_side"] >= 0.2]
            folder = new_folder("car_cat_dog_128", part, name)
            chosen = rng.sample(big, min(count, len(big)))
            # A photo labelled both cat and dog is confusing, and sometimes the label itself is wrong.
            other = {"cat": "dog", "dog": "cat"}.get(name)
            both = {row["ImageID"] for row in found[other]} if other else set()
            wanted += [(row, folder) for row in chosen if row["ImageID"] not in both]
    save_open_images(wanted, size=128)


def pets():
    """The Oxford-IIIT Pet pictures, as {breed: [(number, PNG or JPG bytes), ...]} for cats and for dogs."""
    cats, dogs = {}, {}
    for split in ("train", "test"):
        path = DOWNLOADS / f"pets-{split}.parquet"
        if not path.exists():
            print("downloading", path.name, flush=True)
            path.write_bytes(fetch(PETS_URL.format(split)))
        for row in pq.read_table(path, columns=["image", "image_id", "label_cat_dog"]).to_pylist():
            breed, number = row["image_id"].rsplit("_", 1)   # "Maine_Coon_12"
            group = cats if row["label_cat_dog"] == 0 else dogs
            group.setdefault(breed.lower(), []).append((int(number), row["image"]["bytes"]))
    return cats, dogs


def save_pets(breed, pictures, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for number, data in pictures:
        small = shrink(Image.open(io.BytesIO(data)).convert("RGB"), 128)
        small.save(folder / f"{breed}-{number}_0.jpg", quality=92)


def make_animals_128():
    base = DATASETS / "car_cat_dog_128"
    if not base.exists():
        make_car_cat_dog_128()
    for part in ("train", "test"):
        shutil.copytree(base / part, DATASETS / "animals_128" / part, dirs_exist_ok=True)

    rng = random.Random(42)
    wanted = []
    for part, splits, limit in [("train", ["train", "validation"], 5000), ("test", ["test"], 500)]:
        lions = [row for split in splits for row in boxes(split)["lion"] if row["small_side"] >= 0.12]
        folder = new_folder("animals_128", part, "lion")
        wanted += [(row, folder) for row in rng.sample(lions, min(limit, len(lions)))]
    save_open_images(wanted, size=128)

    # The photos of one breed are numbered, and neighbours often show the same animal.
    # So the test pictures are the last numbers, not a random pick.
    cats, dogs = pets()
    for breed in BREEDS:
        pictures = sorted(cats[breed], key=lambda p: p[0])
        save_pets(breed, pictures[:-30], new_folder("animals_128", "train", "cat_" + breed))
        save_pets(breed, pictures[-30:], new_folder("animals_128", "test", "cat_" + breed))
    for breed, pictures in sorted(dogs.items()):   # 25 breeds of dogs, all just "dog"
        pictures = sorted(pictures, key=lambda p: p[0])
        save_pets(breed, pictures[:80], new_folder("animals_128", "train", "dog"))
        save_pets(breed, pictures[-12:], new_folder("animals_128", "test", "dog"))


def make_animals_other_128():
    base = DATASETS / "animals_128"
    if not base.exists():
        make_animals_128()
    for part in ("train", "test"):
        shutil.copytree(base / part, DATASETS / "animals_other_128" / part, dirs_exist_ok=True)

    rng = random.Random(42)
    labels = other_labels()
    # A strict test: some kinds of things are kept only for the test. The model has to say
    # "something else" about things it was never shown, which is what happens in real use.
    test_only = set(rng.sample(sorted(labels), len(labels) // 6))
    wanted = []
    for part, split, counts in [
        ("train", "train", {"other_thing": 3500, "other_animal": 1500, "other_vehicle": 800, "other_food": 700}),
        ("test", "test", {"other_thing": 350, "other_animal": 150, "other_vehicle": 50, "other_food": 50}),
    ]:
        ours = {row["ImageID"] for row in csv.DictReader(open(boxes_file(split)))}   # photos with a car, cat, dog...
        by_label = {}
        for row in csv.DictReader(read_box_list(split, labels, pieces=8)):
            big = min(float(row["XMax"]) - float(row["XMin"]), float(row["YMax"]) - float(row["YMin"])) >= 0.2
            clear = row["IsGroupOf"] == row["IsDepiction"] == row["IsInside"] == "0"
            if big and clear and row["ImageID"] not in ours and (row["LabelName"] in test_only) == (part == "test"):
                by_label.setdefault(row["LabelName"], []).append({**row, "split": split})
        for kind, count in counts.items():
            # Take one of each label in turn, so 5 common things do not fill the whole folder.
            piles = [rng.sample(rows, len(rows)) for label, rows in sorted(by_label.items()) if labels[label][0] == kind]
            chosen = [pile[turn] for turn in range(max(map(len, piles), default=0)) for pile in piles if turn < len(pile)]
            folder = new_folder("animals_other_128", part, kind)
            wanted += [(row, folder) for row in chosen[:count]]
            print(f"{part} {kind}: {min(count, len(chosen))} pictures of {len(piles)} kinds", flush=True)
    print("only in the test:", ", ".join(sorted(labels[l][1] for l in test_only)))
    save_open_images(wanted, size=128)


MAKERS = {"car_cat_dog": make_car_cat_dog, "apple_car_cat": make_apple_car_cat,
          "car_cat_dog_128": make_car_cat_dog_128, "animals_128": make_animals_128,
          "animals_other_128": make_animals_other_128}

if __name__ == "__main__":
    names = sys.argv[1:] or list(MAKERS)
    if set(names) - set(MAKERS):
        sys.exit(f"Choose from: {', '.join(MAKERS)}")
    DOWNLOADS.mkdir(exist_ok=True)
    for name in names:
        MAKERS[name]()
        for folder in sorted((DATASETS / name).glob("*/*")):
            if folder.is_dir():
                print(f"{folder.relative_to(HERE)}: {len(list(folder.glob('*.*g'))):,} pictures")
