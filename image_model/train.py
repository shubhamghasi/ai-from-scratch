"""
Train one model on datasets/<name>/train and save its weights to models/<name>.pth.

    python train.py car_cat_dog
    python train.py apple_car_cat
    python train.py car_cat_dog_128
    python train.py animals_128
    python train.py animals_other_128

Or press Start in the web page (python app.py). Both use the same train() function.
The page passes in `report`, which is called with every new number so it can be drawn live.
"""

import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.transforms.functional import pil_to_tensor

from model import Model, shrink
from questions import ANSWERS, DATASETS, BREED, NAME, SIZES, TRAIN, UNSEEN, VOCAB, encode, thing

HERE = Path(__file__).parent
QUESTIONS_PER_IMAGE = 12   # the eye works once per picture, so extra questions are cheap
BATCH = 64
WHAT = [TRAIN[0]]          # "what is this"
WHICH_BREED = [("which breed is this", {c: b for c, b in BREED.items() if c.startswith("cat_")})]


def model_file(name):
    return HERE / "models" / f"{name}.pth"


def save_model(name, model):
    """Save the weights, and the word and answer lists they belong to."""
    temporary = model_file(name).with_suffix(".tmp")
    torch.save({"weights": model.state_dict(), "words": VOCAB, "answers": ANSWERS}, temporary)
    os.replace(temporary, model_file(name))   # swap in one go, so nobody reads a half-written file


def load_model(name):
    saved = torch.load(model_file(name), map_location="cpu")
    model = Model(SIZES[name], len(saved["words"]), len(saved["answers"]))
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, saved["words"], saved["answers"]


def load_pictures(folder, classes, size):
    """Read every picture once and keep it in memory, as whole numbers 0-255 to save space. The folder name is the label."""
    files = [(path, label) for label, c in enumerate(classes)
             for path in sorted((folder / c).glob("*")) if path.suffix.lower() in (".png", ".jpg", ".jpeg")]
    if not files:
        raise FileNotFoundError(folder)
    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(lambda f: pil_to_tensor(shrink(Image.open(f[0]).convert("RGB"), size)), files))
    return [path for path, _ in files], torch.stack(images), torch.tensor([label for _, label in files])


def split_train_val(paths):
    """
    80% to learn from, 20% ("validation") to check progress after every epoch.
    Two cut-outs of the same photo look alike, so they must land on the same side.
    Otherwise validation would be too easy and the score a lie.
    """
    photo_of = [path.stem.rsplit("_", 1)[0] for path in paths]
    photos = sorted(set(photo_of))
    random.shuffle(photos)
    val_photos = set(photos[:len(photos) // 5])
    train_part = [i for i, p in enumerate(photo_of) if p not in val_photos]
    val_part = [i for i, p in enumerate(photo_of) if p in val_photos]
    random.shuffle(val_part)
    return train_part, val_part


def to_input(images):
    return images.float() / 255   # 0-255 -> 0-1


def change_a_little(images):
    """Flip, tilt, zoom and shift every picture differently, so the model cannot just memorise them."""
    n = len(images)
    zoom = 0.75 + 0.25 * torch.rand(n)              # look at 75-100% of the picture
    angle = (torch.rand(n) * 20 - 10) * 3.14159 / 180
    flip = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    shift = (torch.rand(2, n) * 2 - 1) * (1 - zoom)
    # Each output pixel looks up its colour at a moved position in the original picture.
    move = torch.stack([
        torch.stack([flip * zoom * angle.cos(), -zoom * angle.sin(), shift[0]], 1),
        torch.stack([flip * zoom * angle.sin(), zoom * angle.cos(), shift[1]], 1)], 1).to(images.device)
    grid = nn.functional.affine_grid(move, list(images.shape), align_corners=False)
    return nn.functional.grid_sample(images, grid, align_corners=False)


def tables(questions, classes):
    """The questions as numbers, and right[q][c] = answer number for question q, class c (-1: never asked)."""
    ids = torch.tensor([encode(q) for q, _ in questions])
    right = torch.tensor([[ANSWERS.index(a[c]) if c in a else -1 for c in classes] for _, a in questions])
    return ids, right


def accuracy(model, images, labels, questions, classes):
    """Ask every question about every picture it fits. Returns the share answered correctly."""
    ids, right = [t.to(images.device) for t in tables(questions, classes)]
    model.eval()
    correct = asked = 0
    with torch.no_grad():
        pictures = torch.cat([model.eye(to_input(part)) for part in images.split(200)])
        for q in range(len(ids)):
            scores = model.answer(pictures, ids[q].expand(len(labels), -1))
            wanted = right[q][labels]
            correct = correct + (scores.argmax(1) == wanted).sum()
            asked = asked + (wanted >= 0).sum()
    return int(correct) / int(asked) if int(asked) else None


def question_groups(classes):
    """
    For each class, the groups of questions that fit it. Training first picks a group, then
    a question from it. Otherwise the many yes/no questions would drown out the others.
    """
    result = []
    for c in classes:
        fits = [(q, a) for q, (_, a) in enumerate(TRAIN) if c in a]
        yes_no = [q for q, a in fits if a[c] in ("yes", "no") and "cat" in a]
        about_breeds = [(q, a[c]) for q, a in fits if a[c] in ("yes", "no") and "cat" not in a]
        groups = [[q for q, a in fits if a is TRAIN[0][1]],            # name
                  [q for q, a in fits if a["dog"] == "animal"],        # kind
                  yes_no, yes_no,
                  [q for q, a in fits if a is BREED],                  # breed name
                  [q for q, a in about_breeds if a == "no"],           # "is this a persian": no
                  [q for q, a in about_breeds if a == "yes"]]          # "is this a persian": yes
        if c.startswith("cat_"):
            groups += [groups[4]] * 2                                  # the hardest question gets more turns
        result.append([g for g in groups if g])
    return result


def train(name, epochs=20, lr=1e-3, report=lambda event: None, should_stop=lambda: False):
    torch.manual_seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    classes, size = DATASETS[name], SIZES[name]
    model_file(name).parent.mkdir(exist_ok=True)

    paths, images, labels = load_pictures(HERE / "datasets" / name / "train", classes, size)
    train_part, val_part = split_train_val(paths)
    train_x, train_y = images[train_part].to(device), labels[train_part].to(device)
    val_x, val_y = images[val_part].to(device), labels[val_part].to(device)

    # Small classes are shown up to 3 times per epoch (changed a little each time), so they are not drowned out.
    counts = torch.bincount(train_y.cpu(), minlength=len(classes))
    times = (2500 / counts.clamp(min=1)).round().clamp(1, 3).long()
    lesson = torch.arange(len(train_y)).repeat_interleave(times[train_y.cpu()])

    # A few validation pictures to watch: the guess for each one is reported every epoch.
    per_class = 4 if len(classes) <= 4 else 2
    watched = [i for c in range(len(classes)) if not classes[c].startswith("cat_")
               for i in [i for i in val_part if labels[i] == c][:per_class]]
    breed_pictures = [i for c in range(len(classes)) if classes[c].startswith("cat_")
                      for i in [i for i in val_part if labels[i] == c][:1]]
    watched_questions = ["what is this"] * len(watched) + ["which breed is this"] * len(breed_pictures)
    watched_answers = [NAME[classes[labels[i]]] for i in watched] + [BREED[classes[labels[i]]] for i in breed_pictures]
    watched += breed_pictures
    watched_images = to_input(images[watched].to(device))
    watched_ids = torch.tensor([encode(q) for q in watched_questions]).to(device)

    model = Model(size, len(VOCAB), len(ANSWERS)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # Big steps at first, then smaller and smaller, so the model settles down at the end.
    slow_down = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    ids, right = [t.to(device) for t in tables(TRAIN, classes)]
    groups = question_groups(classes)

    def check(epoch):
        model.eval()
        with torch.no_grad():
            probs = model(watched_images, watched_ids).softmax(1).cpu()
        guesses = [{"guess": ANSWERS[int(p.argmax())], "sure": float(p.max())} for p in probs]
        acc = accuracy(model, val_x, val_y, WHAT, classes)
        all_questions = accuracy(model, val_x, val_y, TRAIN, classes)
        breeds = accuracy(model, val_x, val_y, WHICH_BREED, classes)
        report({"type": "epoch", "epoch": epoch, "accuracy": acc, "all_questions": all_questions,
                "breeds": breeds, "guesses": guesses})
        scores = [acc, all_questions] + ([breeds] if breeds is not None else [])
        return sum(scores) / len(scores)

    report({"type": "start", "epochs": epochs, "device": device, "steps_per_epoch": -(-len(lesson) // BATCH),
            "pictures": len(paths), "weights": sum(p.numel() for p in model.parameters()),
            "watched": [{"path": str(paths[i]), "label": a, "question": q}
                        for i, a, q in zip(watched, watched_answers, watched_questions)]})
    check(0)   # random weights: this is what "knows nothing" looks like

    best, best_epoch, step = -1, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for part in lesson[torch.randperm(len(lesson))].to(device).split(BATCH):
            if should_stop():
                break
            batch_y = train_y[part]
            batch_groups = [groups[label] for label in batch_y.tolist()]
            picture = model.eye(change_a_little(to_input(train_x[part])))
            loss = 0
            for _ in range(QUESTIONS_PER_IMAGE):
                q = torch.tensor([random.choice(random.choice(g)) for g in batch_groups]).to(device)
                scores = model.answer(picture, ids[q])                 # 1. guess
                loss = loss + loss_fn(scores, right[q, batch_y])       # 2. how wrong was it?
            loss = loss / QUESTIONS_PER_IMAGE
            optimizer.zero_grad()
            loss.backward()                                            # 3. each weight's share of the error
            optimizer.step()                                           # 4. nudge every weight
            step += 1
            report({"type": "step", "step": step, "loss": loss.item()})
        if should_stop():
            break

        slow_down.step()
        score = check(epoch)
        if score > best:   # keep the version that is best at both seeing and answering
            best, best_epoch = score, epoch
            save_model(name, model)

    if best < 0:
        report({"type": "done", "stopped": True})
        return
    # The final exam: pictures never used above, and also questions worded in new ways.
    model = load_model(name)[0].to(device)
    _, test_x, test_y = load_pictures(HERE / "datasets" / name / "test", classes, size)
    test_x, test_y = test_x.to(device), test_y.to(device)
    names = list(dict.fromkeys(thing(c) for c in classes))
    is_a = {t: torch.tensor([thing(classes[label]) == t for label in test_y.tolist()], device=device) for t in names}
    report({"type": "done", "stopped": should_stop(), "best_epoch": best_epoch, "test_pictures": len(test_x),
            "test_image": accuracy(model, test_x, test_y, WHAT, classes),
            "test_each": {t: accuracy(model, test_x[is_a[t]], test_y[is_a[t]], WHAT, classes) for t in names},
            "test_breeds": accuracy(model, test_x, test_y, WHICH_BREED, classes),
            "test_unseen": accuracy(model, test_x, test_y, UNSEEN, classes)})


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in DATASETS:
        sys.exit(f"Usage: python train.py {' or '.join(DATASETS)}")
    losses = []

    def show(event):
        if event["type"] == "start":
            print(f"{event['pictures']:,} pictures, {event['weights']:,} weights, device: {event['device']}")
        elif event["type"] == "step":
            losses.append(event["loss"])
        elif event["type"] == "epoch":
            average = f"{sum(losses) / len(losses):.3f}" if losses else "  -  "
            print(f"epoch {event['epoch']:2d}: loss {average}, validation: what is this {event['accuracy']:.1%}, "
                  f"all questions {event['all_questions']:.1%}"
                  + (f", breeds {event['breeds']:.1%}" if event["breeds"] is not None else ""), flush=True)
            losses.clear()
        elif "best_epoch" in event:
            print(f"\nSaved the version from epoch {event['best_epoch']}")
            print(f"Test pictures, 'what is this':         {event['test_image']:.1%}")
            print("  by class:", ", ".join(f"{c} {a:.1%}" for c, a in event["test_each"].items()))
            if event["test_breeds"] is not None:
                print(f"Test pictures, 'which breed':         {event['test_breeds']:.1%}")
            print(f"Test pictures, newly worded questions: {event['test_unseen']:.1%}")

    train(sys.argv[1], report=show)
