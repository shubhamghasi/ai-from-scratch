"""
Train a neural network to tell whether a 2-D point is inside a circle.

A straight line cannot separate "inside" from "outside" a circle, so the
network has to learn a curved boundary. This is the smallest problem where
the hidden layers visibly earn their keep.

THE TRAINING LOOP (the same four steps in every model, up to GPT-scale)
-----------------------------------------------------------------------
  1. forward:   run the inputs through the model and get predictions
  2. loss:      one number saying how wrong the predictions are
  3. backward:  compute d(loss)/d(parameter) for every parameter
  4. update:    parameter -= learning_rate * gradient   ("gradient descent")
"""

import random
import time

from engine import Value
from nn import MLP

random.seed(42)

# ----------------------------------------------------------------------
# Data: random points in the square [-1, 1] x [-1, 1].
# Label +1 if the point is inside a circle of radius 0.6, otherwise -1.
# ----------------------------------------------------------------------
RADIUS = 0.6


def make_data(n):
    points, labels = [], []
    for _ in range(n):
        x, y = random.uniform(-1, 1), random.uniform(-1, 1)
        points.append([x, y])
        labels.append(1 if x * x + y * y < RADIUS ** 2 else -1)
    return points, labels


train_x, train_y = make_data(120)
test_x, test_y = make_data(200)   # points the model never trains on

# ----------------------------------------------------------------------
# Model: 2 inputs -> 8 hidden -> 8 hidden -> 1 output score.
# A positive score means "inside", a negative score means "outside".
# ----------------------------------------------------------------------
model = MLP(2, [8, 8, 1])
print(f"Model has {len(model.parameters())} parameters\n")


def loss_fn(score, label):
    """
    Logistic loss (binary cross-entropy):  log(1 + e^(-label * score))

    If the score has the right sign and is large, -label*score is very
    negative, e^(...) is near 0, and the loss is near 0. If the sign is wrong,
    the loss grows roughly linearly with how wrong it is. Turning a score into
    a probability and then taking -log(probability of the right answer) is the
    same loss a language model uses to predict the next word.
    """
    return (1 + (-label * score).exp()).log()


def accuracy(xs, ys):
    correct = sum((model(x).data > 0) == (y > 0) for x, y in zip(xs, ys))
    return correct / len(ys)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
STEPS = 100
start = time.time()

for step in range(STEPS):
    # 1. forward
    scores = [model(x) for x in train_x]

    # 2. loss: average over the training set, plus a small "weight decay"
    #    penalty that discourages huge weights (helps the model generalise).
    data_loss = sum(loss_fn(s, y) for s, y in zip(scores, train_y)) / len(train_y)
    reg_loss = 1e-4 * sum(p * p for p in model.parameters())
    loss = data_loss + reg_loss

    # 3. backward
    model.zero_grad()
    loss.backward()

    # 4. update. The learning rate starts large and shrinks: big steps
    #    early to make fast progress, small steps later to settle in.
    lr = 1.0 - 0.9 * step / STEPS
    for p in model.parameters():
        p.data -= lr * p.grad

    if step % 10 == 0 or step == STEPS - 1:
        train_acc = sum((s.data > 0) == (y > 0) for s, y in zip(scores, train_y)) / len(train_y)
        print(f"step {step:3d}  loss {loss.data:.4f}  train accuracy {train_acc:5.1%}  lr {lr:.2f}")

print(f"\nTraining took {time.time() - start:.1f}s")
print(f"Accuracy on {len(test_y)} unseen points: {accuracy(test_x, test_y):.1%}")

# ----------------------------------------------------------------------
# Picture of what the model learned. '#' = model says inside,
# '.' = model says outside. The true circle has radius 0.6.
# ----------------------------------------------------------------------
print("\nWhat the model learned ('#' = inside):")
for row in range(20, -21, -2):
    y = row / 20
    line = ""
    for col in range(-20, 21):
        x = col / 20
        line += "#" if model([x, y]).data > 0 else "."
    print("   " + line)
