"""
PART B: the same next-token model, learned by a neural network instead of counting.

WHY BOTHER, IF COUNTING WORKS?
------------------------------
Counting only works while the table is small. With 1 character of context
the table has 28 x 28 rows-by-columns. With 10 characters of context it would
need 28^10 (about 300 trillion) rows, and almost every row would be empty.
A neural network does not store a row per context. It learns a function that
*computes* the probabilities, so it can handle long contexts and generalise
to ones it has never seen. Every modern language model works this way.

Here we start with the simplest such network so we can check it against
counting: it must end up with the same loss.

THE MODEL
---------
  W is a 28 x 28 grid of learnable numbers.
  For previous token a, the row W[a] gives 28 raw scores called "logits".
  softmax turns the logits into probabilities:
        p_i = exp(logit_i) / sum_j exp(logit_j)
  (exp makes every score positive; dividing by the sum makes them add to 1)
  loss = -log(p[actual next token])      <- same loss as part A

Training pushes the logit of the right next token up and the others down.
This uses the autograd engine you built in stage 1.
"""

import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "01_autograd"))
from engine import Value  # noqa: E402

from count_model import average_loss, count_bigrams, sample, show_predictions, to_probabilities  # noqa: E402
from text import VOCAB, encode, load_text, train_val_split  # noqa: E402

V = len(VOCAB)
random.seed(1337)


def softmax(logits):
    """Probabilities from raw scores, as plain floats (no gradients needed)."""
    m = max(logits)                      # subtract the max so exp() cannot overflow;
    exps = [math.exp(x - m) for x in logits]   # it does not change the result
    total = sum(exps)
    return [e / total for e in exps]


def loss_for_pair(W, a, b):
    """-log p(b | a), built from Values so we can backpropagate through it."""
    logits = W[a]
    m = max(l.data for l in logits)
    exps = [(l - m).exp() for l in logits]
    total = sum(exps)
    return -(exps[b] / total).log()


def current_probs(W):
    return [softmax([w.data for w in row]) for row in W]


if __name__ == "__main__":
    ids = encode(load_text())
    train_ids, val_ids = train_val_split(ids)
    pairs = list(zip(train_ids, train_ids[1:]))   # (previous token, next token)

    # All zeros means every logit is equal, so every next token gets 1/28:
    # the model starts out knowing nothing, with loss log(28) = 3.33.
    W = [[Value(0.0) for _ in range(V)] for _ in range(V)]
    params = [w for row in W for w in row]
    print(f"Model has {len(params)} parameters (a {V} x {V} grid)\n")

    # MINI-BATCHES: computing the loss over all ~150,000 pairs on every step
    # would be slow. Instead each step uses a random sample of 128 pairs. The
    # gradient is noisier but each step is about 1,000 times cheaper, which
    # is a very good trade. Every large model trains this way.
    BATCH, STEPS = 128, 600
    start = time.time()
    for step in range(STEPS):
        batch = random.sample(pairs, BATCH)
        loss = sum(loss_for_pair(W, a, b) for a, b in batch) / BATCH

        for p in params:
            p.grad = 0.0
        loss.backward()

        lr = 50.0 if step < STEPS * 0.7 else 10.0
        for p in params:
            p.data -= lr * p.grad

        if step % 50 == 0 or step == STEPS - 1:
            val = average_loss(current_probs(W), val_ids)
            print(f"step {step:3d}  batch loss {loss.data:.3f}  unseen-text loss {val:.3f}")

    print(f"\nTraining took {time.time() - start:.1f}s\n")

    neural = current_probs(W)
    counted = to_probabilities(count_bigrams(train_ids))
    print("Loss on unseen text:")
    print(f"  knows nothing:   {math.log(V):.3f}")
    print(f"  counting:        {average_loss(counted, val_ids):.3f}")
    print(f"  neural network:  {average_loss(neural, val_ids):.3f}   <- should be close to counting")

    print("\nThe network's predictions (compare with count_model.py):")
    for ch in ["q", "t", " "]:
        show_predictions(neural, ch)

    print("\nGenerated text:")
    print("  " + sample(neural, 300))
