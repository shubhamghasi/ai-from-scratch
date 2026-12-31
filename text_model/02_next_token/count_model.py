"""
PART A: next-token prediction by counting.

THE TASK
--------
Given the text so far, give a probability for every possible next token.
That is the whole job of a language model, including the very large ones.
Generating text is then just: pick a next token from those probabilities,
append it, repeat.

THE SIMPLEST MODEL: A BIGRAM
----------------------------
Look only at the single previous character. Count, across the whole book,
how often each character follows each other character. Turn each row of
counts into probabilities. After 'q' you will find 'u' almost every time;
after 't' you will often find 'h'.

HOW WE SCORE IT: AVERAGE NEGATIVE LOG-LIKELIHOOD (the "loss")
--------------------------------------------------------------
For every position in some text, look up the probability the model gave to
the character that actually came next, and take -log of it.
  - model gave the right character probability 1.0  ->  -log(1.0) = 0
  - model gave it 0.01                              ->  -log(0.01) = 4.6
Averaged over the text, lower is better. This is "cross-entropy loss", and
it is exactly the number GPT-style models are trained to make smaller.

A model that knows nothing gives all 28 characters probability 1/28, a loss
of log(28) = 3.33. Anything below that means the model has learned something.
"""

import math
import random

from text import VOCAB, decode, encode, load_text, train_val_split

V = len(VOCAB)


def count_bigrams(ids, smoothing=1):
    """
    counts[a][b] = how many times token b came right after token a.

    `smoothing` adds a small fake count to every pair. Without it, a pair that
    never appeared in training has probability 0, and if it ever appears in new
    text the loss is -log(0) = infinity. Real models avoid this naturally,
    because a softmax never outputs exactly 0.
    """
    counts = [[smoothing] * V for _ in range(V)]
    for a, b in zip(ids, ids[1:]):
        counts[a][b] += 1
    return counts


def to_probabilities(counts):
    return [[c / sum(row) for c in row] for row in counts]


def average_loss(probs, ids):
    total = sum(-math.log(probs[a][b]) for a, b in zip(ids, ids[1:]))
    return total / (len(ids) - 1)


def sample(probs, length, start=" ", seed=0):
    rng = random.Random(seed)
    out = [encode(start)[0]]
    for _ in range(length):
        # Pick the next token at random, weighted by the model's probabilities.
        # Always taking the most likely one instead gives "the the the ...".
        out.append(rng.choices(range(V), weights=probs[out[-1]])[0])
    return decode(out)


def show_predictions(probs, ch, top=5):
    row = probs[encode(ch)[0]]
    best = sorted(range(V), key=lambda i: -row[i])[:top]
    shown = "  ".join(f"{VOCAB[i]!r} {row[i]:5.1%}" for i in best)
    print(f"  after {ch!r}:  {shown}")


if __name__ == "__main__":
    ids = encode(load_text())
    train_ids, val_ids = train_val_split(ids)
    print(f"Training on {len(train_ids):,} characters, validating on {len(val_ids):,}\n")

    probs = to_probabilities(count_bigrams(train_ids))

    print("What the model predicts next:")
    for ch in ["q", "t", "h", " ", "."]:
        show_predictions(probs, ch)

    print("\nLoss (lower is better):")
    print(f"  knows nothing (uniform):  {math.log(V):.3f}")
    print(f"  bigram on training text:  {average_loss(probs, train_ids):.3f}")
    print(f"  bigram on unseen text:    {average_loss(probs, val_ids):.3f}")

    # exp(loss) is the "perplexity": roughly, how many characters the model
    # is still choosing between at each step.
    print(f"  perplexity on unseen text: {math.exp(average_loss(probs, val_ids)):.1f}"
          f"  (vs {V} for knowing nothing)")

    print("\nGenerated text, one character at a time:")
    print("  " + sample(probs, 300))
