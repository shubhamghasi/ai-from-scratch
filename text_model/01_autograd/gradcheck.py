"""
Prove the engine is correct by comparing its gradients with a brute-force estimate.

NUMERICAL GRADIENT
------------------
The derivative is "how much does the output change if I wiggle the input a
tiny bit?". We can measure that directly:
    df/dx  ~=  (f(x + h) - f(x - h)) / (2h)     for a small h
This is far too slow for training (one extra pass per parameter), but it is a
perfect test: if backprop and the brute-force estimate agree, backprop works.
"""

import random

from engine import Value
from nn import MLP


def check(name, analytic, numeric, tol=1e-5):
    error = abs(analytic - numeric) / max(1e-8, abs(analytic) + abs(numeric))
    status = "OK  " if error < tol else "FAIL"
    print(f"  {status} {name:<12} backprop={analytic:+.6f}  numerical={numeric:+.6f}  rel.error={error:.1e}")
    return error < tol


def test_expression():
    print("1) A hand-written expression using every operation")

    def f(a, b, c):
        d = a * b + c ** 2
        e = (d.tanh() + (a / c).exp()).log()
        return e * (b - a).relu() + 3 - d / 2

    inputs = {"a": 0.7, "b": 1.9, "c": -0.4}

    vals = {k: Value(v) for k, v in inputs.items()}
    f(**vals).backward()

    ok, h = True, 1e-6
    for k in inputs:
        plus = dict(inputs, **{k: inputs[k] + h})
        minus = dict(inputs, **{k: inputs[k] - h})
        fp = f(**{n: Value(v) for n, v in plus.items()}).data
        fm = f(**{n: Value(v) for n, v in minus.items()}).data
        ok &= check(k, vals[k].grad, (fp - fm) / (2 * h))
    return ok


def test_mlp():
    print("2) A small neural network's loss, for 8 random weights")
    random.seed(0)
    model = MLP(3, [4, 4, 1])
    x = [0.5, -1.2, 2.0]

    def loss_value():
        return (model(x) - 1.0) ** 2   # squared error against a target of 1.0

    model.zero_grad()
    loss_value().backward()

    ok, h = True, 1e-6
    params = model.parameters()
    for i in random.sample(range(len(params)), 8):
        p = params[i]
        original = p.data
        p.data = original + h
        fp = loss_value().data
        p.data = original - h
        fm = loss_value().data
        p.data = original
        ok &= check(f"param[{i}]", p.grad, (fp - fm) / (2 * h))
    return ok


if __name__ == "__main__":
    passed = test_expression()
    print()
    passed &= test_mlp()
    print()
    print("All gradients match." if passed else "Some gradients do NOT match.")
