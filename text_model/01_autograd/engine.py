"""
A tiny automatic-differentiation engine.

THE BIG IDEA
------------
Training a model means: compute a number called the "loss" (how wrong the
model is), then nudge every parameter in the direction that makes the loss
smaller. To know that direction we need the gradient: d(loss)/d(parameter)
for every parameter.

A model is just a long chain of simple operations (+, *, tanh, ...). Each
`Value` below remembers:
  - its number (`data`)
  - which Values it was computed from (`_prev`)
  - how to pass a gradient back to those inputs (`_backward`)

Calling `loss.backward()` walks that chain in reverse and applies the chain
rule at every step. That walk is "backpropagation". Every deep-learning
library (PyTorch, JAX, TensorFlow) does exactly this, only on whole arrays of
numbers at once instead of one number at a time.

THE CHAIN RULE IN ONE LINE
--------------------------
If out = f(x) and we already know d(loss)/d(out) (stored in out.grad), then
    d(loss)/d(x) = d(loss)/d(out) * d(out)/d(x)
                 = out.grad       * (local derivative of f)
We use `+=` because a Value can feed into several later operations, and its
gradient is the sum of the gradients coming back along every path.
"""

import math


class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0                 # d(loss)/d(self), filled in by backward()
        self._backward = lambda: None   # leaf values have nothing to pass back
        self._prev = _children
        self._op = _op                  # only for printing and debugging

    # ------------------------------------------------------------------
    # Basic operations. Each one computes the forward result and defines
    # how the gradient flows back to its inputs.
    # ------------------------------------------------------------------

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(a+b)/da = 1 and d(a+b)/db = 1: addition passes the gradient through unchanged.
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # d(a*b)/da = b and d(a*b)/db = a: each input gets the *other* input's value.
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant powers are supported"
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            # d(x^k)/dx = k * x^(k-1)
            self.grad += k * (self.data ** (k - 1)) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            # d(e^x)/dx = e^x, which is out.data
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            # d(ln x)/dx = 1/x
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            # d(tanh x)/dx = 1 - tanh(x)^2
            self.grad += (1 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "relu")

        def _backward():
            # slope is 1 where x > 0, and 0 elsewhere
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # Backpropagation
    # ------------------------------------------------------------------

    def backward(self):
        """Fill in .grad for every Value that this one depends on."""
        # 1. Order the graph so each node comes after everything it was built
        #    from (a "topological order"). Iterative, so deep graphs do not hit
        #    Python's recursion limit.
        order, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, children_done = stack.pop()
            if children_done:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for child in node._prev:
                if id(child) not in visited:
                    stack.append((child, False))

        # 2. d(loss)/d(loss) = 1. Then go from the output back to the inputs,
        #    letting each node hand its gradient to the nodes it came from.
        self.grad = 1.0
        for node in reversed(order):
            node._backward()

    # ------------------------------------------------------------------
    # Convenience operators, all built from the ones above, so they get
    # correct gradients for free.
    # ------------------------------------------------------------------

    def __neg__(self):          # -a
        return self * -1

    def __sub__(self, other):   # a - b
        return self + (-other)

    def __truediv__(self, other):  # a / b  ==  a * b^-1
        other = other if isinstance(other, Value) else Value(other)
        return self * other ** -1

    def __radd__(self, other):  # 2 + a
        return self + other

    def __rsub__(self, other):  # 2 - a
        return Value(other) - self

    def __rmul__(self, other):  # 2 * a
        return self * other

    def __rtruediv__(self, other):  # 2 / a
        return Value(other) / self

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
