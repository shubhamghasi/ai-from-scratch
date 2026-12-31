"""
A neural network built only from `Value` objects.

NEURON:  out = activation(w1*x1 + w2*x2 + ... + wn*xn + b)
         The weights w and the bias b are the parameters we learn.
LAYER:   several neurons that all read the same inputs.
MLP:     layers stacked so each layer's outputs are the next layer's inputs
         ("multi-layer perceptron").

The activation (tanh here) is what makes the network more than a straight
line. Without it, stacking layers would still only give you one linear
function, however many layers you add.
"""

import random

from engine import Value


class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        # Gradients accumulate with +=, so they must be reset before every
        # backward pass. Forgetting this is one of the most common bugs.
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    def __init__(self, n_inputs, activation=True):
        # Start weights random. If they were all equal, every neuron would
        # compute the same thing and get the same gradient forever.
        # Dividing by sqrt(n_inputs) keeps the weighted sum from growing as the
        # number of inputs grows. The factor 3 matters too: with weights much
        # smaller, tanh stays in its nearly straight middle part, the network
        # behaves like a straight line, and on the circle task it gets stuck
        # answering "outside" for every point. Try 1.0 and watch it happen.
        scale = 3.0 * n_inputs ** -0.5
        self.w = [Value(random.uniform(-1, 1) * scale) for _ in range(n_inputs)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        total = self.b
        for wi, xi in zip(self.w, x):
            total = total + wi * xi
        return total.tanh() if self.activation else total

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, n_inputs, n_outputs, activation=True):
        self.neurons = [Neuron(n_inputs, activation) for _ in range(n_outputs)]

    def __call__(self, x):
        return [neuron(x) for neuron in self.neurons]

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP(Module):
    def __init__(self, n_inputs, layer_sizes):
        sizes = [n_inputs] + layer_sizes
        self.layers = [
            # The last layer has no activation: it outputs a raw score (a
            # "logit") that the loss function turns into a probability.
            Layer(sizes[i], sizes[i + 1], activation=(i < len(layer_sizes) - 1))
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
