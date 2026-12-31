# Text model from scratch

A learning path that starts from nothing and ends with a small GPT-style language model.
Each stage adds one idea, and every stage runs on its own. Stages 1 and 2 are built; 3 to 6 are planned.

| Stage | Folder | What you build | Key idea |
|---|---|---|---|
| 1 | `01_autograd/` | A tiny automatic-differentiation engine and a neural net on top of it, in plain Python | Backpropagation: how a model learns |
| 2 | `02_next_token/` | Next-token prediction on *Alice in Wonderland*: first by counting, then by training a network | Probabilities, cross-entropy loss, softmax, mini-batches, sampling text |
| 3 | `03_mlp_lm/` | A neural language model with embeddings that looks at several previous characters | Embeddings, mini-batches, train/validation split |
| 4 | `04_tensors/` | Stage 3 rewritten with tensors (numpy, then PyTorch) | Why vectorised maths makes training thousands of times faster |
| 5 | `05_transformer/` | A small GPT: self-attention, multi-head attention, transformer blocks | Attention: how a model decides which past tokens matter |
| 6 | `06_tokenizer/` | A byte-pair-encoding tokenizer | How real models turn text into tokens |

## How to use it

Work through the stages in order. In each one:

1. Read the code from top to bottom. The comments explain the why, not only the what.
2. Run it and watch the numbers.
3. Change something (learning rate, layer sizes, number of steps) and predict what will happen before you run it again.

You can start with stage 2 if you want to begin with next-token prediction.
Part A needs nothing else. Part B uses the stage 1 engine; read it when you
want to know how `loss.backward()` works.

## Run it

```bash
cd text_model/02_next_token
python3 text.py           # see how text becomes token ids
python3 count_model.py    # part A: next-letter probabilities by counting (instant)
python3 neural_model.py   # part B: the same, learned by gradient descent (~50s)

cd ../01_autograd
python3 gradcheck.py      # proves the engine computes correct gradients
python3 train.py          # trains a neural net to classify points inside a circle (~25s)
```

Text: *Alice's Adventures in Wonderland* by Lewis Carroll, public domain, from Project Gutenberg.
