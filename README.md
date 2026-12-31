# AI models from scratch

A long-term personal project to understand AI by building it: small models, written and trained from zero, improved step by step.

## Goal

- **Understand every core concept of AI from the basics**, by writing it, running it and breaking it.
- **Keep improving the same models over time**, and learn from what each change does.
- End up with one model that looks at a photo and describes it in a sentence, and another that turns a sentence into a picture. Both small, both built here.

## Why build it this way

Using a ready-made model gives a better result in five minutes, but it hides everything worth learning.
A small model that you trained yourself shows where its answers come from, and why it fails.

Two rules follow from that:

1. **No pretrained models.** Every weight starts as a random number and is trained here. PyTorch is used for the maths, and stage 1 of the text model builds even that part by hand.
2. **When a result is weak, find out why.** The next step is a better idea, cleaner data or more training, not a borrowed model.

## Scope

| Project | Folder | What it does | Status |
|---|---|---|---|
| Text model | [text_model/](text_model/) | Predicts the next letter, and grows step by step into a small GPT | Stages 1 and 2 of 6 built |
| Image model | [image_model/](image_model/) | Looks at a photo and answers questions about it in English or Hinglish. Has a web page | Working, 5 trained versions |
| Image generator | [image_generator/](image_generator/) | Makes new pictures of cars, cats, dogs and lions out of pure noise. Has a web page | First version in training |

**Not in scope:** competing with large models, or a product for real users. The models are small enough to train on one laptop, and their answers are often wrong.

## What we have learned so far

All accuracies are on photos the model never trained on.

| Experiment | Result | Lesson |
|---|---|---|
| Car, cat, dog at 32x32, then at 128x128 with new photos | 78% → 90% on the same test photos | Detail matters: dogs went from 61% to 90%. The data and the model size changed too, so it is not only the pixels |
| Show a plastic box to a model that knows only car, cat and dog | "car", 98.8% sure | A percentage compares the known answers. It does not mean the model is right |
| Add 6,500 pictures of "something else" | The box is no longer a car. 78% of never-seen kinds of things are recognised as something else, but correct cars fell from 99% to 93% | Being careful has a price |
| 12 cat breeds with about 170 pictures each | 61% right (guessing: 8%) | Even little data teaches something. The mistakes are between breeds that look alike |
| Generator, first version: "which noise is in this picture?" | Only colourful blobs after 14 epochs | The question was too easy when almost everything was noise. The model has to be asked the right thing |
| Generator, second version: "which direction leads from picture to noise?" | Cars become recognisable after about 12 epochs. Cats, dogs and lions do not yet | Lions have only 1,114 pictures. The model learned their colours, not their shape |

## Roadmap

1. Finish training the first image generator, and measure it with our own image model
2. Text model, stages 3 and 4: embeddings and tensors
3. Text model, stage 5: attention and a small GPT
4. Sentence to picture with simple shapes: "red circle on blue square"
5. Photo to sentence: join the image model and the text model
6. Image generator, second version: cleaner data, more training, larger pictures

## How we work

- Change one thing at a time. Otherwise nobody knows what helped.
- Write down what you expect before running an experiment.
- Test on pictures the model has never seen, and report bad results too.
- Look at the data. Some "dog" pictures turned out to be cats.

## Set up

You need Python 3.9 or newer. The text model needs nothing else. For the two image projects:

```bash
cd image_model
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python get_data.py     # downloads the pictures, only needed once
.venv/bin/python app.py          # then open http://127.0.0.1:8000
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.
The code uses an NVIDIA GPU or an Apple GPU by itself when PyTorch supports it. On Windows, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/); the plain `pip install torch` usually has no GPU support there.

Pictures and trained models are not in this repository. `get_data.py` downloads the pictures, and training makes the models.
Each project folder has its own README with details.

## Data

- *Alice's Adventures in Wonderland*, Lewis Carroll, from Project Gutenberg (public domain)
- CIFAR-10 and CIFAR-100, Alex Krizhevsky, 2009
- Open Images, Google (photos listed as CC BY 2.0)
- Oxford-IIIT Pet, Parkhi et al., 2012
