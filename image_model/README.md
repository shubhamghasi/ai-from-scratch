# Image model from scratch

There are five models, each with its own pictures. Choose one at the top of the page.

| Model | Training pictures | From |
|---|---|---|
| `car_cat_dog` | 15,000 (5,000 per class) | CIFAR-10 |
| `apple_car_cat` | 10,000 (2,846 apples, 3,577 cars, 3,577 cats) | CIFAR and Open Images, mixed in the same proportion for every class |
| `car_cat_dog_128` | About 14,900, 128 x 128 pixels | Open Images |
| `animals_128` | About 20,000: car, cat, dog, lion, and 12 cat breeds (about 170 pictures each) | Open Images and Oxford-IIIT Pet |
| `animals_other_128` | The same, plus 6,500 pictures of other things, so it can say "something else" | Open Images and Oxford-IIIT Pet |

Give it folders of pictures, watch it learn in a web page, then ask it questions about a new picture.

## Run it

```bash
cd image_model
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python get_data.py    # only needed once, about 25 minutes
.venv/bin/python app.py         # then open http://127.0.0.1:8000
```

Without the page: `.venv/bin/python train.py car_cat_dog`, then `.venv/bin/python ask.py photo.jpg "kya ye car hai?" car_cat_dog`

## Read the code in this order

| File | What it does |
|---|---|
| `get_data.py` | Fills `datasets/<model>/train` and `test`. The folder name is the label |
| `questions.py` | The questions, and the right answer for each kind of picture |
| `model.py` | The model: an eye for the picture, word vectors for the question, a brain that joins them |
| `train.py` | The training loop: guess, loss, backward, step |
| `ask.py` | Loads the weights from `models/` and answers. It never opens the training pictures |
| `app.py`, `index.html` | The web page |

## What it can and cannot do

- It answers with one word: a class name, a cat breed, fruit, vehicle, animal, yes or no. It cannot write a sentence.
- It must choose one of them. Show a plastic box to a model without "something else" and it says car, with 99%. The percentages always add up to 100%, whatever the picture is.
- It knows 12 cat breeds: Abyssinian, Bengal, Birman, Bombay, British Shorthair, Egyptian Mau, Maine Coon, Persian, Ragdoll, Russian Blue, Siamese, Sphynx. Any other cat gets one of these names.
- It knows only the words in `questions.py`. The page tells you when a question has a word it never learned.
- It ignores word order, and sees every picture as 32 x 32 pixels (128 x 128 for the `_128` models).

## Experiments

Predict what will happen first, then try it.

1. In the page, train with learning rate 0.1, then 0.00001. What happens to the loss?
2. Rename `datasets/` and ask a question. It still answers, because it needs only the file in `models/`.
3. Keep only 50 pictures per class. The loss still falls. Does the accuracy still rise?
4. Add a question to `questions.py`, train again, and ask it with different wording.
5. Ask the `apple_car_cat` model about a dog, then ask `car_cat_dog`. Why do the answers differ?

Pictures: CIFAR-10 and CIFAR-100 (Krizhevsky, 2009), Open Images (photos listed as CC BY 2.0), and the Oxford-IIIT Pet dataset (Parkhi et al., 2012).
