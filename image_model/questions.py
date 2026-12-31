"""
The questions the model learns, and the right answer for each kind of picture.

Nobody programs "if cat then animal" into the model. This file only makes the
training examples: (picture, question, right answer). The model has to work out
the link between them, the same way it works out what a cat looks like.

To teach it something new, add a line here and train again.
"""

import re

# The 12 cat breeds it can name. Pictures of them are in folders such as cat_persian.
BREEDS = ["abyssinian", "bengal", "birman", "bombay", "british_shorthair", "egyptian_mau",
          "maine_coon", "persian", "ragdoll", "russian_blue", "siamese", "sphynx"]

# "Something else": without it, the model has to call a plastic box a car, a cat or a dog.
# Four folders, because a tiger is an animal and a truck is a vehicle, and it should still know that.
OTHER = ["other_thing", "other_animal", "other_vehicle", "other_food"]

# Five separate models, each trained on its own folder in datasets/.
DATASETS = {
    "car_cat_dog": ["car", "cat", "dog"],
    "apple_car_cat": ["apple", "car", "cat"],
    "car_cat_dog_128": ["car", "cat", "dog"],
    "animals_128": ["car", "cat", "dog", "lion"] + ["cat_" + b for b in BREEDS],
    "animals_other_128": ["car", "cat", "dog", "lion"] + ["cat_" + b for b in BREEDS] + OTHER,
}

# How many pixels wide and high each model sees its pictures.
SIZES = {"car_cat_dog": 32, "apple_car_cat": 32, "car_cat_dog_128": 128, "animals_128": 128,
         "animals_other_128": 128}
CLASSES = ["apple", "car", "cat", "dog", "lion"] + ["cat_" + b for b in BREEDS] + OTHER
ANSWERS = ["apple", "car", "cat", "dog", "lion", "fruit", "vehicle", "animal", "yes", "no"] + [
    b.replace("_", " ") for b in BREEDS] + ["something else"]


def thing(c):
    """The folder cat_persian holds cats, so its thing is 'cat'."""
    return c.split("_")[0]


NAME = {c: "something else" if c in OTHER else thing(c) for c in CLASSES}
KIND = {c: "animal" for c in CLASSES}
KIND.update({"apple": "fruit", "car": "vehicle", "other_vehicle": "vehicle",
             "other_food": "something else", "other_thing": "something else"})
# Asked for the breed: a Persian is "persian", a car is just "car". Plain "cat" is missing here:
# nobody told us the breed of those cats, so this question is never asked about them.
BREED = {c: c[4:].replace("_", " ") if c.startswith("cat_") else NAME[c] for c in CLASSES if c != "cat"}


def yes_for(*things, unsure=()):
    """yes for these, no for the rest. `unsure`: folders where the answer depends on the picture, so never asked."""
    return {c: "yes" if c in things or thing(c) in things else "no" for c in CLASSES if c not in unsure}


# "Does it have wheels?" is yes for a bus and no for a boat, and both are in other_vehicle.
FRUIT = yes_for("apple", unsure=["other_food"])
EAT = yes_for("apple", "other_food", unsure=["other_animal"])
VEHICLE = yes_for("car", "other_vehicle")
CAR_LIKE = yes_for("car", unsure=["other_vehicle"])
ANIMAL = yes_for("cat", "dog", "lion", "other_animal")
FURRY = yes_for("cat", "dog", "lion", unsure=["other_animal"])


# (question, {class: right answer}). A class that is missing is never asked that question.
TRAIN = []

for q in ["what is this", "what is it", "what is in this image", "what is in the picture",
          "what do you see", "what does this photo show", "which object is this", "name this object",
          "ye kya hai", "is image mein kya hai", "is photo mein kya hai", "ye kis chij ki image hai",
          "kis chij ki photo hai ye", "ye image kiski hai", "image mein kya dikh raha hai", "batao ye kya hai"]:
    TRAIN.append((q, NAME))

for q in ["what type of thing is this", "what kind of thing is it", "what category is this",
          "which type is this", "ye kis type ki chij hai", "ye kis tarah ki chij hai",
          "iski category kya hai", "ye kis category mein aata hai"]:
    TRAIN.append((q, KIND))

for q in ["which breed is this", "what breed is this cat", "what breed is it", "name the breed",
          "ye kis breed ki billi hai", "ye kis breed ki cat hai", "iski breed kya hai", "is billi ki breed kya hai",
          "breed ka naam kya hai", "breed batao", "kaun si breed hai", "ye kaun si billi hai", "iski nasal kya hai"]:
    TRAIN.append((q, BREED))

for b in BREEDS:
    answers = {c: "yes" if c == "cat_" + b else "no" for c in CLASSES if c != "cat"}
    for q in ["is this a {}", "is it a {} cat", "kya ye {} hai", "kya ye {} billi hai", "kya iski breed {} hai"]:
        TRAIN.append((q.format(b.replace("_", " ")), answers))

# yes/no questions about every name, in English and Hinglish
WORDS = {
    "apple": yes_for("apple"), "seb": yes_for("apple"), "fruit": FRUIT, "phal": FRUIT,
    "car": yes_for("car"), "gaadi": CAR_LIKE, "vehicle": VEHICLE,
    "cat": yes_for("cat"), "billi": yes_for("cat"), "animal": ANIMAL, "janwar": ANIMAL,
    "lion": yes_for("lion"), "sher": yes_for("lion"),
    "dog": yes_for("dog"), "kutta": yes_for("dog"),
}
for word, answers in WORDS.items():
    for q in ["is this a {}", "is it a {}", "is there a {} in this image", "do you see a {}",
              "kya ye {} hai", "kya is image mein {} hai", "ye {} hai kya", "ye {} hai ya nahi"]:
        TRAIN.append((q.format(word), answers))

# yes/no questions about what the thing is like
for questions, answers in [
    (["can i eat it", "can you eat this", "is it food", "kya ise kha sakte hain", "kya ye khane ki chij hai"], EAT),
    (["does it grow on a tree", "kya ye ped par ugta hai"], FRUIT),
    (["can i drive it", "can you drive this", "kya ise chala sakte hain", "kya ye sadak par chalti hai"], CAR_LIKE),
    (["does it have wheels", "does this have wheels", "kya iske pahiye hain", "kya isme pahiye hain"], CAR_LIKE),
    (["does it have an engine", "kya isme engine hai"], CAR_LIKE),
    (["does it have fur", "does it have a tail", "kya iski poonch hai", "kya iske baal hain"], FURRY),
    (["can it be a pet", "kya ise paal sakte hain"], yes_for("cat", "dog", unsure=["other_animal"])),
    (["does it say meow", "kya ye meow bolti hai"], yes_for("cat", unsure=["other_animal"])),
    (["does it roar", "kya ye dahadta hai"], yes_for("lion", unsure=["other_animal"])),
    (["does it live in the jungle", "kya ye jungle mein rehta hai"], yes_for("lion", unsure=["other_animal"])),
    (["does it bark", "kya ye bhaukta hai"], yes_for("dog", unsure=["other_animal"])),
]:
    TRAIN += [(q, answers) for q in questions]

# Wordings the model is never trained on. They test whether it understood the
# words, or only memorised whole sentences.
UNSEEN = [
    ("what object do you see in this photo", NAME),
    ("batao is photo mein kya dikh raha hai", NAME),
    ("ye photo kis chij ki hai", NAME),
    ("what type of object is it", KIND),
    ("ye image kis category ki hai", KIND),
    ("do you see a cat in the picture", yes_for("cat")),
    ("is photo mein gaadi hai kya", CAR_LIKE),
    ("kya is photo mein billi hai", yes_for("cat")),
    ("is this thing a fruit", FRUIT),
    ("can you eat it", EAT),
    ("kya isme wheels hain", CAR_LIKE),
    ("does this have a tail", FURRY),
    ("kya is photo mein sher hai", yes_for("lion")),
    ("do you see a lion in the picture", yes_for("lion")),
    ("is photo mein kaun si breed ki cat hai", BREED),
    ("what is the breed of this cat", BREED),
    ("kya is photo mein kutta hai", yes_for("dog")),
    ("do you see a dog in the picture", yes_for("dog")),
]

# Different spellings of the same Hinglish word.
SPELLING = {"yeh": "ye", "yah": "ye", "h": "hai", "he": "hai", "hain": "hai", "me": "mein", "main": "mein",
            "cheez": "chij", "cheej": "chij", "chiz": "chij", "gadi": "gaadi", "kiska": "kiski", "kiske": "kiski",
            "poonchh": "poonch", "tasveer": "image", "pic": "picture", "whats": "what", "an": "a",
            "cats": "cat", "cars": "car", "apples": "apple", "dogs": "dog", "lions": "lion", "breeds": "breed", "nasl": "nasal", "konsi": "kaun si", "kaunsi": "kaun si", "kutte": "kutta", "jaanwar": "janwar", "sakta": "sakte", "sakti": "sakte"}


def words(question):
    found = re.findall(r"[a-z]+", question.lower().replace("'", ""))
    return " ".join(SPELLING.get(w, w) for w in found).split()


# Every known word gets a number. 0 is kept for "empty place".
VOCAB = {w: i + 1 for i, w in enumerate(sorted({w for q, _ in TRAIN for w in words(q)}))}
MAX_WORDS = 16


def encode(question, vocab=VOCAB):
    """'is this a car' -> [41, 70, 1, 9, 0, 0, ...]. Unknown words are left out."""
    ids = [vocab[w] for w in words(question) if w in vocab][:MAX_WORDS]
    return ids + [0] * (MAX_WORDS - len(ids))


def unknown_words(question, vocab=VOCAB):
    return [w for w in words(question) if w not in vocab]
