# Image generator from scratch

It learns from real pictures of cars, cats, dogs and lions, then makes new ones out of pure noise.
This family of methods is called diffusion (this version: flow matching). Large image generators use the same idea, with far more pictures and weights.

## Run it

It uses the pictures and the Python packages of `../image_model`, so set that project up first
(`get_data.py car_cat_dog animals_128`).

```bash
cd image_generator
../image_model/.venv/bin/python app.py          # then open http://127.0.0.1:8001
```

Without the page: `../image_model/.venv/bin/python train.py 20`, then `../image_model/.venv/bin/python generate.py cat`

## Read the code in this order

| File | What it does |
|---|---|
| `data.py` | Loads 35,000 pictures at 32 x 32 pixels |
| `diffusion.py` | Mixes in noise for training, and walks back from noise to make a picture |
| `model.py` | The U-Net: noisy picture in, direction to the noise out |
| `train.py` | The training loop: mix in noise, guess the direction, loss, backward, step |
| `generate.py` | Makes new pictures from a seed |
| `app.py`, `index.html` | The web page |

## Experiments

Predict what will happen first, then try it.

1. Move the epoch slider in the page. What appears first: colours, shapes or details?
2. Generate a cat and a dog with the same seed. What do they share, and why?
3. In `generate.py`, pass `strength=0`, then `strength=6`, to `make_pictures`. What happens to the pictures?
4. Pass `steps=5` instead of 50. What gets worse?
