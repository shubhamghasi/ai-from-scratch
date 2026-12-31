"""
The web page: watch the model train, then ask it about your own pictures.

    python app.py        then open http://127.0.0.1:8000

It runs only on this computer. Pictures you upload are not saved or sent anywhere.
"""

import base64
import io
import json
import threading
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

from ask import ask
from model import shrink
from questions import DATASETS, SIZES
from train import HERE, model_file, train

PORT = 8000
stop = threading.Event()
lock = threading.Lock()
EMPTY = {"status": "idle", "loss": [], "epochs": [], "start": None, "result": None, "error": None}


def history_file(name):
    return model_file(name).with_suffix(".json")


def load_history(name):
    """The graphs of the last finished training, so they are still there after a restart."""
    return json.loads(history_file(name).read_text()) if history_file(name).exists() else dict(EMPTY)


runs = {name: load_history(name) for name in DATASETS}
training = None   # name of the dataset being trained right now


def picture_url(image):
    buffer = io.BytesIO()
    kind = "PNG" if image.width <= 32 else "JPEG"
    image.save(buffer, kind, quality=92)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def report(state, event):
    """train() calls this with every new number. The page asks for them twice a second."""
    kind = event.pop("type")
    if kind == "start":
        for w in event["watched"]:
            w["image"] = picture_url(Image.open(w.pop("path")).convert("RGB"))
    with lock:
        if kind == "start":
            state["start"] = event
        elif kind == "step":
            state["loss"].append(round(event["loss"], 4))
        elif kind == "epoch":
            state["epochs"].append(event)
        else:
            state["result"] = event


def run_training(name, epochs, lr):
    global training
    state, error = runs[name], None
    try:
        train(name, epochs, lr, lambda event: report(state, event), stop.is_set)
    except FileNotFoundError:
        error = "Pictures not found. Run this first: python get_data.py"
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    with lock:
        state.update(status="error" if error else "done", error=error)
        training = None
        if state["result"] and state["result"].get("best_epoch"):
            history_file(name).write_text(json.dumps(state))


def dataset_name(value):
    if value not in DATASETS:
        raise ValueError("unknown dataset")
    return value


def start_training(body):
    global training
    name, epochs, lr = dataset_name(body["dataset"]), int(body["epochs"]), float(body["lr"])
    if not (1 <= epochs <= 200 and 0 < lr <= 1):
        raise ValueError("epochs must be 1-200 and the learning rate between 0 and 1")
    with lock:
        if training:
            raise ValueError("already training")
        stop.clear()
        training = name
        runs[name] = {**EMPTY, "status": "training", "loss": [], "epochs": []}
    threading.Thread(target=run_training, args=(name, epochs, lr), daemon=True).start()
    return {}


def stop_training(body):
    stop.set()
    return {}


def answer_question(body):
    name = dataset_name(body["dataset"])
    if not model_file(name).exists():
        raise ValueError("There is no trained model yet. Press Start training first.")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(body["image"].split(",")[-1])))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        raise ValueError("This file could not be read as a picture.")
    return {**ask(image, str(body["question"])[:300], name), "seen": picture_url(shrink(image, SIZES[name]))}


ACTIONS = {"/start": start_training, "/stop": stop_training, "/ask": answer_question}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.reply(200, (Path(HERE) / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/state":
            name = parse_qs(url.query).get("dataset", [""])[0]
            if name not in DATASETS:
                return self.reply(400, {"error": "unknown dataset"})
            with lock:
                body = json.dumps({**runs[name], "dataset": name, "training": training, "model_ready": model_file(name).exists()}).encode()
            self.reply(200, body)
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        # Asking for JSON stops other websites from pressing these buttons for you.
        if self.path not in ACTIONS or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, {"error": "not found"})
        size = int(self.headers.get("Content-Length", 0))
        if size > 20_000_000:
            return self.reply(413, {"error": "This picture is too big (limit about 15 MB)."})
        try:
            self.reply(200, ACTIONS[self.path](json.loads(self.rfile.read(size))))
        except (ValueError, KeyError, TypeError) as e:
            self.reply(400, {"error": str(e)})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT}   (Ctrl+C to quit)")
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
