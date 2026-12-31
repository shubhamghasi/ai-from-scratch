"""
The web page: watch the model learn to draw, then ask it for new pictures.

    ../image_model/.venv/bin/python app.py        then open http://127.0.0.1:8001
"""

import base64
import io
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from data import CLASSES
from generate import generate
from train import HERE, MODEL_FILE, SAMPLES, grid, load_history, train

PORT = 8001
stop = threading.Event()
lock = threading.Lock()
gpu = threading.Lock()
history = load_history()
state = {"status": "idle", "error": None, "goal": history["epochs"], "epochs": history["epochs"],
         "steps_per_epoch": history["steps_per_epoch"], "loss": history["loss"]}


def report(event):
    with lock:
        if event["type"] == "start":
            old = event["history"]
            state.update(goal=event["goal"], epochs=old["epochs"], steps_per_epoch=old["steps_per_epoch"],
                         loss=list(old["loss"]), pictures=event["pictures"])
        elif event["type"] == "loss":
            state["loss"].append([event["step"], event["loss"]])
        else:
            state["epochs"] = event["epoch"]


def run_training(epochs, fresh):
    error = None
    try:
        train(epochs, report, stop.is_set, gpu, fresh)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    with lock:
        state.update(status="error" if error else "idle", error=error)


def start_training(body):
    epochs = int(body["epochs"])
    if not 1 <= epochs <= 500:
        raise ValueError("epochs must be 1-500")
    with lock:
        if state["status"] == "training":
            raise ValueError("already training")
        stop.clear()
        state.update(status="training", error=None)
    threading.Thread(target=run_training, args=(epochs, bool(body.get("fresh"))), daemon=True).start()
    return {}


def stop_training(body):
    stop.set()
    return {}


def picture_url(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def make(body):
    if body["name"] not in CLASSES:
        raise ValueError("unknown class")
    if not MODEL_FILE.exists():
        raise ValueError("There is no model yet. It is saved after the first epoch.")
    seed = int(body["seed"]) if str(body.get("seed", "")).strip() else random.randrange(1_000_000)
    with gpu:   # wait for the current training step
        pictures, story = generate(body["name"], seed)
    return {"seed": seed, "pictures": [picture_url(grid(p[None], 1)) for p in pictures],
            "story": [picture_url(grid(p[None], 1)) for p in story]}


ACTIONS = {"/start": start_training, "/stop": stop_training, "/make": make}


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
        path = self.path.split("?")[0]
        if path == "/":
            return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/state":
            with lock:
                return self.reply(200, json.dumps({**state, "classes": CLASSES, "model_ready": MODEL_FILE.exists()}).encode())
        if path.startswith("/samples/") and path[9:].isdigit():
            file = SAMPLES / f"epoch_{int(path[9:]):04d}.png"
            if file.exists():
                return self.reply(200, file.read_bytes(), "image/png")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        # Asking for JSON stops other websites from pressing these buttons for you.
        if self.path not in ACTIONS or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, {"error": "not found"})
        try:
            self.reply(200, ACTIONS[self.path](json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))))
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
