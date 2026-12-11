"""Pluggable plain-English grounding: description + frame -> bounding box.

The box only SEEDS segmentation; all reported geometry comes from the mask.
AsyncGrounder runs any backend on a worker thread so the frame loop never waits.
"""
import base64
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROMPT = """You localise one object in an image.
Object description: "{description}"
Reply with ONLY a JSON object, no markdown:
{{"present": true, "x_min": 0, "y_min": 0, "x_max": 0, "y_max": 0, "confidence": 0.0}}
Coordinates are integers on a 0-1000 scale: x from the left edge to the right, y from the top to the bottom.
Use every word of the description (colour, position, held items) to pick the right instance.
The box must be tight around the visible part of that one object.
If no object matches the description, reply {{"present": false}}. Never guess."""


@dataclass
class Grounding:
    present: bool
    box: tuple = None  # (x1, y1, x2, y2) normalised 0..1
    confidence: float = 0.0


def parse_reply(text):
    """Parse a model reply (or a pasted web-chat answer) into a Grounding."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in reply")
    data = json.loads(match.group(0))
    if not data.get("present", True):
        return Grounding(False)
    raw = [float(data[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
    scale = 1.0 if max(raw) <= 1.0 else 1000.0
    x1, y1, x2, y2 = [min(max(v / scale, 0.0), 1.0) for v in raw]
    if x2 - x1 < 0.005 or y2 - y1 < 0.005:
        raise ValueError("degenerate box")
    return Grounding(True, (x1, y1, x2, y2), float(data.get("confidence", 1.0)))


def load_env(path=None):
    """Minimal .env loader; real environment variables take priority."""
    for p in [Path(path)] if path else [Path(".env"), Path(__file__).with_name(".env")]:
        if p.is_file():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class VisionGrounder:
    """Live VLM backend: OpenAI-compatible chat completions or Gemini REST."""

    def __init__(self, timeout=30):
        load_env()
        self.url = os.environ.get("VISION_API_URL", "").rstrip("/")
        self.key = os.environ.get("VISION_API_KEY", "")
        self.model = os.environ.get("VISION_MODEL", "")
        if not (self.url and self.key and self.model):
            raise RuntimeError("Set VISION_API_URL, VISION_API_KEY and VISION_MODEL (env or .env)")
        self.style = os.environ.get("VISION_API_STYLE") or (
            "gemini" if ("generativelanguage" in self.url and "/openai" not in self.url)
            or ":generateContent" in self.url else "openai")
        self.timeout = timeout

    def build_request(self, frame, description):
        h, w = frame.shape[:2]
        k = min(1.0, 1024 / max(h, w))
        if k < 1:
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        image = base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
        text = PROMPT.format(description=description)
        headers = {"Content-Type": "application/json"}
        if self.style == "gemini":
            url = self.url if ":generateContent" in self.url else f"{self.url}/models/{self.model}:generateContent"
            headers["x-goog-api-key"] = self.key
            body = {"contents": [{"parts": [{"text": text},
                    {"inline_data": {"mime_type": "image/jpeg", "data": image}}]}]}
        else:
            url = self.url if self.url.endswith("/chat/completions") else f"{self.url}/chat/completions"
            headers["Authorization"] = f"Bearer {self.key}"
            body = {"model": self.model, "messages": [{"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}}]}]}
        return urllib.request.Request(url, json.dumps(body).encode(), headers)

    def ground(self, frame, description, frame_idx=0):
        request = self.build_request(frame, description)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None
        if self.style == "gemini":
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        else:
            text = data["choices"][0]["message"]["content"]
        return parse_reply(text)


class FileGrounder:
    """Offline mode: replay a saved/pasted JSON reply.

    Accepts one reply object, or a list of replies each with a "from_frame" key.
    Each reply is used once: a stale box must not be re-applied to later frames.
    """

    def __init__(self, path, delay=0.0):
        data = json.loads(Path(path).read_text())
        self.items = data if isinstance(data, list) else [data]
        self.delay = delay

    def ground(self, frame, description, frame_idx=0):
        time.sleep(self.delay)
        due = [i for i in self.items if i.get("from_frame", 0) <= frame_idx]
        if not due:
            return None
        self.items = [i for i in self.items if i not in due]
        return parse_reply(json.dumps(due[-1]))


class ColorMockGrounder:
    """Offline TEST mode only: understands a colour word plus left/right/top/bottom."""

    HUES = {"red": [(0, 8), (170, 180)], "orange": [(9, 22)], "yellow": [(23, 35)],
            "green": [(36, 85)], "blue": [(95, 130)], "purple": [(131, 160)], "pink": [(161, 169)]}

    def __init__(self, delay=0.0):
        self.delay = delay

    def ground(self, frame, description, frame_idx=0):
        time.sleep(self.delay)
        words = re.findall(r"[a-z]+", description.lower())
        colour = next((w for w in words if w in self.HUES), None)
        if colour is None:
            raise RuntimeError("colour mock needs a colour word; use --grounder api for free-form text")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros(frame.shape[:2], np.uint8)
        for lo, hi in self.HUES[colour]:
            mask |= cv2.inRange(hsv, (lo, 90, 50), (hi, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        h, w = mask.shape
        blobs = [i for i in range(1, n) if stats[i, 4] > 0.001 * h * w]
        if not blobs:
            return Grounding(False)
        keys = {"left": lambda i: cents[i][0], "right": lambda i: -cents[i][0],
                "top": lambda i: cents[i][1], "bottom": lambda i: -cents[i][1]}
        key = next((keys[w_] for w_ in words if w_ in keys), lambda i: -stats[i, 4])
        x, y, bw, bh = stats[min(blobs, key=key)][:4]
        return Grounding(True, (x / w, y / h, (x + bw) / w, (y + bh) / h), 1.0)


class AsyncGrounder:
    """One request in flight, on a daemon thread. submit/poll never block."""

    def __init__(self, backend, min_interval=2.0):
        self.backend = backend
        self.min_interval = min_interval
        self.results = queue.Queue()
        self.busy = False
        self.last_submit = -1e9
        self.calls = 0
        self.last_error = None

    def submit(self, frame, description, frame_idx, timestamp):
        now = time.monotonic()
        if self.busy or now - self.last_submit < self.min_interval:
            return False
        self.busy, self.last_submit = True, now
        self.calls += 1
        threading.Thread(target=self._work, args=(frame.copy(), description, frame_idx, timestamp),
                         daemon=True).start()
        return True

    def _work(self, frame, description, frame_idx, timestamp):
        try:
            grounding = self.backend.ground(frame, description, frame_idx)
            if grounding is not None:  # None = backend has nothing new
                self.results.put((grounding, frame, frame_idx, timestamp, description))
        except Exception as e:  # a failed call must never kill tracking
            self.last_error = f"{type(e).__name__}: {e}"
            print(f"[grounder] {self.last_error}", flush=True)
        finally:
            self.busy = False

    def poll(self):
        try:
            return self.results.get_nowait()
        except queue.Empty:
            return None
