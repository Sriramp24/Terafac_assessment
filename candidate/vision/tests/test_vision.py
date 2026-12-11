"""python -m unittest discover -s tests -v   (run from candidate/vision)"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner
import synthetic
from grounder import AsyncGrounder, ColorMockGrounder, Grounding, VisionGrounder, parse_reply
from segmenter_tracker import VisionPipeline, clean_mask, mask_geometry


def run(clip, backend, prompt="the red object", fps=30.0, reground_s=0):
    grounder = AsyncGrounder(backend, min_interval=0)
    pipe = VisionPipeline(grounder, reground_s=reground_s)
    rows = []
    for i, (frame, truth) in enumerate(clip):
        out = pipe.process_frame(frame, i / fps, prompt)
        rows.append((out, pipe.last_mask, truth))
        while grounder.busy:  # deterministic tests: let the mock finish between frames
            time.sleep(0.001)
    return rows


def iou(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


class Geometry(unittest.TestCase):
    def test_rotated_rectangles_against_ground_truth(self):
        for angle in (-75, -30, 0, 20, 45, 80):
            mask = np.zeros((480, 640), np.uint8)
            box = cv2.boxPoints(((320.0, 240.0), (200.0, 60.0), angle))
            cv2.fillPoly(mask, [np.round(box * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
            g = mask_geometry(mask)
            self.assertAlmostEqual(g["centroid_px"][0], 320, delta=0.7)
            self.assertAlmostEqual(g["centroid_px"][1], 240, delta=0.7)
            self.assertAlmostEqual(g["area_px"] / 12000, 1.0, delta=0.04)
            self.assertAlmostEqual(g["orientation_deg"], angle, delta=0.7)

    def test_cleaning_removes_specks_and_fills_holes(self):
        mask = np.zeros((200, 200), np.uint8)
        cv2.rectangle(mask, (50, 50), (149, 149), 255, -1)
        mask[100:102, 100:102] = 0
        mask[10:12, 10:12] = 255
        cv2.circle(mask, (180, 180), 8, 255, -1)
        cleaned = clean_mask(mask)
        self.assertEqual(cleaned[100, 100], 255)
        self.assertEqual(cleaned[180, 180], 0)
        self.assertEqual(cleaned[10, 10], 0)


class Pipeline(unittest.TestCase):
    def test_track_lose_reacquire(self):
        rows = run(synthetic.sequence(), ColorMockGrounder())
        states = [r[0]["status"] for r in rows]
        scores = [iou(m, t) for o, m, t in rows if m is not None and t is not None]
        self.assertGreater(len(scores), 125)
        self.assertGreater(np.mean(scores), 0.85)
        for out, mask, truth in rows:
            if truth is None:  # never hallucinate while the object is gone
                self.assertEqual(out["area_px"], 0)
                self.assertIsNone(mask)
        first_lost = states.index("LOST")
        again = states.index("REACQUIRING", first_lost)
        self.assertIn("TRACKING", states[again:])
        self.assertLessEqual(states.index("TRACKING", again) - 110, 3)

    def test_never_present(self):
        rows = run(synthetic.sequence(n=40, absent=range(0, 40)), ColorMockGrounder())
        self.assertTrue(all(o["area_px"] == 0 and o["status"] != "TRACKING" for o, _, _ in rows))

    def test_slow_grounding_does_not_block(self):
        pipe = VisionPipeline(AsyncGrounder(ColorMockGrounder(delay=1.0)))
        frame = next(synthetic.sequence(n=1))[0]
        start = time.perf_counter()
        for i in range(10):
            pipe.process_frame(frame, i / 30, "red object")
        self.assertLess(time.perf_counter() - start, 0.8)


class Adapter(unittest.TestCase):
    def test_parse_replies(self):
        g = parse_reply('Sure:\n```json\n{"present": true,"x_min":100,"y_min":200,"x_max":300,"y_max":400}\n```')
        self.assertEqual(g.box, (0.1, 0.2, 0.3, 0.4))
        self.assertEqual(parse_reply('{"present": false}'), Grounding(False))

    def test_request_formats_against_local_server(self):
        """Real HTTP round trip to a fake server, for both API styles."""
        import os
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        reply = '{"present":true,"x_min":100,"y_min":100,"x_max":500,"y_max":500}'
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                seen.append(self.path)
                body = ({"candidates": [{"content": {"parts": [{"text": reply}]}}]}
                        if "generateContent" in self.path else {"choices": [{"message": {"content": reply}}]})
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        saved = dict(os.environ)
        try:
            os.environ.update(VISION_API_URL=f"http://127.0.0.1:{server.server_port}/v1",
                              VISION_API_KEY="test", VISION_MODEL="m", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
            for style in ("openai", "gemini"):
                os.environ["VISION_API_STYLE"] = style
                self.assertTrue(VisionGrounder().ground(np.zeros((48, 64, 3), np.uint8), "x").present)
            self.assertEqual(seen, ["/v1/chat/completions", "/v1/models/m:generateContent"])
        finally:
            os.environ.clear()
            os.environ.update(saved)
            server.shutdown()


class EndToEnd(unittest.TestCase):
    def test_video_and_frame_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            writer = cv2.VideoWriter(str(tmp / "in.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
            (tmp / "frames").mkdir()
            for i, (frame, _) in enumerate(synthetic.sequence()):
                writer.write(frame)
                cv2.imwrite(str(tmp / "frames" / f"{i:04d}.jpg"), frame)
            writer.release()
            for source in (["--video", str(tmp / "in.mp4")], ["--live", str(tmp / "frames"), "--idle-timeout", "0.5"]):
                s = runner.main(["--prompt", "the red object", "--grounder", "color", "--reground", "0",
                                 "--min-interval", "0.1", "--out", str(tmp / "out"), *source])
                self.assertEqual(s["frames"], 180)
                self.assertGreater(s["status_counts"].get("TRACKING", 0), 100)
                self.assertTrue((tmp / "out" / "annotated.mp4").stat().st_size > 0)
                row = json.loads((tmp / "out" / "tracks.jsonl").read_text().splitlines()[40])
                for key in ("frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm", "bbox",
                            "orientation_deg", "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms"):
                    self.assertIn(key, row)


if __name__ == "__main__":
    unittest.main()
