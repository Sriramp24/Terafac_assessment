#!/usr/bin/env python3
"""CLI: python runner.py --prompt "..." (--video FILE | --live SOURCE)."""
import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from grounder import AsyncGrounder, ColorMockGrounder, FileGrounder, VisionGrounder
from segmenter_tracker import VisionPipeline

IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}
COLOURS = {"TRACKING": (0, 200, 0), "REACQUIRING": (0, 190, 255), "LOST": (0, 0, 255)}


def video_frames(path, pace):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start, i = time.monotonic(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if pace:  # play like a camera so VLM latency behaves as it would live
            time.sleep(max(0.0, start + i / fps - time.monotonic()))
        yield frame, i / fps
        i += 1


def stream_frames(source):
    """Camera index or stream URL. A reader thread keeps only the newest frame."""
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open stream {source}")
    latest, fresh, done = [None], threading.Event(), threading.Event()

    def read():
        while not done.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            latest[0] = frame
            fresh.set()
        done.set()
        fresh.set()

    threading.Thread(target=read, daemon=True).start()
    start = time.monotonic()
    try:
        while True:
            fresh.wait()
            fresh.clear()
            if latest[0] is None or done.is_set():
                break
            frame, latest[0] = latest[0], None
            yield frame, time.monotonic() - start
    finally:
        done.set()


def directory_frames(folder, idle_timeout):
    """Frames dropped into a folder, in name order; ends after idle_timeout seconds without new ones."""
    seen, start, last = set(), time.monotonic(), time.monotonic()
    while time.monotonic() - last < idle_timeout:
        new = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGES and p.name not in seen)
        for path in new:
            frame = cv2.imread(str(path))
            if frame is None:  # possibly still being written
                if time.time() - path.stat().st_mtime > 2:
                    seen.add(path.name)
                continue
            seen.add(path.name)
            last = time.monotonic()
            yield frame, last - start
        time.sleep(0.02)


def annotate(frame, mask, out, fps):
    view = frame.copy()
    colour = COLOURS[out["status"]]
    if mask is not None:
        view[mask > 0] = (0.55 * view[mask > 0] + 0.45 * np.array(colour)).astype(np.uint8)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(view, contours, -1, (255, 255, 255), 2)
        cx, cy = (int(round(v)) for v in out["centroid_px"])
        cv2.drawMarker(view, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
        theta = np.radians(out["orientation_deg"])
        length = max(out["bbox"][2], out["bbox"][3]) * 0.5
        tip = (int(cx + length * np.cos(theta)), int(cy + length * np.sin(theta)))
        cv2.arrowedLine(view, (cx, cy), tip, (255, 0, 255), 2, tipLength=0.2)
    text = f"{out['status']}  {fps:5.1f} FPS  area {out['area_pct']:.2f}%"
    cv2.rectangle(view, (0, 0), (min(view.shape[1], 430), 30), (0, 0, 0), -1)
    cv2.putText(view, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    return view


def build_grounder(args):
    if args.grounder == "api":
        backend = VisionGrounder()
    elif args.grounder == "file":
        if not args.grounding_file:
            raise SystemExit("--grounder file needs --grounding-file")
        backend = FileGrounder(args.grounding_file, args.mock_delay)
    else:
        backend = ColorMockGrounder(args.mock_delay)
    return AsyncGrounder(backend, args.min_interval)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True, help="plain-English object description")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="video file")
    source.add_argument("--live", help="camera index, stream URL, or frame directory")
    p.add_argument("--grounder", choices=["api", "file", "color"], default="api")
    p.add_argument("--grounding-file", help="saved/pasted JSON reply (--grounder file)")
    p.add_argument("--mock-delay", type=float, default=0.0, help="simulated latency for offline grounders")
    p.add_argument("--min-interval", type=float, default=2.0, help="min seconds between API calls")
    p.add_argument("--reground", type=float, default=5.0, help="drift check period in seconds, 0=off")
    p.add_argument("--out", default=str(Path(__file__).with_name("out")))
    p.add_argument("--no-pace", action="store_true", help="read video as fast as possible")
    p.add_argument("--show", action="store_true", help="live preview window (q quits)")
    p.add_argument("--idle-timeout", type=float, default=5.0, help="frame-directory end timeout")
    args = p.parse_args(argv)

    grounder = build_grounder(args)
    pipeline = VisionPipeline(grounder, reground_s=args.reground)
    if args.video:
        frames = video_frames(args.video, not args.no_pace)
        out_fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS) or 30.0
    else:
        frames = directory_frames(args.live, args.idle_timeout) if Path(args.live).is_dir() else stream_frames(args.live)
        out_fps = 20.0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer, latencies, counts, smoothed = None, [], {}, None
    previous = time.monotonic()
    try:
        with open(out_dir / "tracks.jsonl", "w") as tracks:
            for frame, timestamp in frames:
                out = pipeline.process_frame(frame, timestamp, args.prompt)
                tracks.write(json.dumps(out) + "\n")
                tracks.flush()
                latencies.append(out["latency_ms"])
                counts[out["status"]] = counts.get(out["status"], 0) + 1
                now = time.monotonic()
                rate = 1.0 / max(now - previous, 1e-3)
                previous = now
                smoothed = rate if smoothed is None else 0.9 * smoothed + 0.1 * rate
                view = annotate(frame, pipeline.last_mask, out, smoothed)
                if writer is None:
                    size = (view.shape[1], view.shape[0])
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), out_fps, size)
                writer.write(cv2.resize(view, size))
                if args.show:
                    cv2.imshow("tracker", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if not latencies:
        raise SystemExit("no frames received")
    summary = {"frames": len(latencies), "status_counts": counts,
               "latency_ms_avg": round(float(np.mean(latencies)), 2),
               "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
               "vlm_calls": grounder.calls, "last_grounder_error": grounder.last_error}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
