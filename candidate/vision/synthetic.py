"""Synthetic clips with exact ground-truth masks (for tests and benchmarks)."""
import cv2
import numpy as np


def background(w, h, seed=1):
    rng = np.random.default_rng(seed)
    noise = rng.integers(60, 190, (h // 16, w // 16), np.uint8)
    gray = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.merge([gray, gray, gray])


def draw_object(frame, centre, angle, size=(70, 35), colour=(20, 30, 210)):
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.ellipse(mask, (int(centre[0]), int(centre[1])), size, angle, 0, 360, 255, -1)
    frame[mask > 0] = colour
    # surface texture so optical flow has features to follow
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    for u in (-0.55, 0.0, 0.55):
        p = (int(centre[0] + u * size[0] * c), int(centre[1] + u * size[0] * s))
        cv2.circle(frame, p, max(3, size[1] // 5), tuple(int(v * 0.6) for v in colour), -1)
    return mask


def sequence(n=180, w=640, h=480, absent=range(70, 110)):
    """Yields (frame, truth_mask_or_None). The object leaves during `absent`."""
    bg = background(w, h)
    rng = np.random.default_rng(2)
    for i in range(n):
        frame = bg.copy()
        cv2.rectangle(frame, (int(w * .75), int(h * .70)), (int(w * .85), int(h * .85)), (200, 90, 20), -1)
        truth = None
        if i not in absent:
            s = w / 640
            centre = (s * (100 + 2.5 * i), h * 0.45 + s * 60 * np.sin(i / 20))
            truth = draw_object(frame, centre, (i * 1.2) % 180, (int(70 * s), int(35 * s)))
        noise = rng.integers(-6, 7, frame.shape, np.int16)
        yield np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8), truth
