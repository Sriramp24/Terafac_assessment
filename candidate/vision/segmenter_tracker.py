"""Fast CPU segmentation, mask propagation, mask cleaning and spatial geometry.

Seed: GrabCut inside the grounding box -> foreground/background colour model.
Per frame: LK optical flow warps the previous mask, colour likelihood refines it,
morphology + connected components clean it, and an appearance check against the
seed (never updated) decides whether the object is really there.
"""
import time

import cv2
import numpy as np

TRACKING, REACQUIRING, LOST = "TRACKING", "REACQUIRING", "LOST"
BINS = [18, 8, 8]
RANGES = [0, 180, 0, 256, 0, 256]
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def clean_mask(mask, prefer=None, min_area=60):
    """Open/close, then keep the best connected component (largest, or nearest `prefer`)."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    best, best_score = 0, 0.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        score = float(area)
        if prefer is not None:
            score /= 1.0 + (np.hypot(*(cents[i] - prefer)) / 40.0) ** 2
        if score > best_score:
            best, best_score = i, score
    return np.where(labels == best, 255, 0).astype(np.uint8) if best else np.zeros_like(mask)


def mask_geometry(mask):
    """Geometry from a binary mask. Returns None if empty.

    orientation_deg: principal axis in (-90, 90], image coordinates, so positive
    means clockwise on screen from the +x axis.
    """
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] <= 0:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    angle = 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    spread = np.hypot(2 * m["mu11"], m["mu20"] - m["mu02"]) / max(m["mu20"] + m["mu02"], 1e-9)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    contour = max(contours, key=cv2.contourArea)
    (rx, ry), (rw, rh), rangle = cv2.minAreaRect(contour)
    h, w = mask.shape
    return {
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / w, 5), round(cy / h, 5)],
        "bbox": list(cv2.boundingRect(mask)),
        "obb": {"center": [round(rx, 1), round(ry, 1)], "size": [round(rw, 1), round(rh, 1)],
                "angle_deg": round(rangle, 1)},
        "orientation_deg": round(float(angle), 2),
        "orientation_reliable": bool(spread > 0.1),  # False for near-circles/squares
        "area_px": int(round(m["m00"])),
        "area_pct": round(100.0 * m["m00"] / (w * h), 4),
    }


def grabcut_seed(frame, box):
    """Binary object mask for an (x1, y1, x2, y2) pixel box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = max(8, (x2 - x1) // 3), max(8, (y2 - y1) // 3)
    cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
    crop = frame[cy1:cy2, cx1:cx2]
    k = min(1.0, 200 / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    rect = (int((x1 - cx1) * k), int((y1 - cy1) * k), max(2, int((x2 - x1) * k)), max(2, int((y2 - y1) * k)))
    labels = np.zeros(small.shape[:2], np.uint8)
    out = np.zeros((h, w), np.uint8)
    try:
        cv2.setRNGSeed(0)
        cv2.grabCut(small, labels, rect, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)
        fg = np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        out[cy1:cy2, cx1:cx2] = cv2.resize(fg, (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_NEAREST)
        out = clean_mask(out, min_area=20)
    except cv2.error:
        pass
    fill = np.count_nonzero(out) / max(1, (x2 - x1) * (y2 - y1))
    if not 0.12 <= fill <= 1.15:  # GrabCut failed: use the box's inscribed ellipse
        out[:] = 0
        cv2.ellipse(out, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 255, -1)
    return out


def _hist(hsv, mask):
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, BINS, RANGES)
    return hist / max(hist.sum(), 1.0)


class Segmenter:
    """Model of one target plus its track state. All coordinates are working-resolution."""

    def __init__(self, miss_to_lost=8, confirm_frames=2):
        self.miss_to_lost, self.confirm_frames = miss_to_lost, confirm_frames
        self.reset()

    def reset(self):
        self.ref = self.posterior = self.mask = self.prev_gray = None
        self.status, self.missed, self.pending, self.confirmations = REACQUIRING, 0, None, 0
        self.centroid = None
        self.velocity = np.zeros(2)
        self.area = self.ref_area = 0.0
        self.probation = 0  # frames reported REACQUIRING before a mask is trusted again
        self.unverified = False  # re-found locally, not yet confirmed by the model
        self.low_contrast = False
        self.vetoed = False  # model said "absent": no local re-acquisition until it says otherwise

    @property
    def initialised(self):
        return self.ref is not None

    def seed(self, frame, box):
        """Learn the appearance model from a grounding box on `frame`."""
        mask = grabcut_seed(frame, box)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        background = np.full(mask.shape, 255, np.uint8)
        background[cv2.dilate(mask, KERNEL, iterations=3) > 0] = 0
        was_lost = self.status == LOST
        self.reset()
        self.probation = 1 if was_lost else 0
        self.ref = _hist(hsv, mask)
        bg = _hist(hsv, background)
        self.posterior = (255.0 * self.ref / (self.ref + bg + 1e-7)).astype(np.float32)
        self.ref_area = self.area = float(np.count_nonzero(mask))
        ring = ((cv2.dilate(mask, KERNEL, iterations=12) > 0) & (background > 0)).astype(np.uint8)
        self.low_contrast = ring.any() and self._similarity(hsv, ring) > 0.35
        # Start by following from the keyframe: optical flow + seed mask work even when
        # colour alone cannot re-detect the object. A failed follow falls back to search.
        m = cv2.moments(mask, binaryImage=True)
        if m["m00"] > 0:
            self.status, self.mask = TRACKING, mask
            self.centroid = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
            self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _colour_mask(self, hsv):
        # NumPy lookup: cv2.calcBackProject returns zeros for 3-D histograms on OpenCV 5.0.
        index = (hsv[..., 0] // 10).astype(np.intp) * 64 + (hsv[..., 1] >> 5) * 8 + (hsv[..., 2] >> 5)
        return np.where(self.posterior.ravel()[index] > 127, 255, 0).astype(np.uint8)

    def _similarity(self, hsv, mask):
        x, y, w, h = cv2.boundingRect(mask)
        if w == 0:
            return 0.0
        hist = _hist(hsv[y:y + h, x:x + w], mask[y:y + h, x:x + w])
        return float(np.sum(np.sqrt(hist * self.ref)))  # Bhattacharyya coefficient, 0..1

    def _flow_prior(self, gray):
        """Warp the previous mask with the motion of features on the object."""
        if self.mask is None or self.prev_gray is None:
            return None
        pts = cv2.goodFeaturesToTrack(self.prev_gray, 60, 0.01, 5, mask=self.mask)
        if pts is None or len(pts) < 6:
            return None
        nxt, ok1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None, winSize=(21, 21))
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, nxt, None, winSize=(21, 21))
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.5)
        if good.sum() < 6:
            return None
        affine = cv2.estimateAffinePartial2D(pts[good], nxt[good])[0]
        if affine is None or not 0.7 < np.hypot(affine[0, 0], affine[1, 0]) < 1.4:
            return None
        return cv2.warpAffine(self.mask, affine, gray.shape[::-1], flags=cv2.INTER_NEAREST)

    def _follow(self, hsv, gray):
        """Frame-to-frame update while tracking. Returns a mask or None."""
        prior = self._flow_prior(gray)
        base = prior if prior is not None else self.mask
        colour = self._colour_mask(hsv)
        x, y, w, h = cv2.boundingRect(base)
        pad = int(0.35 * max(w, h) + np.linalg.norm(self.velocity)) + 8
        gate = np.zeros_like(base)
        gate[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 255
        if prior is not None:
            gate &= cv2.dilate(prior, KERNEL, iterations=4)
        candidate = clean_mask(colour & gate, prefer=self.centroid + self.velocity)
        # Low colour contrast (e.g. silver on grey): trust the motion-warped mask instead.
        if prior is not None and np.count_nonzero(candidate) < 0.5 * np.count_nonzero(prior):
            warped = clean_mask(prior)
            if self._similarity(hsv, warped) > max(0.6, self._similarity(hsv, candidate)):
                candidate = warped
        geo = cv2.moments(candidate, binaryImage=True)
        if geo["m00"] == 0:
            return None
        ratio = geo["m00"] / self.area
        centre = np.array([geo["m10"] / geo["m00"], geo["m01"] / geo["m00"]])
        jump = np.linalg.norm(centre - (self.centroid + self.velocity))
        if not 0.2 < ratio < 2.5 or jump > max(40.0, 1.2 * np.sqrt(self.area)):
            return None  # noise spike or teleport
        if geo["m00"] < 0.12 * self.ref_area or self._similarity(hsv, candidate) < 0.5:
            return None  # that is not the object
        return candidate

    def _search(self, hsv):
        """Whole-frame re-detection; stricter than following."""
        mask = cv2.morphologyEx(self._colour_mask(hsv), cv2.MORPH_OPEN, KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        best, best_score = None, 0.65
        for i in sorted(range(1, n), key=lambda i: -stats[i, 4])[:8]:
            if not 0.35 < stats[i, 4] / self.ref_area < 2.8:
                continue
            candidate = np.where(labels == i, 255, 0).astype(np.uint8)
            score = self._similarity(hsv, candidate)
            if score > best_score:
                best, best_score = candidate, score
        return best

    def update(self, frame):
        """Advance one frame. Returns (status, mask or None). A mask is returned only when TRACKING."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = None
        if self.initialised:
            if self.status == TRACKING:
                result = self._follow(hsv, gray)
                if result is None:
                    self._miss()
                elif self.probation:
                    self.probation -= 1
                    self.commit(result)
                    self.prev_gray = gray
                    return REACQUIRING, None
            elif not self.vetoed:
                result = self._reacquire(hsv)
            else:
                self._miss()
        self.prev_gray = gray
        return self.status, result

    def _miss(self):
        self.mask, self.pending, self.confirmations = None, None, 0
        self.velocity[:] = 0
        self.missed += 1
        self.status = LOST if self.missed > self.miss_to_lost else REACQUIRING

    def _reacquire(self, hsv):
        found = self._search(hsv)
        if found is None:
            self._miss()
            return None
        m = cv2.moments(found, binaryImage=True)
        centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        near = self.pending is not None and np.linalg.norm(centre - self.pending) < max(50.0, np.sqrt(m["m00"]))
        self.confirmations = self.confirmations + 1 if near else 1
        self.pending = centre
        if self.confirmations < self.confirm_frames:
            self.status = REACQUIRING
            return None
        self.status, self.missed, self.mask = TRACKING, 0, found
        self.centroid, self.area = centre, m["m00"]
        self.velocity[:] = 0
        self.unverified = True
        return found

    def commit(self, mask):
        """Store state after a good followed frame."""
        m = cv2.moments(mask, binaryImage=True)
        centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        self.velocity = 0.5 * self.velocity + 0.5 * (centre - self.centroid)
        self.mask, self.centroid = mask, centre
        self.area = 0.9 * self.area + 0.1 * m["m00"]


class VisionPipeline:
    """The single entry point for files and live streams: process_frame()."""

    def __init__(self, grounder=None, work_width=640, reground_s=5.0):
        self.grounder = grounder  # AsyncGrounder
        self.work_width, self.reground_s = work_width, reground_s
        self.segmenter = Segmenter()
        self.description = None
        self.frame_idx = -1
        self.vlm_timestamp = None
        self.history = {}
        self.absent_votes = 0
        self.last_mask = None
        self.prev_output = None
        self.verify_wanted = False

    def process_frame(self, frame, timestamp, description):
        """frame: BGR uint8; timestamp: seconds; returns the per-frame result dict."""
        start = time.perf_counter()
        self.frame_idx += 1
        if description != self.description:
            self.description = description
            self.segmenter.reset()
            self.vlm_timestamp, self.prev_output = None, None
        h, w = frame.shape[:2]
        k = min(1.0, self.work_width / w)
        small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame

        self._apply_grounding(k)
        status, mask = self.segmenter.update(small)
        if mask is not None and self.segmenter.mask is not mask:  # followed, not freshly re-acquired
            self.segmenter.commit(mask)
        if mask is not None and self.segmenter.unverified and self.grounder is not None:
            self.verify_wanted = True
        self._request_grounding(frame, timestamp)

        out = {"frame_idx": self.frame_idx, "timestamp_ms": round(timestamp * 1000, 1), "status": status,
               "centroid_px": None, "centroid_norm": None, "bbox": None, "obb": None,
               "orientation_deg": None, "orientation_reliable": False, "area_px": 0, "area_pct": 0.0,
               "displacement_px": None, "velocity_px_s": None}
        self.last_mask = None
        if mask is not None:
            full = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if k < 1 else mask
            out.update(mask_geometry(full))
            self.last_mask = full
            if self.prev_output is not None:
                d = np.subtract(out["centroid_px"], self.prev_output["centroid_px"])
                d[np.abs(d) < 0.5] = 0.0  # sub-pixel jitter
                dt = max(timestamp - self.prev_output["timestamp_ms"] / 1000, 1e-3)
                out["displacement_px"] = [round(float(v), 2) for v in d]
                out["velocity_px_s"] = [round(float(v / dt), 1) for v in d]
        self.prev_output = out if mask is not None else None
        self.history[self.frame_idx] = out["bbox"]
        self.history.pop(self.frame_idx - 900, None)

        latency = time.perf_counter() - start
        out["latency_ms"] = round(latency * 1000, 2)
        out["fps_instant"] = round(1.0 / max(latency, 1e-6), 1)
        out["vlm_sync_age_ms"] = (None if self.vlm_timestamp is None
                                  else round((timestamp - self.vlm_timestamp) * 1000, 1))
        return out

    def _request_grounding(self, frame, timestamp):
        if self.grounder is None:
            return
        seg = self.segmenter
        # Check more often when colour cannot be trusted on its own.
        period = min(self.reground_s, 1.5) if seg.low_contrast else self.reground_s
        due = (self.vlm_timestamp is None or seg.status != TRACKING or self.verify_wanted
               or (period and timestamp - self.vlm_timestamp >= period))
        if due and self.grounder.submit(frame, self.description, self.frame_idx, timestamp):
            self.verify_wanted = False

    def _apply_grounding(self, k):
        """Merge a finished (and therefore stale) grounding reply, if any."""
        item = self.grounder.poll() if self.grounder else None
        if item is None:
            return
        grounding, frame, idx, timestamp, description = item
        if description != self.description:
            return
        self.vlm_timestamp = timestamp
        seg = self.segmenter
        if not grounding.present:
            self.absent_votes += 1
            # "Not there" overrides a local track: at once if it was never verified or
            # colour is unreliable, otherwise after two consecutive answers.
            needed = 1 if seg.unverified or seg.low_contrast else 2
            if self.absent_votes >= needed and seg.initialised:
                if seg.status == TRACKING:
                    seg._miss()
                seg.status, seg.vetoed = LOST, True
            return
        self.absent_votes = 0
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = grounding.box
        past = self.history.get(idx)
        if seg.status == TRACKING and past is not None:
            if _iou((x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h), past) > 0.3:
                seg.unverified = False
                return  # the model agrees with what we were tracking on that frame
        small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame
        sh, sw = small.shape[:2]
        # Seed from the frame the model saw, then locate the object in the current frame.
        seg.seed(small, (int(x1 * sw), int(y1 * sh), int(np.ceil(x2 * sw)), int(np.ceil(y2 * sh))))


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / max(aw * ah + bw * bh - iw * ih, 1e-9)
