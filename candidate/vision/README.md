# Level 3: prompt-driven segmentation and localization (CPU only)

A VLM turns plain English into a box (slow, async). A local loop turns that box into a mask and keeps it (fast).

## Setup
    cd candidate/vision
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Live demo with an API key
    cp .env.example .env      # set VISION_API_URL, VISION_API_KEY, VISION_MODEL
    python runner.py --prompt "the silver wrench" --video unseen.mp4 --show
    python runner.py --prompt "the person holding a backpack" --live 0 --show          # webcam
    python runner.py --prompt "..." --live http://host/stream.mjpg                     # stream URL
    python runner.py --prompt "..." --live ./incoming_frames --idle-timeout 30         # frame directory

OpenAI-compatible and Gemini REST formats are detected from the URL (override: `VISION_API_STYLE`).
Video files play at their native frame rate so API latency behaves as on a camera
(`--no-pace` disables this; the clip may then end before the first reply arrives).
Programmatic use: `VisionPipeline(AsyncGrounder(VisionGrounder())).process_frame(frame, timestamp, description)`.

## Offline modes (no key)
    python runner.py --prompt "the red object" --video clip.mp4 --grounder color --mock-delay 1.5
    python runner.py --prompt "..." --video clip.mp4 --grounder file --grounding-file reply.json

`color` is a test stub (one colour word plus left/right/top/bottom), not language understanding.
`file` replays an answer pasted from a web chat. Use the prompt in `grounder.PROMPT`.
Boxes are 0-1000 `x_min,y_min,x_max,y_max`; each reply is applied once, so it must match the opening frame
(or give a list with `from_frame`). `sample_grounding.json` matches the synthetic clip.

## Verify
    python -W ignore -m unittest discover -s tests -v
    python benchmark.py

## Outputs
`out/tracks.jsonl` (one row per processed frame) and `out/annotated.mp4`.
The committed samples come from a synthetic clip with the colour mock.

- `status`: `TRACKING`, `REACQUIRING` (searching, or one confirmation frame), `LOST`. Mask fields are
  null and `area_px` is 0 unless `TRACKING`.
- `orientation_deg`: principal axis from image moments, (-90, 90], positive = clockwise on screen.
  Ignore it when `orientation_reliable` is false (round or square shapes).
- `displacement_px` has a 0.5 px deadband against jitter. Centroid and angle are the raw mask values.
- `obb`: min-area rectangle of the mask contour.

## How it works
1. `grounder.py`: one request in flight on a daemon thread; failures are logged and never stop tracking.
2. Seed: GrabCut inside the box (ellipse fallback), then an HSV foreground/background colour model.
3. Per frame: optical flow warps the last mask, colour likelihood refines it, open/close and
   connected-component selection clean it.
4. Rejection: area jumps, centroid teleports and poor similarity to the seed appearance give no mask.
5. Re-acquisition: full-frame colour search (2 confirming frames) plus a new VLM request.
   A VLM "not present" blocks the local search until the VLM sees the object again.

## Known limits
- Camouflage (object colour close to background) is the weakest case; see the answers file.
- A near-identical look-alike can capture the track until the next VLM check.
- Multi-coloured or deforming objects (people) get looser masks than rigid single-colour ones.
- No learned segmentation model; masks come from GrabCut, colour and motion.
- Not yet run against a real VLM API, a physical camera, or real footage.
