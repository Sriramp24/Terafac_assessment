"""
Builds the REQUIRED custom obstacle scenario from a public one WITHOUT assuming its schema:
it deep-copies scenarios/public/obstacle_barrier.json, finds the obstacle list, shifts the
original wall and adds a second (lower) obstacle cloned from it.

    python3 tools/make_custom_scenario.py
    npm run sim -- --scenario candidate/experiments/custom_double_wall.json --seed 42
    # (if that path form is rejected, try:  --scenario custom_double_wall  or check `npm run sim -- --help`)
"""
import copy, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scenarios" / "public" / "obstacle_barrier.json"
DST = ROOT / "candidate" / "experiments" / "custom_double_wall.json"
POS = ("position", "pos", "center", "centre", "location")
SIZE = ("size", "dimensions", "extents")


def find_obstacles(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "obstacles" and isinstance(v, list) and v and isinstance(v[0], dict):
                return v, path + (k,)
            r = find_obstacles(v, path + (k,))
            if r:
                return r
    elif isinstance(node, list):
        for i, v in enumerate(node):
            r = find_obstacles(v, path + (i,))
            if r:
                return r
    return None


def shift(ob, dx, dy, dz=0.0):
    for k in POS:
        v = ob.get(k)
        if isinstance(v, list) and len(v) >= 3:
            v[0] += dx; v[1] += dy; v[2] += dz; return True
        if isinstance(v, dict) and "x" in v:
            v["x"] += dx; v["y"] += dy; v["z"] = v.get("z", 0) + dz; return True
    return False


def main():
    data = json.loads(SRC.read_text())
    found = find_obstacles(data)
    if not found:
        sys.exit("Could not find an 'obstacles' list in the source scenario - send me the JSON.")
    obs, where = found
    # 1) move the original wall a bit further from the robot
    if not shift(obs[0], 0.04, 0.0):
        sys.exit(f"Unknown position key in obstacle: {list(obs[0])}")
    # 2) add a second, lower "mid guard" that forces a different detour
    extra = copy.deepcopy(obs[0])
    shift(extra, -0.14, 0.0)
    for k in SIZE:                      # make it lower / thinner when a size key exists
        v = extra.get(k)
        if isinstance(v, list) and len(v) >= 3:
            v[2] = round(v[2] * 0.7, 3); v[1] = round(v[1] * 0.8, 3)
    for k in ("id", "name"):
        if isinstance(extra.get(k), str):
            extra[k] = extra[k] + "_extra"
    obs.append(extra)
    for k in ("id", "name", "scenarioId", "label"):
        if isinstance(data.get(k), str):
            data[k] = "custom_double_wall"
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(data, indent=2))
    print(f"wrote {DST}  (obstacles at {'/'.join(map(str, where))}: now {len(obs)})")


if __name__ == "__main__":
    main()
