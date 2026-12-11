"""
READ-ONLY probe of the real ATLAS API (moves nothing, uses no mission time).
Run from the repo root (after the sim is reachable the same way `npm run diagnostic:py` does):

    python3 tools/probe_api.py            # prints + writes probe_output.json

If the controller ever fails with "cannot find ..." paste probe_output.json back to me.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))
from atlas_client import AtlasClient  # noqa: E402

out = {}
with AtlasClient() as a:
    def rec(name, fn, *args):
        try:
            out[name] = fn(*args)
        except Exception as e:  # keep going
            out[name] = {"EXCEPTION": repr(e)}
        print(f"\n=== {name}\n{json.dumps(out[name], indent=2)[:1800]}")
    rec("scan_environment", a.scan_environment)
    rec("get_robot_state", a.get_robot_state)
    rec("inspect_gripper", a.inspect_gripper)
    rec("get_mission_status", a.get_mission_status)
    rec("get_object_pose(EM-01)", a.get_object_pose, "EM-01")
    rec("solve_ik", a.solve_ik, {"position": [0.46, -0.34, 0.22], "yaw": 0.0}, {"seedJoints": [0, 0, 0, 0, 1.5708, 0]})
    rec("check_collision", a.check_collision, {"fromJoints": [0, 0, 0, 0, 1.5708, 0], "toJoints": [0, 0.1, 0, 0, 1.5708, 0]})
    rec("client_methods", lambda: [m for m in dir(a) if not m.startswith("_")])
Path("probe_output.json").write_text(json.dumps(out, indent=2))
print("\nSaved probe_output.json")
