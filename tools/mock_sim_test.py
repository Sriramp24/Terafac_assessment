"""
Offline logic test for mission_controller.py.  NOT the real ATLAS simulator:
joints are a stand-in [x, y, z, 0, 0, yaw] so planning / retry / release logic
can be exercised without the repo.  Run:  python3 tools/mock_sim_test.py
"""
import math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "candidate" / "controller"))
import mission_controller as mc


class MockClient:
    def __init__(self, scenario, seed=1):
        self.s, self.rng = scenario, random.Random(seed)
        self.j = [0.38, 0.0, 0.60, 0, 0, 0]
        self.obj = list(scenario["object"]); self.held = False
        self.closes = 0; self.violations = []; self.released_at = None
        self.dest = scenario["dest"]

    def _hit(self, p, carried):
        for (c, sz) in self.s["boxes"]:
            m = 0.04 + (0.04 if carried else 0)          # arm + carried margin
            if all(abs(p[i] - c[i]) < sz[i] / 2 + m for i in range(3)):
                return True
        return False

    def _wrap(self, d): return {"ok": True, "code": "OK", "data": d, "message": ""}
    def scan_environment(self):
        return self._wrap({"scenarioId": self.s["name"],
            "objects": [{"id": "EM-01", "position": self.obj, "yaw": self.s.get("yaw", 0)}],
            "destination": {"id": "destination_station", "position": self.dest},
            "obstacles": [{"type": "box", "position": c, "size": sz} for c, sz in self.s["boxes"]]})
    def get_object_pose(self, i):
        p = list(self.j[:3]) if self.held else [self.obj[0] + self.rng.uniform(-.01, .01),
                                               self.obj[1] + self.rng.uniform(-.01, .01), self.obj[2]]
        if self.held: p[2] -= 0.01
        return self._wrap({"id": i, "pose": {"position": p, "yaw": self.s.get("yaw", 0)}})
    def get_robot_state(self):
        return self._wrap({"joints": self.j, "endEffectorPose": {"position": self.j[:3], "yaw": self.j[5]}})
    def compute_fk(self, j): return self._wrap({"position": j[:3]})
    def solve_ik(self, pose, opt):
        p = pose["position"]; r = math.hypot(p[0], p[1])
        if not (0.2 < r < 0.82 and 0.05 < p[2] < 0.78): return {"ok": False, "code": "IK_FAIL", "message": ""}
        return self._wrap({"solutions": [{"joints": [p[0], p[1], p[2], 0, 0, pose["yaw"]]}]})
    def check_collision(self, q):
        a, b = q["fromJoints"], q["toJoints"]
        for k in range(26):
            t = k / 25; p = [a[i] + (b[i] - a[i]) * t for i in range(3)]
            if self._hit(p, self.held) or p[2] < 0.04: return self._wrap({"colliding": True})
        return self._wrap({"colliding": False})
    def move_joints(self, j, o=None):
        if o and o.get("speedScale", 1) > 1: return {"ok": False, "code": "SPEED"}
        if not self.check_collision({"fromJoints": self.j, "toJoints": j})["data"]["colliding"] is False:
            self.violations.append(("collision", list(j)))
        self.j = list(j); return self._wrap({})
    def move_to_pose(self, p, o=None): return self.move_joints(p["position"] + [0, 0, p["yaw"]], o)
    def close_gripper(self):
        self.closes += 1
        dx, dy, dz = (self.j[i] - self.obj[i] for i in range(3))
        if math.hypot(dx, dy) > 0.032 or abs(dz) > 0.028: return {"ok": False, "code": "NO_OBJECT", "data": None}
        if self.s.get("slip") and self.closes == 1:
            return {"ok": False, "code": "GRIPPER_SLIP_FAULT", "data": None, "message": "slip"}
        self.held = True; return self._wrap({})
    def inspect_gripper(self): return self._wrap({"state": "closed", "holdingObjectId": "EM-01" if self.held else None})
    def open_gripper(self):
        if self.held:
            self.held = False; self.obj = [self.j[0], self.j[1], self.j[2] - 0.01]
            self.released_at = list(self.obj)
        return self._wrap({})
    def get_mission_status(self): return self._wrap({"state": "mock"})


SCEN = {
 "baseline": dict(name="baseline", object=[.46, -.34, .08], dest=[.46, .34, .08], boxes=[]),
 "barrier": dict(name="barrier", object=[.46, -.34, .08], dest=[.46, .34, .08],
                 boxes=[([.46, 0, .21], [.5, .05, .42])]),
 "pillar": dict(name="pillar", object=[.50, -.30, .08], dest=[.48, .38, .08], yaw=0.4,
                boxes=[([.52, 0, .44], [.14, .14, .88])]),
 "inner": dict(name="inner", object=[.50, -.32, .08], dest=[.50, .32, .08],
               boxes=[([.26, 0, .25], [.16, .3, .5]), ([.46, 0, .20], [.05, .35, .40])]),
 "soak": dict(name="soak", object=[.46, -.34, .08], dest=[.46, .38, .08], slip=True,
              boxes=[([.46, 0, .21], [.5, .05, .42])]),
}

if __name__ == "__main__":
    bad = 0
    for name, sc in SCEN.items():
        c = MockClient(sc, seed=7)
        try:
            mc.run_mission(c)
            e = c.released_at
            err = math.hypot(e[0] - sc["dest"][0], e[1] - sc["dest"][1]) * 1000
            ok = err <= 25 and not c.violations and (e[2] - sc["dest"][2]) < 0.045
            print(f"{name:9s} {'PASS' if ok else 'FAIL'}  release_err={err:5.1f} mm  "
                  f"dz={(e[2]-sc['dest'][2])*1000:5.1f} mm  closes={c.closes}  viol={len(c.violations)}")
            bad += not ok
        except Exception as ex:
            print(f"{name:9s} ERROR {ex}"); bad += 1
    sys.exit(1 if bad else 0)
