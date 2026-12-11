"""
PROJECT ATLAS - Level 1 fault-resilient mission controller (Python, command mode)

Strategy
--------
1. Read EVERYTHING dynamically (scanEnvironment / getObjectPose / env.obstacles).
2. Plan in joint space using only free "plan-without-moving" tools
   (solveIK + checkCollision).  Collision checking is the simulator's own swept
   check (links + gripper + carried box), so nothing is hardcoded per scenario.
     a) direct segment,
     b) lift-traverse-lower templates at several cruise heights / lateral detours,
     c) lazy A* over a 3D lattice of top-down IK waypoints (fallback for unseen
        layouts), followed by greedy shortcut smoothing.
3. Execute exactly the joint segments that were collision-checked (moveJoints).
4. Faults / noise:
     - median of several unheld pose reads (never adds XY bias),
     - closeGripper result AND inspectGripper are checked, again after lifting,
     - on GRIPPER_SLIP_FAULT (or lost object): openGripper, re-read pose, retry,
     - after grasp, the *held* object pose is used to cancel residual XY offset
       between TCP and module so the release lands on station B's centre.
5. Release low (module bottom ~1 cm above the platform) -> no UNSAFE_DROP_HEIGHT.
"""
from __future__ import annotations

import heapq
import itertools
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
try:  # the real SDK
    from atlas_client import AtlasClient  # type: ignore  # noqa: E402
except Exception:  # pragma: no cover - lets the file be imported for tests
    AtlasClient = None  # type: ignore

# ----------------------------------------------------------------- tunables
TARGET_OBJECT_ID = "EM-01"
GRASP_Z_OFFSET = 0.010        # TCP above module centre while grasping (limit 0.028)
PREGRASP_HEIGHT = 0.14        # hover height above module centre
RELEASE_CLEARANCE = 0.015     # module centre this far above its resting z at B
RELEASE_HOVER = 0.14          # hover above B before the final descent
MAX_GRASP_ATTEMPTS = 4
PLAN_BUDGET_S = 4.0           # wall-clock budget per transit plan
FAST, MED, SLOW = 0.75, 0.6, 0.4
Z_MIN, Z_MAX = 0.12, 0.74     # lattice / cruise height limits (TCP)
LATTICE_X = [0.22 + 0.07 * i for i in range(8)]        # 0.22 .. 0.71
LATTICE_Y = [-0.64 + 0.08 * i for i in range(17)]      # -0.64 .. 0.64
LATTICE_Z = [0.14 + 0.08 * i for i in range(8)]        # 0.14 .. 0.70
LINK_RADIUS = 0.24            # start/goal connect to lattice nodes within this

Vec = List[float]
Plan = List[Tuple[Vec, Vec]]  # [(tcp position, joints)]


class MissionError(RuntimeError):
    pass


# ---------------------------------------------------------- tolerant parsing
_POS_KEYS = {"position", "pos", "center", "centre", "location", "translation"}
_JOINT_KEYS = {"joints", "jointpositions", "jointangles", "joint_positions",
               "q", "jointstate", "solution"}
_TCP_KEYS = {"tcp", "tcppose", "tcpposition", "endeffector", "endeffectorpose",
             "eepose", "endeffectorposition", "tool", "toolpose"}


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _num_list(v: Any, n: int) -> Optional[Vec]:
    if isinstance(v, (list, tuple)) and len(v) >= n and all(_is_num(x) for x in v[:n]):
        return [float(x) for x in v[:n]]
    if n == 3 and isinstance(v, dict) and all(_is_num(v.get(k)) for k in "xyz"):
        return [float(v["x"]), float(v["y"]), float(v["z"])]
    return None


def _bfs(obj: Any):
    queue = [obj]
    while queue:
        cur = queue.pop(0)
        yield cur
        if isinstance(cur, dict):
            queue.extend(v for v in cur.values() if isinstance(v, (dict, list)))
        elif isinstance(cur, list):
            queue.extend(v for v in cur if isinstance(v, (dict, list)))


def _find_vec(obj: Any, names: set, n: int) -> Optional[Vec]:
    for cur in _bfs(obj):
        if isinstance(cur, dict):
            for k, v in cur.items():
                if str(k).lower() in names:
                    r = _num_list(v, n)
                    if r:
                        return r
    return None


def _find_pos(obj: Any, names: set = _POS_KEYS) -> Optional[Vec]:
    """Find a 3-vector under any of `names`; also looks inside nested pose dicts."""
    direct = _num_list(obj, 3)
    if direct:
        return direct
    for cur in _bfs(obj):
        if isinstance(cur, dict):
            for k, v in cur.items():
                if str(k).lower() in names:
                    r = _num_list(v, 3) or _find_vec(v, _POS_KEYS, 3)
                    if r:
                        return r
    return _num_list(obj, 3) if isinstance(obj, dict) else None


def _find_yaw(obj: Any) -> float:
    for cur in _bfs(obj):
        if isinstance(cur, dict):
            for k, v in cur.items():
                if str(k).lower() in ("yaw", "rotationyaw", "heading", "theta") and _is_num(v):
                    return float(v)
            for k in ("rpy", "euler", "rotation", "orientation"):
                v = cur.get(k)
                if isinstance(v, dict) and _is_num(v.get("yaw")):
                    return float(v["yaw"])
                if isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_num(x) for x in v):
                    return float(v[2])
    return 0.0


def _joints_candidates(data: Any) -> List[Vec]:
    out: List[Vec] = []
    for cur in _bfs(data):
        if isinstance(cur, dict):
            for k, v in cur.items():
                if str(k).lower() in _JOINT_KEYS:
                    r = _num_list(v, 6)
                    if r:
                        out.append(r)
    return out


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _jdist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ----------------------------------------------------------------- API layer
class Api:
    """Thin wrapper: uses AtlasClient methods when present, raw HTTP otherwise."""

    _CAMEL = {
        "scan_environment": "scanEnvironment", "get_object_pose": "getObjectPose",
        "get_robot_state": "getRobotState", "inspect_gripper": "inspectGripper",
        "get_mission_status": "getMissionStatus", "solve_ik": "solveIK",
        "compute_fk": "computeFK", "check_collision": "checkCollision",
        "move_to_pose": "moveToPose", "move_joints": "moveJoints",
        "close_gripper": "closeGripper", "open_gripper": "openGripper",
    }

    def __init__(self, client: Any) -> None:
        self.client = client
        self._http_shape: Optional[int] = None
        self.calls = 0

    def call(self, snake: str, *args: Any) -> Dict[str, Any]:
        self.calls += 1
        fn = getattr(self.client, snake, None)
        if callable(fn):
            r = fn(*args)
        else:
            r = self._http(self._CAMEL[snake], args)
        if not isinstance(r, dict):
            r = {"ok": True, "code": "OK", "data": r, "message": ""}
        return r

    # --- raw HTTP fallback: POST ${ATLAS_SIM_URL}/tool (shape probed once)
    def _http(self, camel: str, args: Tuple[Any, ...]) -> Dict[str, Any]:
        base = os.environ.get("ATLAS_SIM_URL", "http://localhost:8787").rstrip("/")
        a = list(args)
        payloads = [
            {"tool": camel, "args": a[0] if len(a) == 1 else a},
            {"tool": camel, "args": {"args": a}},
            {"name": camel, "arguments": a[0] if len(a) == 1 else a},
            {"tool": camel, "input": a[0] if len(a) == 1 else a},
        ]
        order = ([self._http_shape] if self._http_shape is not None else []) + \
                [i for i in range(len(payloads)) if i != self._http_shape]
        last: Any = None
        for i in order:
            req = urllib.request.Request(
                base + "/tool", data=json.dumps(payloads[i]).encode(),
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    last = json.loads(resp.read().decode())
                self._http_shape = i
                return last
            except Exception as exc:  # try next shape
                last = {"ok": False, "code": "HTTP_ERROR", "message": str(exc)}
        return last

    # --- convenience --------------------------------------------------------
    @staticmethod
    def ok(r: Dict[str, Any]) -> bool:
        return bool(r.get("ok", True)) and r.get("ok") is not False

    @staticmethod
    def data(r: Dict[str, Any]) -> Any:
        return r.get("data", r)


# ------------------------------------------------------------------ the brain
class Controller:
    def __init__(self, client: Any) -> None:
        self.api = Api(client)
        self.obstacle_top = 0.0
        self.obstacle_boxes: List[Tuple[Vec, Vec]] = []
        self.yaw = 0.0
        self._ik_fail: set = set()
        self._edge_cache: Dict[Tuple[Tuple[float, ...], Tuple[float, ...]], bool] = {}

    # ----------------------------------------------------------- read helpers
    def joints_now(self) -> Vec:
        st = self.api.data(self.api.call("get_robot_state"))
        c = _joints_candidates(st)
        if not c:
            raise MissionError(f"cannot find joint angles in robot state: {st}")
        return c[0]

    def tcp_now(self, joints: Optional[Vec] = None) -> Vec:
        st = self.api.data(self.api.call("get_robot_state"))
        p = _find_pos(st, _TCP_KEYS)
        if p:
            return p
        j = joints or self.joints_now()
        fk = self.api.data(self.api.call("compute_fk", j))
        p = _find_pos(fk, _TCP_KEYS | _POS_KEYS)
        if p:
            return p
        raise MissionError(f"cannot find TCP position: {st} / {fk}")

    def object_pose(self, obj_id: str, reads: int = 3) -> Tuple[Vec, float]:
        """Median of several reads: reduces +-10 mm unheld sensor noise, never biases."""
        xs: List[Vec] = []
        yaws: List[float] = []
        for _ in range(reads):
            r = self.api.call("get_object_pose", obj_id)
            if not self.api.ok(r):
                continue
            d = self.api.data(r)
            p = _find_pos(d)
            if p:
                xs.append(p)
                yaws.append(_find_yaw(d))
        if not xs:
            raise MissionError(f"cannot read pose of {obj_id}")
        med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
        pos = [med([p[i] for p in xs]) for i in range(3)]
        return pos, med(yaws)

    # ------------------------------------------------------- obstacle summary
    def digest_obstacles(self, obstacles: Any) -> None:
        self.obstacle_top = 0.0
        if not isinstance(obstacles, list):
            return
        for o in obstacles:
            if not isinstance(o, dict):
                continue
            p = _find_pos(o)
            if not p:
                continue
            size = o.get("size") or o.get("dimensions") or o.get("extents")
            sz = 0.0
            if isinstance(size, (list, tuple)) and len(size) >= 3 and all(_is_num(x) for x in size[:3]):
                sz = float(size[2])
            elif isinstance(size, dict):
                sz = float(size.get("z", size.get("height", 0.0)) or 0.0)
            if _is_num(o.get("height")):
                sz = max(sz, float(o["height"]))
            # conservative: assume `position` may be base- or centre-referenced
            self.obstacle_top = max(self.obstacle_top, p[2] + sz, p[2] + sz / 2)

    # ------------------------------------------------------- IK / collision
    def ik(self, pos: Vec, yaw: float, seed: Vec) -> Optional[Vec]:
        key = (round(pos[0], 3), round(pos[1], 3), round(pos[2], 3), round(yaw, 2))
        if key in self._ik_fail:
            return None
        r = self.api.call("solve_ik", {"position": pos, "yaw": yaw}, {"seedJoints": seed})
        if not self.api.ok(r):
            self._ik_fail.add(key)
            return None
        cands = _joints_candidates(self.api.data(r))
        if not cands:
            self._ik_fail.add(key)
            return None
        return min(cands, key=lambda c: _jdist(c, seed))  # nearest branch to seed

    def free(self, a: Vec, b: Vec) -> bool:
        key = (tuple(round(x, 4) for x in a), tuple(round(x, 4) for x in b))
        hit = self._edge_cache.get(key)
        if hit is not None:
            return hit
        r = self.api.call("check_collision", {"fromJoints": a, "toJoints": b})
        res = False
        if self.api.ok(r):
            d = self.api.data(r)
            res = True
            if isinstance(d, bool):
                res = not d
            elif isinstance(d, dict):
                for k in ("colliding", "collision", "hasCollision", "inCollision"):
                    if isinstance(d.get(k), bool):
                        res = not d[k]
                        break
                else:
                    for k in ("safe", "collisionFree", "free", "clear"):
                        if isinstance(d.get(k), bool):
                            res = d[k]
                            break
                    else:
                        # any non-empty list of collisions means blocked
                        for k in ("collisions", "contacts", "violations"):
                            if isinstance(d.get(k), list):
                                res = len(d[k]) == 0
                                break
        self._edge_cache[key] = res
        return res

    # --------------------------------------------------------------- planning
    def _try_via(self, pts: List[Vec], start_j: Vec, yaw: float) -> Optional[Plan]:
        cur, plan = start_j, []
        for p in pts:
            j = self.ik(p, yaw, cur)
            if j is None or not self.free(cur, j):
                return None
            plan.append((p, j))
            cur = j
        return plan

    def _templates(self, s: Vec, g: Vec) -> List[List[Vec]]:
        mid_x, mid_y = (s[0] + g[0]) / 2, (s[1] + g[1]) / 2
        zs = sorted({min(Z_MAX, max(Z_MIN, z)) for z in
                     (self.obstacle_top + 0.12, self.obstacle_top + 0.2, 0.40, 0.50, 0.60, 0.70)})
        out: List[List[Vec]] = [[g]]
        for z in zs:
            out.append([[s[0], s[1], z], [g[0], g[1], z], g])
            out.append([[s[0], s[1], z], [mid_x, mid_y, z], [g[0], g[1], z], g])
        for z in (0.30, 0.42, 0.55):
            for ym in (0.34, -0.34, 0.5, -0.5):
                for xm in (mid_x, 0.55, 0.30):
                    out.append([[s[0], s[1], max(z, s[2])], [xm, ym, z],
                                [g[0], g[1], max(z, g[2])], g])
        return out

    def _lattice(self, s: Vec, sj: Vec, g: Vec, gj: Vec, yaw: float, deadline: float) -> Optional[Plan]:
        """Lazy weighted A* over a 3D lattice of top-down IK waypoints."""
        S, G = ("S",), ("G",)
        pos_of: Dict[Any, Vec] = {S: s, G: g}
        joints: Dict[Any, Vec] = {S: sj}
        gscore: Dict[Any, float] = {S: 0.0}
        parent: Dict[Any, Any] = {}
        W = 1.6
        counter = itertools.count()
        openq: List[Tuple[float, int, Any]] = [(W * _dist(s, g), next(counter), S)]
        closed: set = set()

        def lat_pos(k: Tuple[int, int, int]) -> Vec:
            return [LATTICE_X[k[0]], LATTICE_Y[k[1]], LATTICE_Z[k[2]]]

        near_s = sorted(
            ((i, j, k) for i in range(len(LATTICE_X)) for j in range(len(LATTICE_Y))
             for k in range(len(LATTICE_Z)) if _dist(lat_pos((i, j, k)), s) <= LINK_RADIUS),
            key=lambda k: _dist(lat_pos(k), s))[:14]

        def neighbours(n: Any) -> List[Any]:
            if n == S:
                return list(near_s)
            i, j, k = n
            out: List[Any] = []
            for di, dj, dk in itertools.product((-1, 0, 1), repeat=3):
                if (di, dj, dk) == (0, 0, 0):
                    continue
                if abs(di) + abs(dj) + abs(dk) > 2:
                    continue
                a, b, c = i + di, j + dj, k + dk
                if 0 <= a < len(LATTICE_X) and 0 <= b < len(LATTICE_Y) and 0 <= c < len(LATTICE_Z):
                    out.append((a, b, c))
            if _dist(lat_pos(n), g) <= LINK_RADIUS:
                out.append(G)
            return out

        while openq and time.time() < deadline:
            _, _, n = heapq.heappop(openq)
            if n in closed:
                continue
            if n == G:
                path: List[Any] = [G]
                while path[-1] in parent:
                    path.append(parent[path[-1]])
                path.reverse()
                plan: Plan = [(pos_of[x], joints[x]) for x in path if x != S]
                return self._smooth(sj, plan, deadline + 1.0)
            closed.add(n)
            for m in neighbours(n):
                if m in closed:
                    continue
                if m not in pos_of:
                    pos_of[m] = g if m == G else lat_pos(m)
                p = pos_of[m]
                if m == G:
                    j = gj
                else:
                    j = self.ik(p, yaw, joints[n])
                if j is None or not self.free(joints[n], j):
                    continue
                ng = gscore[n] + _dist(pos_of[n], p)
                if ng < gscore.get(m, 1e9):
                    gscore[m], parent[m], joints[m] = ng, n, j
                    heapq.heappush(openq, (ng + W * _dist(p, g), next(counter), m))
        return None

    def _smooth(self, sj: Vec, plan: Plan, deadline: float) -> Plan:
        pts: Plan = [(self.tcp_start, sj)] + plan
        out: Plan = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            nxt = i + 1
            for j in range(len(pts) - 1, i + 1, -1):
                if time.time() > deadline:
                    break
                if self.free(pts[i][1], pts[j][1]):
                    nxt = j
                    break
            out.append(pts[nxt])
            i = nxt
        return out[1:]

    def plan_transit(self, s: Vec, sj: Vec, g: Vec, yaw: float) -> Plan:
        self.tcp_start = s
        gj = self.ik(g, yaw, sj)
        if gj is None:
            raise MissionError(f"goal {g} unreachable by IK (yaw={yaw:.2f})")
        if self.free(sj, gj):
            return [(g, gj)]
        for pts in self._templates(s, g):
            plan = self._try_via(pts, sj, yaw)
            if plan:
                return plan
        plan = self._lattice(s, sj, g, gj, yaw, time.time() + PLAN_BUDGET_S)
        if plan:
            return plan
        raise MissionError(f"no collision-free path from {s} to {g}")

    # -------------------------------------------------------------- execution
    def go(self, plan: Plan, yaw: float, speed: float) -> None:
        speed = max(0.05, min(1.0, speed))
        for pos, j in plan:
            r = self.api.call("move_joints", j, {"speedScale": speed})
            if not self.api.ok(r):
                r = self.api.call("move_to_pose", {"position": pos, "yaw": yaw},
                                  {"mode": "joint", "speedScale": speed})
                if not self.api.ok(r):
                    raise MissionError(f"move failed [{r.get('code')}] {r.get('message')}")

    def vertical(self, target: Vec, yaw: float, speed: float) -> Optional[Vec]:
        """Short checked move (straight descent/ascent). Returns new joints or None."""
        cur = self.joints_now()
        j = self.ik(target, yaw, cur)
        if j is None or not self.free(cur, j):
            return None
        self.go([(target, j)], yaw, speed)
        return j

    def pick_yaw(self, pos: Vec, base: float, seed: Vec) -> float:
        for dy in (0.0, math.pi / 2, -math.pi / 2, math.pi):
            y = _wrap(base + dy)
            if self.ik(pos, y, seed) is not None:
                return y
        return base

    # ------------------------------------------------------------ gripper
    @staticmethod
    def holding(grip: Any, obj_id: str) -> Optional[bool]:
        """True / False when the response is clear, None when it cannot be interpreted."""
        if not isinstance(grip, (dict, list)):
            return None
        verdict: Optional[bool] = None
        for cur in _bfs(grip):
            if not isinstance(cur, dict):
                continue
            for k, v in cur.items():
                kl = str(k).lower()
                if v == obj_id and ("hold" in kl or "grasp" in kl or "held" in kl or "attach" in kl):
                    return True
                if any(t in kl for t in ("hold", "grasp", "held", "attach", "contact")):
                    if isinstance(v, bool):
                        verdict = v if verdict is None else (verdict or v)
                    elif v is None:
                        verdict = False if verdict is None else verdict
                    elif isinstance(v, str):
                        if v.lower() in ("", "none", "null", "false", "open", "released"):
                            verdict = False if verdict is None else verdict
                        else:
                            return True
        return verdict

    def grip_ok(self, close_resp: Dict[str, Any], obj_id: str) -> bool:
        code = str(close_resp.get("code", "")).upper()
        if "SLIP" in code or "FAULT" in code or not self.api.ok(close_resp):
            return False
        h = self.holding(self.api.data(self.api.call("inspect_gripper")), obj_id)
        return True if h is None else h

    # --------------------------------------------------------------- mission
    def run(self) -> None:
        env = self.api.data(self.api.call("scan_environment"))
        objects = env.get("objects") if isinstance(env, dict) else None
        obj_id = TARGET_OBJECT_ID
        if isinstance(objects, list) and objects:
            ids = [o.get("id") for o in objects if isinstance(o, dict)]
            if obj_id not in ids and ids and ids[0]:
                obj_id = str(ids[0])
        dest = _find_pos(env.get("destination") if isinstance(env, dict) else None)
        if dest is None:
            raise MissionError(f"destination not found in scan: {env}")
        self.digest_obstacles(env.get("obstacles") if isinstance(env, dict) else [])

        self.api.call("open_gripper")
        grasped = False
        pre = [0.0, 0.0, 0.0]
        for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
            obj, oyaw = self.object_pose(obj_id)
            joints = self.joints_now()
            tcp = self.tcp_now(joints)
            self.yaw = self.pick_yaw([obj[0], obj[1], obj[2] + GRASP_Z_OFFSET], oyaw, joints)
            pre = [obj[0], obj[1], obj[2] + PREGRASP_HEIGHT]
            self.go(self.plan_transit(tcp, joints, pre, self.yaw), self.yaw, FAST)
            if self.vertical([obj[0], obj[1], obj[2] + GRASP_Z_OFFSET], self.yaw, SLOW) is None:
                raise MissionError("grasp pose unreachable / unsafe")
            close = self.api.call("close_gripper")
            if not self.grip_ok(close, obj_id):
                self.api.call("open_gripper")                     # clean retry
                self.vertical(pre, self.yaw, MED)
                continue
            self.vertical(pre, self.yaw, MED)                      # lift, then re-verify
            h = self.holding(self.api.data(self.api.call("inspect_gripper")), obj_id)
            if h is False:
                self.api.call("open_gripper")
                continue
            grasped = True
            break
        if not grasped:
            raise MissionError(f"could not hold {obj_id} after {MAX_GRASP_ATTEMPTS} attempts")

        # held-object pose is exact -> cancel TCP-vs-module offset (no extra XY bias)
        joints = self.joints_now()
        tcp = self.tcp_now(joints)
        off = [0.0, 0.0, -GRASP_Z_OFFSET]
        try:
            hp, _ = self.object_pose(obj_id, reads=1)
            d = [hp[i] - tcp[i] for i in range(3)]
            if math.hypot(d[0], d[1]) < 0.03 and abs(d[2]) < 0.04:
                off = d
        except MissionError:
            pass

        rel_xy = [dest[0] - off[0], dest[1] - off[1]]
        rel_z = dest[2] + RELEASE_CLEARANCE - off[2]
        release = [rel_xy[0], rel_xy[1], rel_z]
        hover = [rel_xy[0], rel_xy[1], rel_z + RELEASE_HOVER]
        yaw = self.pick_yaw(release, self.yaw, joints)
        self.yaw = yaw
        self.go(self.plan_transit(tcp, joints, hover, yaw), yaw, FAST)
        if self.vertical(release, yaw, SLOW) is None:
            raise MissionError("release pose unreachable / unsafe")
        self.api.call("open_gripper")
        self.vertical(hover, yaw, MED)                              # retreat (best effort)
        status = self.api.data(self.api.call("get_mission_status"))
        print(f"[mission-controller] done | api_calls={self.api.calls} | status={status}")


def run_mission(client: Any) -> None:
    Controller(client).run()


if __name__ == "__main__":
    with AtlasClient() as atlas:  # type: ignore[misc]
        run_mission(atlas)
