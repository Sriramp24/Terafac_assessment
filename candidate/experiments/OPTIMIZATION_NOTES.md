# Level 2 — Optimization Notes

Baseline saved BEFORE any change: `candidate/experiments/baseline_metrics.json` (6 scenarios, 2 runs each, startSeed 100).
Controller snapshots: `mission_controller_level1_before.py` -> `mission_controller_h1_speed.py` -> `mission_controller_h2_final.py` (all in `candidate/experiments/`).

## Diagnosis
Level 1 was built for safety, not speed. Reading `mission_controller.py` and `packages/robot-model/index.js`:
- `FAST, MED, SLOW = 0.75, 0.6, 0.4` — every move ran below the legal maximum speedScale of 1.0 (limit confirmed in `robot-model` timing and `simulation-engine/index.js:552-561, 705-712`; the old "0.80 cap" in REC-02/REC-05 is false).
- Each move costs a fixed 0.15 s and each gripper action 0.35 s, so command count matters as much as motion speed.
- A final "retreat" move after `openGripper()` was marked best-effort and not needed for mission success.

## H1 — Raise cruise speeds to the legal maximum
Change: `FAST, MED = 1.0, 1.0`; `SLOW` kept at 0.4 for the final descents to the module and onto Station B.
Hypothesis: same collision-checked joint path, only shorter motion time; path, joint travel and command count unchanged.

| | avgTime | avgJoint | avgPath | avgCmds |
|---|---|---|---|---|
| Baseline | 8.2889 s | 9.8206 rad | 2.1904 m | 11.83 |
| After H1 | 7.5630 s | 9.8206 rad | 2.1903 m | 11.83 |

Result: -8.76% time, nothing else changed, 12/12 pass, 0 collisions. Confirmed.

## H2 — Remove the retreat move after release
Change: replaced the final `self.vertical(hover, ...)` with `pass`.
Hypothesis: saves one command (0.15 s + motion) per scenario.

| | avgTime | avgJoint | avgPath | avgCmds |
|---|---|---|---|---|
| After H1 | 7.5630 s | 9.8206 rad | 2.1903 m | 11.83 |
| After H1+H2 | 6.9737 s | 9.3380 rad | 2.0500 m | 10.83 |

Result: every scenario dropped exactly one command. 12/12 pass, 0 collisions. Confirmed.

## Total vs. saved baseline
avgTime 8.2889 -> 6.9737 s (-15.87%), avgJoint 9.8206 -> 9.3380 rad (-4.91%), avgPath 2.1904 -> 2.0500 m (-6.41%), avgCmds 11.83 -> 10.83 (-8.45%).

| Scenario | Time before -> after | Cmds before -> after |
|---|---|---|
| baseline | 6.5578 -> 5.3870 s | 9 -> 8 |
| obstacle_barrier | 8.1133 -> 6.7744 s | 11 -> 10 |
| obstacle_pillar_shifted | 7.1653 -> 5.9685 s | 10 -> 9 |
| obstacle_inner_block | 7.8803 -> 6.5663 s | 11 -> 10 |
| efficiency_corridor | 9.5204 -> 8.1055 s | 14 -> 13 |
| soak_test_fault | 10.4965 -> 9.0404 s | 16 -> 15 |

## Trade-offs accepted
- Clearance: `minObservedClearance` measured with seed 42 (seed 77 for soak) after the change is identical to Level 1 in all six scenarios: 0.0018, 0.0018, 0.0012, 0, 0, 0.0006 m. No margin was lost, but the margins were already tight (0 to 1.8 mm), so a future change that shortens vertical hovers should be re-measured.
- Speed: moves at 1.0 stay inside the legal limit; final descents stay at 0.4 so contact-adjacent motion is not rushed.
- Retreat removed: the arm stays low over Station B after release. In this simulator the next planner starts from the current pose and collision-checks its path; on a real cell a retreat before the next cycle would be wise.

## Not tried
Shrinking PREGRASP_HEIGHT / RELEASE_HOVER (0.14 m): would cut joint travel but risks clearance on efficiency_corridor and obstacle_inner_block.
