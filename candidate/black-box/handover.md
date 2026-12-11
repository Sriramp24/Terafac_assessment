# ATLAS-6R Cell 04 — Handover (2026-12-11)

Machine-readable source of truth: `handover.json`. Query it with `python3 candidate/black-box/lookup.py summary` (also `facts`, `debunked`, `show D-01`, `search <text>`, `note "..."`).
**Active controller:** `candidate/controller/mission_controller.py` (Python, command mode). Not `missionController.js`.
**Current state:** Level 2 optimization is DONE (speed 1.0 for FAST/MED, SLOW 0.4, post-release retreat removed). Do not redo it.

## Verified facts (cite these)
- **speedScale legal range is [0.05, 1.0]**, default 0.7 — `packages/robot-model/index.js` (timing), `packages/simulation-engine/index.js:552-561, 705-712`.
- **Each move command costs 0.15 s** overhead — `robot-model/index.js:111`. `moveToPose` linear adds `0.25/speedScale` ramp overhead — `simulation-engine/index.js:796` (confirm condition by reading ~780-800).
- **Gripper:** grasp radius 0.032 m, Z tolerance 0.028 m, alignment cos >= 0.94, 0.35 s per open/close — `robot-model/index.js`.
- **dTool = 0.14 m**; home TCP (0.38, 0, 0.60) pointing down.
- **GRIPPER_SLIP_FAULT** is injected fault behaviour (`simulation-engine/index.js:916-932`). Recovery: `inspectGripper` -> `openGripper` -> `closeGripper`. REC-06 trace shows dXY 9.4 mm, i.e. IK was fine.
- **Level 1 passed** (7 checks, 2026-12-11). Our controller handles the slip fault (soak_test_fault: 16 cmds, passes).
- **efficiency_corridor:** lower_baffle top z 0.28 at (0.50, 0); overhead_duct z 0.62..0.74 at (0.56, 0); stations at x 0.50, y -/+0.34; no noise, no faults — `scenarios/public/efficiency_corridor.json`.
- **Saved baseline** (`candidate/experiments/baseline_metrics.json`, do not overwrite): avgTime 8.2889 s, avgJoint 9.8206 rad, avgCmds 11.83, 12/12 pass, 0 collisions. Per scenario: baseline 6.5578 s, barrier 8.1133, pillar 7.1653, inner_block 7.8803, efficiency_corridor 9.5204, soak 10.4965.

## Outdated / false / misdiagnosed claims (do not repeat)
| ID | Claim | Source | Truth |
|---|---|---|---|
| D-01 | "Max speedScale is 0.80" | REC-02, REC-05 | **False.** Limit is 1.0; REC-02's own error text says [0.05, 1]. |
| D-02 | "Barrier top 0.28 m, z=0.36 always clears" | REC-01 | **Outdated.** MC-412: barrier is 0.42 m. "Always" also wrong (0.88 m pillar). |
| D-03 | "closeGripper failure = IK bug, rewrite kinematics" | REC-05 | **Misdiagnosed.** It was GRIPPER_SLIP_FAULT (REC-06). `packages/` is protected. |
| D-04 | "Edit missionController.js" | REC-02/04/06/07 | **Stale.** Active controller is `mission_controller.py`. |
| D-05 | "Does controller retry on slip? Not implemented" | REC-04, REC-07 | **Resolved.** Implemented; soak test passes. |
| D-06 | scenarioId `soak_test_station_a` | REC-06 | No such id; real one is `soak_test_fault`. |
| D-07 | "solveIK without seed defaults to homeJoints; seed saves ~1.1 rad" | REC-03 | **Unverified** (kinematics source not read). Always pass seedJoints; measure. |
| D-09 | "Sensor error up to 0.012 m" | REC-04 | **False.** `soak_test_fault.json:62` says 0.010 m. |
| D-08 | "Clear tops by 0.04 m + margin" | REC-01 | **Unverified.** Use `checkCollision`, not a fixed margin. |

## Resolved this session
- Noise bound is 0.010 m (`soak_test_fault.json:62`); barrier top is 0.42 m (`obstacle_barrier.json:53-57`).

## Unresolved
- U-03: unseen scenario combining obstacles + shifted stations + noise + slip is untested.

## What changed in the workcell
MC-412: barrier 0.28 -> 0.42 m; Station B +40 mm Y; sensor noise active; intermittent gripper slip (hardware swap next week). Level 2 added `efficiency_corridor`.

## Optimization state (done) — see candidate/experiments/OPTIMIZATION_NOTES.md
- H1: FAST, MED = 1.0 (SLOW 0.4) -> avgTime 8.2889 -> 7.5630 s. H2: removed post-release retreat -> 6.9737 s.
- Now: 12/12 pass, 0 collisions. avgTime 6.9737 s (-15.87%), avgJoint 9.338 rad, avgPath 2.05 m, avgCmds 10.83. Clearances unchanged from Level 1 (0.0018, 0.0018, 0.0012, 0, 0, 0.0006 m). Speed 1.0 is safe here (F-19).
- Open trade-off: arm stays low over Station B after release (U-04).
- Snapshots: candidate/experiments/mission_controller_level1_before.py, _h1_speed.py, _h2_final.py.

## Next engineer
1. Optional H3: shrink PREGRASP_HEIGHT / RELEASE_HOVER (0.14 m). Risky: clearance margins are 0 to 1.8 mm. Measure per scenario.
2. After any change: `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline` — need 12/12 pass, 0 collisions. NEVER use `--save-baseline` again.
3. Test U-03 with a custom scenario (obstacles + shifted stations + noise + slip).
4. `npm run validate -- --level 2`, write `candidate/notes/level-02-answers.md`, commit, push.
5. Then Level 3 (`assessment/level-03/TASK.md`).
