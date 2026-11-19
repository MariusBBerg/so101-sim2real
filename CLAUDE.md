# Working in this repo

SO-101 follower + leader arm, sim-first robotics (thesis and roadmap: `STRATEGY.md`).
Several Claude sessions may work here at the same time, on master. These rules apply to all.

## Docs: what goes where

| File | Holds |
| --- | --- |
| `STRATEGY.md` | Long term: thesis, roadmap with status, open questions, decision log. Not project details. |
| `plans/<project>.md` | The active project's design and open choices. Mark it DONE when the project ends. |
| `LAB_NOTES.md` | Experiment log, **newest entry at the top**. Prediction and decision rule first, result after. |
| `notes/` | Pre-registrations and model notes too long for LAB_NOTES. |
| `README.md` | How to run things; results table; which script belongs to which experiment. |

## Hardware safety (non-negotiable)

- **Claude never moves the arm.** Claude writes the script; the user runs it in their own terminal.
  Read-only bus access (positions, torque flags, settings) is fine.
- **Writing a goal position switches torque on**, even when it was off. A read-only tool must
  never write goal registers.
- Every script that moves the arm: checks readiness (`so101.session.check_ready`), screens every
  commanded pose and the path to it for table clearance (`sim/clearance.py`, 5 cm) before torque
  on, asks for Enter before torque on and **asks the user to hold the arm before torque off**,
  restores the original servo settings in a `finally`, and never overwrites a data log.
- Give the user exact pose targets in counts with a tolerance, one step at a time.

## Experiments

- **Pre-register:** prediction, decision rule with a noise margin, and the fit/held-out split go
  in LAB_NOTES **before** the data exists. Freeze forecasts by file + sha256 where possible.
- Data that has steered a modelling choice is validation, not a clean test. Say so.
- Report wrong predictions and own bugs openly, in the entry they affect.
- Don't push the user to write predictions; offer it at most as optional.
- Raw real-arm data goes in `data/` (tracked, never edited). Plots go in `outputs/` (ignored).

## Code layout

- `so101/`: hardware. `servo_bus.py` (driver, register addresses, `signed`), `session.py` (session
  building blocks: `check_ready`, `ask`, `check_sequence`, `ramp`, `write_goals`, `play`), teleop,
  read-only tools.
- `sim/`: simulation library. `arm.py` (model path, joint names, counts <-> angles, calibrated
  ranges, inertia), `servo_v2.py` (current servo model), `clearance.py`, envs.
- `experiments/`: one script per experiment step. **New projects get their own subfolder**
  (`experiments/<project>/`, run with `python -m experiments.<project>.<script>`). The flat files
  are stage 1–3 history: LAB_NOTES refers to their paths, so don't move or rename them.
- **Library code (`sim/`, `so101/`) never imports from `experiments/`.** If an experiment
  script grows something reusable, move it into the library (unchanged), re-export it from the
  old place, and verify that old results reproduce exactly.
- Settings live in `config.py`, not CLI arguments. Simple, explicit code over abstractions.
- Tests: `.venv/bin/python -m pytest -q`. Install: see README.

## Delegation

- **Rarely**, a hard, self-contained engineering problem (e.g. servo model v2, the kinematic
  calibration) can be handed to **GPT 6.2 Astra** (the "model agent" of stage 3). Default: do the
  work in this session. Suggest Astra only when the problem is both hard and well bounded.
- Claude cannot reach Astra: **the user sends the prompt** and pastes back its answer. So write
  one standalone prompt to copy: goal, files it may create, files it must not touch, the
  pre-registration / held-out rules, and "never move the arm". Review its commits before
  anything depends on them.
- **Second opinions: Gemini 4 Neon via `agy`** (skill `agy-neon`), not an Opus subagent. A
  different model gives a fresher view and makes different mistakes. Claude may call it directly,
  read-only, for: reviews of a plan, a model or a diff; reward/env audits before a costly GPU
  run; rollout videos (Claude can't watch `.mp4`). Never for implementation. Never show it
  held-out data. Agreement is not verification: check against code or data, and note
  Neon-informed choices in the LAB_NOTES entry they affect.
- **Budget:** the user has capped Google and Anthropic subscriptions and wants both used. Offload
  read-heavy work to Neon (big input, short answer: videos, PDFs, many-file reviews); don't
  offload small questions, where the prompt costs as much as the answer.

## Git with several sessions

- Commit only your own files: `git add <paths>`, never `git add -A` or `git add .`.
- Run `git status` before editing shared files (`LAB_NOTES.md`, `config.py`, `README.md`) and add
  only your own section.
- Never rewrite history or force-push. Commit messages have no AI attribution or Co-Authored-By.
