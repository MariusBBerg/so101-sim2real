---
name: agy-neon
description: Delegate specialist tasks to Gemini 4 Neon via the Antigravity CLI (`agy`) in read-only mode. Use when inspecting robot/RL rollout videos (`.mp4`), training plots/screenshots, or robotics PDFs; auditing RL reward functions, URDF/MJCF physics, kinematics, or stubborn bugs for a cross-model second opinion; or doing creative/frontend/UI/demo/startup ideation where a different model voice helps. Do NOT use for routine coding, refactoring, or terminal work that Claude handles directly.
---

# Gemini 4 Neon Specialist Subagent (`agy`)

Invoke Google's **Gemini 4 Neon** through the local Antigravity CLI (`agy`) as a **read-only specialist advisor**. You (Claude Code) remain the primary driver and the sole writer to the workspace.

## When to Invoke

Use `agy` when one of these genuinely benefits from Neon's strengths:

1. **Visual & Video Debugging (High Value for Physical AI / SO-101)**
   - Inspecting sim or real-world rollout videos (`.mp4`), camera frames, or keyframes for reward hacking, gripper slip, joint-limit clipping, contact glitches, or frame/camera misalignment.
   - Reading TensorBoard / W&B plot screenshots (reward curves, entropy collapse, KL drift, value loss) alongside config files.
   - Extracting exact equations, hyperparameters, or implementation details from robotics/RL PDF papers.
2. **RL / Physics / Math Pre-Training Audit**
   - Second-opinion review of reward shaping, observation/action scaling, URDF/MJCF joint axes & inertia, PD gains, domain randomization ranges, or coordinate transforms before burning GPU hours.
   - Breaking deadlocks on a subtle math, control, or algorithm bug.
3. **Creative, Frontend/3D Demos & Startup Sparring**
   - UI/UX concepts, visual polish, interactive 3D/trajectory web visualizers, landing pages, naming, copy, or red-teaming product/startup strategy.
4. **Cross-Model Second Opinion (preferred over an Opus subagent)**
   - Independent review of a non-trivial plan, model, pre-registration or diff. A different model
     family has different blind spots; an Opus subagent mostly shares yours.

Skip `agy` for routine code edits, git operations, test runs, or simple questions.

## Budget: use both subscriptions

The user pays for Google Pro (Antigravity) and Anthropic Pro. Both have usage limits, and the goal is to use **both**, not to save Antigravity quota. So:

- **Offload read-heavy work** where Neon's input is large and its answer is short: long PDFs, videos, reviewing many files, broad audits. That saves Anthropic quota, because Claude only reads the summary.
- **Don't offload small questions.** Writing the prompt and reading the answer costs Claude about as much as doing it directly.
- **Implementation stays with Claude** (single writer), whatever the budget.
- Claude can't see either quota meter. If the user says one is running low, lean on the other. If `agy` fails on quota, fall back to doing it in-session and say so.

## Model Selection

Pick the tier that fits the task (quota is meant to be used, so don't under-pick):

- **`gemini-4-neon-medium`**: Creative brainstorming, naming, copy, quick UI ideas, light second opinions.
- **`gemini-4-neon-high`** *(default)*: Rollout video inspection, training plot/PDF analysis, frontend/demo design, PR/plan reviews.
- **`gemini-4-neon-xhigh`**: Pre-training RL/physics/kinematics audits, hard math/algorithms, or stubborn bugs where standard debugging failed.

## How to Invoke `agy`

Always run `agy` in **read-only plan mode** (`--mode plan`) inside its sandbox (`--sandbox`, an extra guard in case plan mode leaks), and set an explicit timeout (`--print-timeout`). Match your Bash tool timeout to be slightly higher than `--print-timeout` (e.g., 240s for `180s`, 360s for `300s`).

**Do not pass `--disable-slash-commands`.** It silently turns plan mode off (agy warns: "--mode plan has no effect while slash command expansion is disabled", tested 2026-11-19). Without it, prompts are open to slash expansion, so never start a prompt with `/`.

**Read-only test (2026-11-19):** in plan mode an edit attempt was blocked, and with `--mode accept-edits` the same edit went through (control). The block came from headless auto-deny of `write_file`, so never pass `--dangerously-skip-permissions` and never add write allow-rules to agy's `settings.json`. An answer like "no output produced ... auto-denied" means Neon tried a blocked tool: re-ask for a text-only answer.

```bash
agy \
  --model gemini-4-neon-high \
  --mode plan \
  --sandbox \
  --print-timeout 180s \
  -p "$(cat <<'EOF'
Context: <1-3 sentences on the SO-101 / RL env / goal>
Files to inspect:
- <exact path to .mp4 / .png / .pdf / .xml / .py>

Task:
<Specific, concrete question. Tell Neon what output format you want.>

Constraints:
- Read-only review; inspect ONLY the listed files unless a direct import is needed.
- Be concise and concrete (cite timestamps for videos, line numbers for code).
EOF
)"
```

### Extra Flags When Needed

- **Files outside the current repo** (e.g., eval videos in `/tmp` or a separate logs directory): add `--add-dir /path/to/dir` (repeatable).
- **Multi-turn follow-up**: add `--output-format json` on the first call to capture the conversation ID, then pass `--conversation <id>` on the follow-up.

## Prompting & Hygiene Rules

1. **Scope tightly:** List exact file paths (videos, plots, env/reward/URDF files) instead of letting `agy` crawl the entire repo — this keeps latency low and the answer focused.
2. **Never let `agy` edit files concurrently:** Always keep `--mode plan`. Apply any accepted recommendations yourself.
3. **Verify before applying:** Treat Neon's response as a specialist review. Cross-check line numbers, joint names, signs, and file details against the actual codebase before editing.
4. **Surface attribution briefly:** When summarizing Neon's findings to the user, mention what came from Neon and what you verified or chose to change.
5. **Never show held-out data.** No held-out episodes, frozen forecasts' targets, or test results while a model or choice is still open. Data Neon sees and that steers a choice becomes validation, not a clean test (CLAUDE.md, Experiments).
6. **Agreement is not verification.** Two LLMs agreeing proves nothing. Ask neutral questions (don't hand Neon your conclusion to confirm), then check its claims against code or data.
7. **Log it.** If a Neon finding changes a modelling or experiment choice, say so in the LAB_NOTES entry it affects.
8. **Files leave the machine.** Everything listed is sent to Google. Don't list secrets or `.env` files.
9. **Reasoning tier:** pick it by model name (above). `agy` also has `--effort`; how the two interact is unverified, so don't pass `--effort`.
