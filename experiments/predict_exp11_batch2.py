"""Register the four policy forecasts for the fresh batch 2 acquisition session."""

import hashlib
import json
import math

import numpy as np

import config
from experiments.predict_exp11 import Forecast, RAMP_SPEED, ROOT, SAMPLE_DT, git

SOURCE = "169e3323a05cd456b9b4688b5ed0274d24b81294"
BATCH = "batch2"


def registration():
    folder = ROOT / "commands"
    paths = git("ls-tree", "-r", "--name-only", SOURCE, str(folder)).decode().splitlines()
    commands = {}
    for path in paths:
        if path.endswith(".json"):
            raw = git("show", f"{SOURCE}:{path}")
            command = json.loads(raw)
            key = f"{command['batch']}/{command['name']}"
            if path != str(folder / (key + ".json")):
                raise ValueError(path)
            commands[key] = command, hashlib.sha256(raw).hexdigest()
    order = sorted(commands, key=lambda k: (commands[k][0]["batch"], commands[k][0]["kind"] == "policy", k))
    session = [k for k in order if commands[k][0]["batch"] == BATCH]
    if session != [f"batch2/policy_{i}" for i in range(4)]:
        raise ValueError(f"Unexpected frozen session: {session}")

    # The logger homes at the first global file but only executes this session's files.
    home = np.array(commands[order[0]][0]["start"])
    gain = commands[session[0]][0]["p_gain"]
    models = {name: Forecast(name, home, gain) for name in ("v1", "v2")}
    for model in models.values():
        model.play([home], 30, 2.0)
    result = dict(source_commit=SOURCE, batch=BATCH, order=order, session_tests=session,
                  joint_ids=list(range(1, 7)), position_unit="absolute encoder counts",
                  nominal_held_counts_5_6=models["v2"].held.tolist(), files={})
    previous = home
    for key in session:
        command, digest = commands[key]
        if command["p_gain"] != gain or command["motors"] != [1, 2, 3, 4]:
            raise ValueError(f"Unexpected motors or gain: {key}")
        start = np.array(command["start"])
        rate = command["rate_hz"]
        steps = math.ceil(np.max(abs(start - previous)) / (RAMP_SPEED / rate))
        ramp = [np.rint(previous + (start - previous) * k / steps) for k in range(1, steps + 1)]
        end = len(command["goals"]) / rate + command["post_hold_s"]
        grid = np.r_[np.arange(0, end - 1e-10, SAMPLE_DT), end]
        entry = dict(command_sha256=digest, p_gain=gain, t_s=grid.round(9).tolist(),
                     primary_motors=command["motors"])
        for name, model in models.items():
            if ramp:
                model.play(ramp, rate, steps / rate)
            model.play([start], rate, command["pre_hold_s"])
            t, q = model.play(command["goals"], rate, end)
            entry[name] = np.column_stack([np.interp(grid, t, col) for col in q.T]).round(5).tolist()
        result["files"][key] = entry
        previous = np.array(command["goals"][-1])
    return result


def main():
    folder = config.ROOT / ROOT / "predictions"
    payload = (json.dumps(registration(), separators=(",", ":"), allow_nan=False) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    for name, content in [(f"{BATCH}.json", payload), (f"{BATCH}.sha256", (digest + "\n").encode())]:
        path = folder / name
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"Existing registration differs: {path}")
        else:
            with path.open("xb") as out:
                out.write(content)
    print(BATCH, digest)


if __name__ == "__main__":
    main()
