"""Step 7: train C920ObjectHead (DINOv2-S/14) on Modal A10G (~8-10 min vs ~5.5 hr on Mac MPS).

Upload dataset once:
    MODAL_PROFILE=wynzi2 modal volume put so101-gpu outputs/multi_obj_perception multi_obj_perception
Deploy & run:
    MODAL_PROFILE=wynzi2 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/multi_obj/modal_c920_obj.py
    MP=/opt/homebrew/opt/python@3.11/bin/python3.11
    MODAL_PROFILE=wynzi2 $MP -m experiments.multi_obj.modal_c920_obj spawn
Fetch trained checkpoint:
    MODAL_PROFILE=wynzi2 modal volume get so101-gpu multi_obj_vision/<run>/c920_obj.pt policies/multi_object_vision/c920_obj.pt
"""

import pathlib
import sys
import time

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
APP = "so101-multi-obj-vision"
GPU = ["A10G", "L4"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.15.0", "numpy==2.2.6", "opencv-python-headless")
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_dir(REPO / "sim", f"{REMOTE}/sim", ignore=["**/__pycache__"])
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_dir(REPO / "experiments" / "multi_obj", f"{REMOTE}/experiments/multi_obj", ignore=["**/__pycache__"])
)
app = modal.App(APP, image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


@app.function(gpu=GPU, timeout=2 * 3600, volumes={"/vol": volume}, cpu=8, memory=16384)
def train_c920_remote(run: str, data: str = "multi_obj_perception"):
    import json
    import os

    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCH_HOME"] = "/vol/torch_hub"
    from experiments.multi_obj import train_c920_obj

    out_dir = pathlib.Path("/vol/multi_obj_vision") / run
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "c920_obj.pt"
    history = train_c920_obj.train(
        data_dir=pathlib.Path("/vol") / data,
        checkpoint=ckpt,
        epochs=train_c920_obj.EPOCHS,
        batch_size=train_c920_obj.BATCH_SIZE,
        device="cuda",
        workers=6,
        on_epoch=volume.commit,
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    volume.commit()
    return {"run": run, "last": history[-1]}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "spawn"
    data = sys.argv[2] if len(sys.argv) > 2 else "multi_obj_perception"
    run = time.strftime("c920_obj_%Y%m%d_%H%M%S")
    fn = modal.Function.from_name(APP, "train_c920_remote")
    if cmd == "spawn":
        call = fn.spawn(run, data)
        print(f"spawned {run} (data={data}): call {call.object_id}", flush=True)
    elif cmd == "run":
        res = fn.remote(run, data)
        print(res, flush=True)
    else:
        raise SystemExit(f"unknown command: {cmd}")
