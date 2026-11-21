"""Step 4b: train the frame -> bowl (X, Y) head on Modal (A10G), same code as local (experiments/throw/vision_train.py).

Account `wynzieu`, image builder 2025.06 (LAB_NOTES), volume "so101-gpu". The rendered data is uploaded once:
    MODAL_PROFILE=wynzieu modal volume put so101-gpu outputs/vision_data_v2 vision_data_v2
Train (detached; the head and its per-epoch history are committed to the volume after every epoch):
    MODAL_PROFILE=wynzieu MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach experiments/throw/modal_vision.py::train
Fetch:
    MODAL_PROFILE=wynzieu modal volume get so101-gpu vision_4b/<run>/head.pt policies/vision_4b/head.pt
"""

import pathlib
import time

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.15.0", "numpy==2.2.6", "opencv-python-headless")
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_file(REPO / "sim" / "__init__.py", f"{REMOTE}/sim/__init__.py")
    .add_local_file(REPO / "sim" / "vision_model.py", f"{REMOTE}/sim/vision_model.py")
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_file(REPO / "experiments" / "throw" / "__init__.py", f"{REMOTE}/experiments/throw/__init__.py")
    .add_local_file(REPO / "experiments" / "throw" / "vision_train.py", f"{REMOTE}/experiments/throw/vision_train.py")
)
app = modal.App("so101-vision", image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


@app.function(gpu="A10G", timeout=3 * 3600, volumes={"/vol": volume}, cpu=8, memory=16384)
def train_remote(run: str, data: str):
    import os
    import sys
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCH_HOME"] = "/vol/torch_hub"            # DINOv2 weights downloaded once, kept on the volume
    from experiments.throw import vision_train
    out = pathlib.Path("/vol/vision_4b") / run
    vision_train.main(data_dir=pathlib.Path("/vol") / data, out_dir=out, workers=6, on_epoch=volume.commit)
    volume.commit()


@app.local_entrypoint()
def train(data: str = "vision_data_v2"):
    run = time.strftime("vision_%Y%m%d_%H%M%S")
    print("run", run, "data", data, flush=True)
    train_remote.remote(run, data)


# Robust launch (2026-11-21: a `modal run --detach` job was cancelled when the local client lost its connection):
# deploy the app, then spawn the job; a spawned call on a deployed app does not depend on the local client.
#     MODAL_PROFILE=wynzieu MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/throw/modal_vision.py
#     MODAL_PROFILE=wynzieu python -m experiments.throw.modal_vision spawn vision_data_v2
if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["spawn"]:
        run = time.strftime("vision_%Y%m%d_%H%M%S")
        call = modal.Function.from_name("so101-vision", "train_remote").spawn(run, sys.argv[2])
        print("run", run, "call", call.object_id, flush=True)
