"""Step 5c-A: train C920PickupHead (DINOv2-S/14 fine-tune) on Modal A10G using the same so101-gpu volume as Step 4b.

Upload dataset once:
    MODAL_PROFILE=wynzieu modal volume put so101-gpu outputs/pickup_perception_v1 pickup_perception_v1
Deploy & spawn (detached from local client):
    MODAL_PROFILE=wynzieu MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/pickup/modal_pickup_vision.py
    MODAL_PROFILE=wynzieu .venv/bin/python -m experiments.pickup.modal_pickup_vision spawn pickup_perception_v1
Fetch trained checkpoint:
    MODAL_PROFILE=wynzieu modal volume get so101-gpu pickup_vision/<run>/c920.pt policies/pickup_vision/c920.pt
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
    .add_local_file(REPO / "sim" / "pickup_vision.py", f"{REMOTE}/sim/pickup_vision.py")
    .add_local_file(REPO / "sim" / "image_augment.py", f"{REMOTE}/sim/image_augment.py")
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_file(REPO / "experiments" / "pickup" / "__init__.py", f"{REMOTE}/experiments/pickup/__init__.py")
    .add_local_file(REPO / "experiments" / "pickup" / "train_c920_vision.py", f"{REMOTE}/experiments/pickup/train_c920_vision.py")
    .add_local_file(REPO / "experiments" / "pickup" / "train_wrist_vision.py", f"{REMOTE}/experiments/pickup/train_wrist_vision.py")
)
app = modal.App("so101-pickup-vision", image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


@app.function(gpu="A10G", timeout=3 * 3600, volumes={"/vol": volume}, cpu=8, memory=16384)
def train_c920_remote(run: str, data: str):
    import os
    import sys
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCH_HOME"] = "/vol/torch_hub"
    from experiments.pickup import train_c920_vision
    out = pathlib.Path("/vol/pickup_vision") / run
    train_c920_vision.main(data_dir=pathlib.Path("/vol") / data, out_dir=out, workers=6, on_epoch=volume.commit)
    volume.commit()


@app.function(gpu="A10G", timeout=3600, volumes={"/vol": volume}, cpu=16, memory=16384)
def train_wrist_remote(run: str, data: str):
    import os
    import sys
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    from experiments.pickup import train_wrist_vision
    out = pathlib.Path("/vol/pickup_vision") / run
    train_wrist_vision.main(data_dir=pathlib.Path("/vol") / data, out_dir=out, workers=12, on_epoch=volume.commit)
    volume.commit()


@app.local_entrypoint()
def train(data: str = "pickup_perception_v1"):
    run = time.strftime("c920_%Y%m%d_%H%M%S")
    print("run", run, "data", data, flush=True)
    train_c920_remote.remote(run, data)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["spawn"]:
        run = time.strftime("c920_%Y%m%d_%H%M%S")
        call = modal.Function.from_name("so101-pickup-vision", "train_c920_remote").spawn(run, sys.argv[2])
        print("run", run, "call", call.object_id, flush=True)
    elif sys.argv[1:2] == ["spawn_wrist"]:
        run = time.strftime("wrist_%Y%m%d_%H%M%S")
        call = modal.Function.from_name("so101-pickup-vision", "train_wrist_remote").spawn(run, sys.argv[2])
        print("run", run, "call", call.object_id, flush=True)
