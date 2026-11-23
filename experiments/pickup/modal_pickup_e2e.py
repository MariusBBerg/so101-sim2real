"""Step 5c-B: train the end-to-end GRU student on Modal A10G (experiments/pickup/train_e2e.py), volume so101-gpu.

Upload a round's episodes (once per round):
    MODAL_PROFILE=wynzieu modal volume put so101-gpu outputs/pickup_e2e/round0 pickup_e2e/round0
Train (detached; rounds aggregated 0..R, init = the previous round's student on the volume, or none = wrist.pt):
    MODAL_PROFILE=wynzieu modal run --detach experiments/pickup/modal_pickup_e2e.py --run student_r0 --rounds 0 --epochs 40
    MODAL_PROFILE=wynzieu modal run --detach experiments/pickup/modal_pickup_e2e.py --run student_r1 --rounds 0,1 \
        --init student_r0 --epochs 25
Fetch:
    MODAL_PROFILE=wynzieu modal volume get so101-gpu pickup_e2e_runs/student_r0/student.pt policies/pickup_e2e/student_r0.pt
"""

import pathlib

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy==2.2.6", "opencv-python-headless")
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_file(REPO / "sim" / "__init__.py", f"{REMOTE}/sim/__init__.py")
    .add_local_file(REPO / "sim" / "vision_model.py", f"{REMOTE}/sim/vision_model.py")
    .add_local_file(REPO / "sim" / "pickup_vision.py", f"{REMOTE}/sim/pickup_vision.py")
    .add_local_file(REPO / "sim" / "pickup_e2e.py", f"{REMOTE}/sim/pickup_e2e.py")
    .add_local_file(REPO / "sim" / "image_augment.py", f"{REMOTE}/sim/image_augment.py")
    .add_local_file(REPO / "policies" / "pickup_vision" / "wrist.pt", f"{REMOTE}/policies/pickup_vision/wrist.pt")
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_file(REPO / "experiments" / "pickup" / "__init__.py", f"{REMOTE}/experiments/pickup/__init__.py")
    .add_local_file(REPO / "experiments" / "pickup" / "train_e2e.py", f"{REMOTE}/experiments/pickup/train_e2e.py")
)
app = modal.App("so101-pickup-e2e", image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


@app.function(gpu="A10G", timeout=4 * 3600, volumes={"/vol": volume}, cpu=16, memory=32768)
def train_remote(run: str, rounds: str, init: str, epochs: int, seed: int):
    import os
    import sys
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    from experiments.pickup import train_e2e
    runs = pathlib.Path("/vol/pickup_e2e_runs")
    init_path = runs / init / "student.pt" if init else None
    train_e2e.main(data_dir=pathlib.Path("/vol/pickup_e2e"), rounds=tuple(int(r) for r in rounds.split(",")),
                   out_path=runs / run / "student.pt", init=init_path, epochs=epochs, workers=14,
                   on_epoch=volume.commit, seed=seed if seed >= 0 else None)
    volume.commit()


@app.local_entrypoint()
def main(run: str, rounds: str = "0", init: str = "", epochs: int = 40, seed: int = -1):
    print("run", run, "rounds", rounds, "init", init or "wrist.pt", "epochs", epochs, "seed", seed, flush=True)
    train_remote.remote(run, rounds, init, epochs, seed)
