"""Step 6 wrist.pt v3: fine-tune the frozen wrist.pt (v2) on v1 + the bright-backdrop data (LAB_NOTES Step 6 wrist v3
pre-registration). Output policies/pickup_vision/wrist_v3.pt (+ wrist_v3_last.pt); wrist.pt is never written.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.train_wrist_v3
"""

import config
from experiments.pickup import train_wrist_vision

V2 = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
V3_DATA = config.ROOT / "outputs" / "pickup_perception_v3"
EPOCHS = 10
LR = 5e-4

if __name__ == "__main__":
    train_wrist_vision.main(extra_data_dirs=(V3_DATA,), init=V2, epochs=EPOCHS, lr=LR, out_name="wrist_v3.pt")
