"""Real-arm check of the GPU pipeline: stage A's GPU-trained reach policy vs exp 9's CPU-trained
policy b, paired, on exp 9's 20 targets (LAB_NOTES "GPU port: real-arm reach check").

Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.gpu.reach_real_gpu
Everything else (safety checks, ready pose, 30 Hz loop, logging, never overwriting) is
experiments/reach_real.py, session "gpu". Logs: data/reach_real_gpu/. Remove the flour tray first.
"""

from experiments import reach_real

if __name__ == "__main__":
    reach_real.main("gpu")
