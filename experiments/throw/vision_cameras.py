"""Step 4b: which camera index is the C920? Read-only, no arm. Saves one frame per working index.

Run in your own terminal (macOS asks for camera permission the first time):
    .venv/bin/python -m experiments.throw.vision_cameras
Output: outputs/cameras/index<N>.jpg and the resolution per index. Put the C920's index in
config.THROW_4B_CAMERA_INDEX.
"""

import cv2

import config

INDICES = range(4)
SETTLE_FRAMES = 20     # let auto exposure / white balance settle


def grab(index, width=1920, height=1080):
    """One frame (BGR array) from camera index at the requested size, or None."""
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        frame = None
        for _ in range(SETTLE_FRAMES):
            ok, image = cap.read()
            if ok:
                frame = image
        return frame
    finally:
        cap.release()


def main():
    out = config.ROOT / "outputs" / "cameras"
    out.mkdir(parents=True, exist_ok=True)
    for index in INDICES:
        frame = grab(index)
        if frame is None:
            print(f"index {index}: no camera")
            continue
        path = out / f"index{index}.jpg"
        cv2.imwrite(str(path), frame)
        print(f"index {index}: {frame.shape[1]} x {frame.shape[0]} -> {path}")


if __name__ == "__main__":
    main()
