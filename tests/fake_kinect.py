"""Run the real scanner (capture.main) against a fake Kinect that plays back a synthetic scan.
python tests/fake_kinect.py <synthetic scan folder> <out folder>"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kinectface.capture as cap  # noqa: E402
from kinectface.common import DEPTH_H, DEPTH_W, list_frames, load_frame  # noqa: E402

SRC, OUT = sys.argv[1], sys.argv[2]
FX, CX, CY = -365.6, 257.3, 207.9


class FakeKinect:
    def __init__(self):
        self.paths = list_frames(SRC)
        self.i = -1
        self.floor = [0.0, 0.99, 0.1, 1.0]
        self._col = np.zeros((DEPTH_W * DEPTH_H, 2), np.float32)
        self.color = np.full((1080, 1920, 4), 90, np.uint8)
        self.ir = np.zeros((DEPTH_H, DEPTH_W), np.uint16)

    def poll(self):
        time.sleep(1 / 30)
        self.i = (self.i + 1) % len(self.paths)
        self.fr = load_frame(self.paths[self.i])
        z = np.nan_to_num(self.fr["xyz"][..., 2] * 1000).astype(np.uint16)
        self.depth = z
        self.ir = self.fr["ir"]
        return True

    def camera_points(self, depth):
        xyz = self.fr["xyz"].copy()
        p = xyz.reshape(-1, 3)
        self._col[:] = np.stack([960 - 1060 * p[:, 0] / p[:, 2], 540 - 1060 * p[:, 1] / p[:, 2]], 1)
        return xyz

    def me(self):
        return self.fr["body"], self.fr["head"]

    def depth_colors(self, depth, color):
        return self.fr["rgb"]

    def to_depth_px(self, p):
        return (CX + FX * p[0] / p[2], CY + FX * p[1] / p[2])

    def to_color_px(self, p):
        return (960 - 1060 * p[0] / p[2], 540 - 1060 * p[1] / p[2])

    def close(self):
        pass


keys = {6: ord("r")}
state = {"n": 0, "shots": []}


def fake_imshow(win, img):
    state["n"] += 1
    if state["n"] in (40, 140):
        import cv2
        cv2.imwrite(os.path.join(OUT, f"screen_{state['n']}.png"), img)


def fake_wait(ms):
    n = state["n"]
    if n == 260:
        return ord("r")  # stop by hand
    if n == 275:
        return ord("q")
    return keys.get(n, 255)


cap.Kinect = FakeKinect
cap.cv2.imshow = fake_imshow
cap.cv2.waitKey = fake_wait
cap.cv2.namedWindow = lambda *a, **k: None
cap.cv2.destroyAllWindows = lambda: None
os.makedirs(OUT, exist_ok=True)
sys.argv = ["capture", "--out", OUT]
cap.main()
scans = [d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d))]
for d in scans:
    files = os.listdir(os.path.join(OUT, d))
    print(d, "frames", sum(f.startswith("frame_") for f in files), "photos", sum(f.endswith(".jpg") for f in files),
          "calib", "calib.npz" in files, "scan.json", "scan.json" in files)
