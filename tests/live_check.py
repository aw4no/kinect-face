"""Feed a synthetic scan to the live tracker as if it were live; compare its angle with the truth and show
how coverage fills. python tests/live_check.py <scan folder>"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kinectface.common import fit_projection, list_frames, load_frame  # noqa: E402
from kinectface.live import LiveTracker  # noqa: E402


def main(folder):
    paths = list_frames(folder)
    truth = {d["i"]: d for d in json.load(open(os.path.join(folder, "truth.json")))}
    f0 = load_frame(paths[0])
    lt = LiveTracker(fit_projection(f0["xyz"]))
    errs, t0, done_at = [], time.time(), None
    for k, p in enumerate(paths):
        fr = load_frame(p)
        ok = lt.step(fr["xyz"], fr["rgb"], fr["body"], fr["head"], 1.0, 1 / 15)
        if ok and lt.cov.view is not None:
            tr = truth[k]
            # the scan turns the person; seen from the head, the Kinect goes the opposite way
            errs.append((abs(abs(lt.cov.view[0]) - abs(tr["yaw"])), lt.cov.view[0], tr["yaw"], lt.cov.view[1], tr["pitch"]))
        if done_at is None and lt.cov.fraction >= 1.0:
            done_at = k
        if k % 40 == 0:
            print(f"frame {k:3d}: coverage {lt.cov.fraction * 100:3.0f}%  view yaw {lt.cov.view[0] if lt.cov.view else 0:6.1f} "
                  f"(true {truth[k]['yaw']:6.1f})  pitch {lt.cov.view[1] if lt.cov.view else 0:5.1f} (true {truth[k]['pitch']:5.1f})"
                  f"  | {lt.cov.advice()}")
    e = np.array(errs)
    yaw_err = np.abs(np.abs(e[:, 1]) - np.abs(e[:, 2]))
    pitch_corr = np.corrcoef(e[:, 3], e[:, 4])[0, 1]
    print(f"\ntracked {lt.frames}/{len(paths)} frames, lost {lt.lost}, {(time.time() - t0) / len(paths) * 1000:.0f} ms/frame here")
    print(f"yaw error median {np.median(yaw_err):.1f} deg, 95% {np.percentile(yaw_err, 95):.1f} deg; "
          f"pitch follows the truth with correlation {pitch_corr:+.2f} (sign tells which way is 'top')")
    print(f"coverage {lt.cov.fraction * 100:.0f}%, complete at frame {done_at}")
    return lt


if __name__ == "__main__":
    main(sys.argv[1])
