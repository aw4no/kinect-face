"""Step-by-step check of everything the scanner needs. Writes check-log.txt next to scan.bat."""
import os
import platform
import struct
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
LOG = os.path.join(ROOT, "check-log.txt")
lines = []


def say(ok, text):
    mark = "OK  " if ok else "FAIL"
    line = f"[{mark}] {text}"
    print(line, flush=True)
    lines.append(line)


def step(name, fn):
    try:
        info = fn()
        say(True, f"{name}{': ' + str(info) if info else ''}")
        return True
    except BaseException as e:  # noqa: BLE001
        say(False, f"{name}: {type(e).__name__}: {e}")
        lines.append(traceback.format_exc())
        print(traceback.format_exc(), flush=True)
        return False


def main():
    print("Kinect Face check\n")
    step("Python", lambda: f"{platform.python_version()} {struct.calcsize('P') * 8}-bit on {platform.platform()}")
    if struct.calcsize("P") * 8 != 64:
        say(False, "Python must be 64-bit")
    for mod in ("numpy", "cv2", "comtypes", "open3d", "trimesh"):
        step(f"import {mod}", lambda m=mod: getattr(__import__(m), "__version__", "ok"))
    sdk = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "Kinect20.dll")
    step("Kinect SDK 2.0 runtime (Kinect20.dll)", lambda: sdk if os.path.exists(sdk) else (_ for _ in ()).throw(FileNotFoundError(sdk)))
    if not step("import pykinect2", lambda: __import__("pykinect2.PyKinectRuntime") and "ok"):
        finish()
        return
    from pykinect2 import PyKinectRuntime, PyKinectV2
    rt = None

    def open_sensor():
        nonlocal rt
        rt = PyKinectRuntime.PyKinectRuntime(PyKinectV2.FrameSourceTypes_Color | PyKinectV2.FrameSourceTypes_Depth | PyKinectV2.FrameSourceTypes_Infrared
            | PyKinectV2.FrameSourceTypes_Body | PyKinectV2.FrameSourceTypes_BodyIndex)
        return "opened"

    if not step("open the Kinect", open_sensor):
        finish()
        return

    def frames():
        t0 = time.time()
        got_d = got_c = got_i = 0
        while time.time() - t0 < 12 and (got_d < 5 or got_c < 5 or got_i < 5):
            if rt.has_new_infrared_frame():
                rt.get_last_infrared_frame()
                got_i += 1
            if rt.has_new_depth_frame():
                rt.get_last_depth_frame()
                got_d += 1
            if rt.has_new_color_frame():
                rt.get_last_color_frame()
                got_c += 1
            time.sleep(0.005)
        if got_d == 0:
            raise RuntimeError("no depth frames in 12 s - check the adapter light, try another USB 3 port, "
                               "and close Kinect Studio / other Kinect apps")
        if got_c == 0 or got_i == 0:
            raise RuntimeError(f"depth works but colour={got_c} infrared={got_i} frames - USB bandwidth? try another port")
        return f"{got_d} depth + {got_i} infrared + {got_c} colour frames in {time.time() - t0:.1f} s"

    step("receive frames", frames)

    def mapper():
        import numpy as np
        from kinectface.capture import Kinect
        k = Kinect.__new__(Kinect)
        k.V2, k.rt, k.mapper = PyKinectV2, rt, rt._mapper
        k._cam = np.zeros((512 * 424, 3), np.float32)
        d = rt.get_last_depth_frame().astype(np.uint16).reshape(424, 512)
        xyz = k.camera_points(d)
        n = int(np.isfinite(xyz[..., 2]).sum())
        return f"{n} pixels with depth, nearest {np.nanmin(xyz[..., 2]):.2f} m"

    step("coordinate mapper", mapper)

    def body():
        print("     (sit in front of the Kinect for this one)", flush=True)
        t0 = time.time()
        while time.time() - t0 < 10:
            if rt.has_new_body_frame():
                bf = rt.get_last_body_frame()
                for b in (bf.bodies if bf is not None and bf.bodies is not None else []):
                    if b.is_tracked:
                        j = b.joints[PyKinectV2.JointType_Head]
                        return f"head found at {j.Position.z:.2f} m"
            time.sleep(0.02)
        raise RuntimeError("no body tracked in 10 s - sit 0.8-1.5 m away with your shoulders in view "
                           "(scanning still works without it, using a fallback)")

    step("body tracking", body)
    rt.close()
    finish()


def finish():
    with open(LOG, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved {LOG} - send this file if something says FAIL.")


if __name__ == "__main__":
    main()
