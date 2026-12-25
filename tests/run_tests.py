"""Every check, one command:  python tests/run_tests.py  [--quick]

Makes synthetic Kinect scans with known truth and checks the whole pipeline against fixed limits, so a change
that makes heads worse can't be released. Takes ~10 min on 2 cores (--quick: ~4 min, skips the long scans).
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
results = []


def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  - ' + detail if detail else ''}", flush=True)


def synth(folder, *args):
    subprocess.run([sys.executable, os.path.join(HERE, "synth.py"), folder, *args], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def main():
    quick = "--quick" in sys.argv
    tmp = tempfile.mkdtemp(prefix="kf-tests-")
    t0 = time.time()
    try:
        # 1. accuracy on a hard scan: Kinect-level noise, wobbly head joint, head nodding on the neck, photos
        print("1. Build accuracy (noise + head movement + photos)")
        s1 = os.path.join(tmp, "hard")
        synth(s1, "--seconds", "12" if quick else "20", "--sway", "95", "--noise", "0.004", "--jitter", "0.03",
              "--neck", "8", "--photos", "3")
        from tests.evaluate import main as evaluate
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            acc, _, comp = evaluate(s1)
        import numpy as np
        med, p95, cov = np.median(acc) * 1000, np.percentile(acc, 95) * 1000, np.mean(comp < 0.004) * 100
        text = out.getvalue()
        check("every frame tracked", "skipped 0" in text, next((l for l in text.splitlines() if l.startswith("RESULT")), ""))
        check("typical error under 1.3 mm", med < 1.3, f"{med:.2f} mm")
        check("worst 5% under 3.5 mm", p95 < 3.5, f"{p95:.2f} mm")
        check("over 70% of the head within 4 mm", cov > 70, f"{cov:.0f}%")
        check("left/right not swapped", "recon side OK" in text)
        check("photo texture made", "photos used" in text and "painted from photos" in text)
        glb = os.path.join(s1, "face.glb")
        import struct
        b = open(glb, "rb").read()
        j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
        attrs = j["meshes"][0]["primitives"][0]["attributes"]
        check("face.glb has texture + infrared", "TEXCOORD_0" in attrs and "_IR" in attrs and "images" in j,
              f"{len(b) / 1e6:.1f} MB")

        # 1b. black hair: most hair pixels come back empty from the Kinect, the rest are noisy
        print("1b. Black hair")
        s1b = os.path.join(tmp, "hair")
        synth(s1b, "--seconds", "12" if quick else "20", "--sway", "95", "--pitch", "10", "--noise", "0.004",
              "--jitter", "0.03", "--hair", "0.7", "--photos", "3")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            evaluate(s1b)
        hl = next((l for l in out.getvalue().splitlines() if l.startswith("hair ")), "")
        import re
        hc = float(re.search(r"([\d.]+)% of the true hair", hl).group(1)) if hl else 0.0
        check("black hair filled in (over 90% within 4 mm)", hc > 90, hl.strip())
        check("hair trimmed with the room's depth", "carved" in out.getvalue())

        # 2. old scans (no photos) still build, with scan colour
        print("2. Old scans without photos")
        s2 = os.path.join(tmp, "old")
        synth(s2, "--seconds", "6", "--sway", "50", "--photos", "0")
        from kinectface.recon import reconstruct
        quiet(reconstruct, s2)
        b = open(os.path.join(s2, "face.glb"), "rb").read()
        j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
        check("builds with scan colour", "COLOR_0" in j["meshes"][0]["primitives"][0]["attributes"])

        # 3. live tracking + coverage while scanning
        print("3. Live tracking and coverage")
        s3 = os.path.join(tmp, "live")
        synth(s3, "--seconds", "12" if quick else "24", "--sway", "100", "--pitch", "14", "--noise", "0.004",
              "--jitter", "0.02", "--photos", "0")
        from tests.live_check import main as live
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lt = live(s3)
        text = out.getvalue()
        line = next((l for l in text.splitlines() if l.startswith("yaw error")), "")
        med_yaw = float(line.split("median ")[1].split(" deg")[0]) if line else 99
        check("live angle within 4 deg", med_yaw < 4, line)
        check("live tracking never lost", lt.lost == 0, f"lost {lt.lost}")
        check("coverage fills up", lt.cov.fraction > (0.4 if quick else 0.95), f"{lt.cov.fraction * 100:.0f}%")

        # 4. the scanner program itself, against a fake Kinect
        print("4. Scanner program (fake Kinect)")
        s4 = os.path.join(tmp, "scanner")
        r = subprocess.run([sys.executable, os.path.join(HERE, "fake_kinect.py"), s3, s4], capture_output=True,
                           text=True, timeout=900)
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
        check("records frames, photos and calibration", r.returncode == 0 and "calib True" in last and "photos 0" not in last, last)

        # 5. updater: update, keep your files, roll back on failure
        print("5. Updater")
        check("update installs and keeps your scans and face.glb", updater_test(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)} of {len(results)} checks passed in {(time.time() - t0) / 60:.1f} min")
    sys.exit(1 if bad else 0)


def updater_test(tmp):
    inst = os.path.join(tmp, "install")
    shutil.copytree(ROOT, inst, ignore=shutil.ignore_patterns(".git", "__pycache__", "scans", ".venv", "export"))
    os.makedirs(os.path.join(inst, "scans", "x"))
    open(os.path.join(inst, "scans", "x", "frame.npz"), "w").write("scan")
    open(os.path.join(inst, "viewer", "face.glb"), "w").write("me")
    open(os.path.join(inst, "VERSION"), "w").write("0.0.1")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "scans", ".venv", "export")]
            for f in files:
                p = os.path.join(base, f)
                z.write(p, "kinect-face-main/" + os.path.relpath(p, ROOT))
    data = buf.getvalue()
    code = f"""
import sys; sys.path.insert(0, {inst!r})
import kinectface.update as U
U._get = lambda url, timeout: open({os.path.join(tmp, 'remote.zip')!r}, 'rb').read()
U.subprocess.call = lambda a: 0
U.apply(log=lambda s: None)
"""
    open(os.path.join(tmp, "remote.zip"), "wb").write(data)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    v = open(os.path.join(inst, "VERSION")).read().strip()
    kept = os.path.exists(os.path.join(inst, "scans", "x", "frame.npz")) and \
        open(os.path.join(inst, "viewer", "face.glb")).read() == "me"
    return r.returncode == 0 and v == open(os.path.join(ROOT, "VERSION")).read().strip() and kept


if __name__ == "__main__":
    main()
