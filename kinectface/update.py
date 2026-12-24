"""Update Kinect Face from GitHub (aw4no/kinect-face), keeping your scans, photos and Python setup.

python -m kinectface.update           check, show what's new, update
python -m kinectface.update --check   only say whether there's an update
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile

REPO = "aw4no/kinect-face"
BRANCH = "main"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# folders the update owns (files removed upstream are removed here too); everything else is left alone
MANAGED_DIRS = ("kinectface", "pykinect2", "tests", "viewer")
KEEP = {os.path.join("viewer", "face.glb")}  # your own head, copied there by build.bat
NEVER = ("scans", "snaps", "export", ".venv", ".update-backup", ".git")


def local_version():
    try:
        with open(os.path.join(ROOT, "VERSION")) as f:
            return f.read().strip()
    except OSError:
        return "0"


def _v(s):
    out = []
    for part in s.strip().split("."):
        try:
            out.append(int(part))
        except ValueError:
            out.append(0)
    return tuple(out)


def _get(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": "kinect-face-updater", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def remote_version(timeout=4):
    """The newest VERSION on GitHub. The API answers right after a release; raw.githubusercontent.com can serve
    a cached copy for a few minutes, so it's only the fallback."""
    try:
        req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/contents/VERSION?ref={BRANCH}",
                                     headers={"User-Agent": "kinect-face-updater", "Accept": "application/vnd.github.raw"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode().strip()
    except Exception:
        return _get(f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/VERSION", timeout).decode().strip()


def check(timeout=4):
    """(newer_version or None). Never raises: no internet just means no update shown."""
    try:
        rv = remote_version(timeout)
        return rv if _v(rv) > _v(local_version()) else None
    except Exception:
        return None


def check_in_background(callback):
    """Check without slowing anything down; callback(version) runs only if there is an update."""
    def run():
        v = check()
        if v:
            callback(v)
    threading.Thread(target=run, daemon=True).start()


def whats_new(changelog_text, since):
    """The changelog sections newer than `since` ('## 1.2.0 ...' headings)."""
    out, keep = [], False
    for line in changelog_text.splitlines():
        if line.startswith("## "):
            ver = line[3:].split()[0] if len(line) > 3 else "0"
            keep = _v(ver) > _v(since)
        if keep:
            out.append(line)
    return "\n".join(out).strip()


def apply(log=print):
    """Download the newest version and install it over this folder. Returns the new version or None."""
    old = local_version()
    log(f"Kinect Face {old}: downloading the newest version from github.com/{REPO} ...")
    data = _get(f"https://codeload.github.com/{REPO}/zip/refs/heads/{BRANCH}", 60)
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    top = names[0].split("/")[0] + "/"
    required = [top + "VERSION", top + "kinectface/recon.py", top + "kinectface/capture.py", top + "requirements.txt"]
    if any(r not in names for r in required) or z.testzip() is not None:
        raise RuntimeError("the download looks incomplete; nothing was changed")
    with tempfile.TemporaryDirectory() as tmp:
        z.extractall(tmp)
        src = os.path.join(tmp, top.rstrip("/"))
        new = open(os.path.join(src, "VERSION")).read().strip()
        if _v(new) <= _v(old):
            log(f"Already up to date ({old}).")
            return None
        # back up the current code so a bad update can be undone by copying it back
        backup = os.path.join(ROOT, ".update-backup", old)
        if os.path.exists(backup):
            shutil.rmtree(backup)
        os.makedirs(backup)
        for name in os.listdir(ROOT):
            if name in NEVER or name.startswith(".") or name.endswith("-log.txt"):
                continue
            p = os.path.join(ROOT, name)
            if os.path.isdir(p):
                shutil.copytree(p, os.path.join(backup, name), ignore=shutil.ignore_patterns("__pycache__", "face.glb"))
            else:
                shutil.copy2(p, backup)
        req_old = _read(os.path.join(ROOT, "requirements.txt"))
        try:
            _install(src)
        except Exception:
            # something went wrong half way (a file in use, disk full): put the old version back exactly
            _install(backup, from_backup=True)
            raise RuntimeError("couldn't replace the files; your previous version was put back")
        changes = whats_new(_read(os.path.join(src, "CHANGELOG.md")), old)
    log(f"Updated {old} -> {new}.")
    if changes:
        log("\nWhat's new:\n" + changes + "\n")
    if _read(os.path.join(ROOT, "requirements.txt")) != req_old:
        log("New Python packages are needed; installing them ...")
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-r", os.path.join(ROOT, "requirements.txt")])
    log(f"Your old version is saved in .update-backup\\{old} in case you ever need it.")
    ensure_shortcut(log)
    return new


def ensure_shortcut(log=print):
    """Windows: a "Kinect Face" shortcut on the desktop and in the Start menu (setup.bat makes it too; this
    covers people who came from a version before the app existed)."""
    if sys.platform != "win32":
        return
    pyw = os.path.join(ROOT, ".venv", "Scripts", "pythonw.exe")
    if not os.path.exists(pyw):
        return
    desk = os.path.join(os.path.expanduser("~"), "Desktop", "Kinect Face.lnk")
    if os.path.exists(desk):
        return
    ps = ("$w=New-Object -ComObject WScript.Shell; foreach($d in @([Environment]::GetFolderPath('Desktop'),"
          "[Environment]::GetFolderPath('Programs'))){$s=$w.CreateShortcut((Join-Path $d 'Kinect Face.lnk'));"
          f"$s.TargetPath='{pyw}'; $s.Arguments='-m kinectface.app'; $s.WorkingDirectory='{ROOT}';"
          f"$s.IconLocation='{os.path.join(ROOT, 'viewer', 'icon.ico')}'; $s.Description='Kinect Face'; $s.Save()}}")
    try:
        subprocess.call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log('Added a "Kinect Face" shortcut to your desktop and Start menu.')
    except OSError:
        pass


def _install(src, from_backup=False):
    """Make this folder's code match `src`, leaving scans, photos, .venv and your face.glb alone."""
    for d in MANAGED_DIRS:  # files that disappeared upstream, inside the folders the update owns
        here = os.path.join(ROOT, d)
        if not os.path.isdir(here):
            continue
        for base, _, files in os.walk(here):
            if "__pycache__" in base:
                continue
            for fn in files:
                rel = os.path.relpath(os.path.join(base, fn), ROOT)
                if rel not in KEEP and not os.path.exists(os.path.join(src, rel)):
                    os.remove(os.path.join(ROOT, rel))
    for base, dirs, files in os.walk(src):
        rel_base = os.path.relpath(base, src)
        if rel_base.split(os.sep)[0] in NEVER:
            continue
        os.makedirs(os.path.join(ROOT, rel_base), exist_ok=True)
        for fn in files:
            rel = os.path.normpath(os.path.join(rel_base, fn))
            if rel in KEEP:
                continue
            shutil.copy2(os.path.join(base, fn), os.path.join(ROOT, rel))


def _read(p):
    try:
        with open(p, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def main():
    if "--check" in sys.argv:
        v = check()
        print(f"Update available: {v} (you have {local_version()})" if v else f"Up to date ({local_version()})")
        return
    try:
        new = apply()
    except Exception as e:
        print(f"Update failed: {e}\nCheck your internet connection and try again.")
        sys.exit(1)
    if new:
        print("Done. Close this window and start the scanner again to use the new version.")


if __name__ == "__main__":
    main()
