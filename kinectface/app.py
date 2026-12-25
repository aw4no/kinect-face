"""Kinect Face: the app. Your scans in one window, with New scan, Build, View and Export for website.

Started by the "Kinect Face" shortcut (pythonw -m kinectface.app). Only uses Python's own libraries, so it opens
instantly; the heavy work runs in the scanner and build programs it starts.
"""
import http.server
import json
import os
import queue
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kinectface import update  # noqa: E402

SCANS = os.path.join(ROOT, "scans")
EXPORT = os.path.join(ROOT, "export")
BG, PANEL, LINE, INK, DIM, RED = "#000000", "#0b0b0b", "#262626", "#ededed", "#8c8c8c", "#ff2e4d"
WIN = sys.platform == "win32"


def console_python():
    """python.exe next to pythonw.exe (so the scanner gets a console for its messages)."""
    exe = sys.executable
    if exe.lower().endswith("pythonw.exe"):
        cand = exe[:-len("pythonw.exe")] + "python.exe"
        if os.path.exists(cand):
            return cand
    return exe


def open_path(p):
    if WIN:
        os.startfile(p)  # noqa: S606 - opening the user's own folder
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------- scans on disk
def scan_info(folder):
    files = os.listdir(folder)
    meta = {}
    try:
        meta = json.load(open(os.path.join(folder, "scan.json")))
    except (OSError, ValueError):
        pass
    frames = sum(f.startswith("frame_") and f.endswith(".npz") for f in files)
    photos = sum(f.startswith("color_") and f.endswith(".jpg") for f in files)
    glb = os.path.join(folder, "face.glb")
    cov = meta.get("coverage")
    name = os.path.basename(folder)
    m = re.match(r"(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$", name)
    when = f"{m.group(3)}/{m.group(2)}/{m.group(1)} {m.group(4)}:{m.group(5)}" if m else name
    return dict(name=name, folder=folder, when=when, frames=frames, photos=photos,
                coverage=f"{cov * 100:.0f}%" if isinstance(cov, (int, float)) else "-",
                complete=bool(meta.get("complete")), built=os.path.exists(glb),
                size=f"{os.path.getsize(glb) / 1e6:.1f} MB" if os.path.exists(glb) else "")


def list_scans():
    if not os.path.isdir(SCANS):
        return []
    out = []
    for d in sorted(os.listdir(SCANS), reverse=True):
        p = os.path.join(SCANS, d)
        if os.path.isdir(p):
            try:
                out.append(scan_info(p))
            except OSError:
                pass
    return out


# ---------------------------------------------------------------- local web server for the viewer
class _Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always show the newest build
        super().end_headers()


_server = None


def server_port():
    global _server
    if _server is None:
        class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
        _server = S(("127.0.0.1", 0), _Quiet)
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    return _server.server_address[1]


# ---------------------------------------------------------------- export for a website
EXAMPLE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>My head</title>
<style>
  body{margin:0;background:#000;color:#ededed;font-family:system-ui,sans-serif}
  .hero{height:100vh;position:relative}
  kinect-face{position:absolute;inset:0}
  .spacer{height:100vh;display:grid;place-items:center;color:#8c8c8c}
</style>
<!-- three.js, loaded from a CDN; kinect-face.js needs these two lines -->
<script type="importmap">
{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
            "three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}
</script>
<script type="module" src="kinect-face.js"></script>
</head>
<body>
  <section class="hero">
    <!-- your face in colour; the mouse opens an infrared lens; scrolling breaks it into points -->
    <kinect-face src="face.glb" scatter="scroll"></kinect-face>
  </section>
  <div class="spacer">scroll</div>
</body>
</html>
"""

HOWTO = """Your head for a website
=======================

face.glb        your head (3D, photo texture + infrared layer)
kinect-face.js  the <kinect-face> web component (the viewer)
index.html      a working example: open it through a web server (not by double-clicking)

On your site:
1. Copy face.glb and kinect-face.js next to your page.
2. In <head>, add the import map and the script line from index.html.
3. Put <kinect-face src="face.glb"></kinect-face> where the head goes, and give it a size with CSS.

Options (attributes): mode="hover|points|wire|colour", scatter="0..1" or "scroll",
follow="window|element", lens="0.17". Events: "load", "error".
"""


def export_scan(info):
    out = os.path.join(EXPORT, info["name"])
    os.makedirs(out, exist_ok=True)
    shutil.copy2(os.path.join(info["folder"], "face.glb"), os.path.join(out, "face.glb"))
    shutil.copy2(os.path.join(ROOT, "viewer", "kinect-face.js"), os.path.join(out, "kinect-face.js"))
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(EXAMPLE)
    with open(os.path.join(out, "HOW-TO-USE.txt"), "w", encoding="utf-8") as f:
        f.write(HOWTO)
    return out


# ---------------------------------------------------------------- the window
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Kinect Face {update.local_version()}")
        self.configure(bg=BG)
        self.geometry("980x640")
        self.minsize(820, 520)
        self.msgs = queue.Queue()
        self.job = None  # the running build, if any
        self._style()
        self._build_ui()
        self.refresh()
        self.after(100, self._pump)
        update.check_in_background(lambda v: self.msgs.put(("update", v)))
        self.after(4000, self._watch)

    # -- look
    def _style(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=INK, fieldbackground=PANEL, bordercolor=LINE,
                     font=("Segoe UI", 10) if WIN else ("DejaVu Sans", 10))
        st.configure("Treeview", background=PANEL, foreground=INK, fieldbackground=PANEL, rowheight=30, borderwidth=0)
        st.map("Treeview", background=[("selected", INK)], foreground=[("selected", "#000")])
        st.configure("Treeview.Heading", background=BG, foreground=DIM, relief="flat", borderwidth=0)
        st.map("Treeview.Heading", background=[("active", BG)])
        st.configure("TButton", background=PANEL, foreground=INK, bordercolor=LINE, padding=(14, 8), relief="flat")
        st.map("TButton", background=[("active", "#1b1b1b"), ("disabled", BG)], foreground=[("disabled", "#444")])
        st.configure("Primary.TButton", background=INK, foreground="#000")
        st.map("Primary.TButton", background=[("active", "#ffffff"), ("disabled", "#333")])
        st.configure("Red.TButton", background=RED, foreground="#fff")
        st.map("Red.TButton", background=[("active", "#ff5a72")])
        st.configure("Horizontal.TProgressbar", background=RED, troughcolor=PANEL, bordercolor=BG, lightcolor=RED,
                     darkcolor=RED)

    def _build_ui(self):
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=20, pady=(16, 6))
        tk.Label(head, text="KINECT FACE", bg=BG, fg=INK, font=("Segoe UI Black" if WIN else "DejaVu Sans", 20, "bold")).pack(side="left")
        tk.Label(head, text=f"  {update.local_version()}", bg=BG, fg=DIM).pack(side="left", pady=(8, 0))
        self.update_btn = ttk.Button(head, text="Update", style="Red.TButton", command=self.do_update)
        self.update_lbl = tk.Label(head, text="", bg=BG, fg=RED)
        ttk.Button(head, text="Check setup", command=self.do_check).pack(side="right")

        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=20, pady=6)
        ttk.Button(bar, text="●  New scan", style="Primary.TButton", command=self.do_scan).pack(side="left")
        self.b_build = ttk.Button(bar, text="Build", command=self.do_build)
        self.b_view = ttk.Button(bar, text="View", command=self.do_view)
        self.b_export = ttk.Button(bar, text="Export for website", command=self.do_export)
        self.b_folder = ttk.Button(bar, text="Open folder", command=self.do_folder)
        self.b_delete = ttk.Button(bar, text="Delete", command=self.do_delete)
        for b in (self.b_build, self.b_view, self.b_export, self.b_folder):
            b.pack(side="left", padx=(8, 0))
        self.b_delete.pack(side="right")

        mid = tk.Frame(self, bg=BG)
        mid.pack(fill="both", expand=True, padx=20, pady=6)
        cols = ("when", "coverage", "frames", "photos", "model")
        self.tree = ttk.Treeview(mid, columns=cols, show="headings", selectmode="browse")
        for c, label, w in (("when", "Scan", 200), ("coverage", "Head covered", 120), ("frames", "Frames", 90),
                            ("photos", "Photos", 90), ("model", "3D head", 200)):
            self.tree.heading(c, text=label, anchor="w")
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._buttons())
        self.tree.bind("<Double-1>", lambda e: self.do_view() if self._sel() and self._sel()["built"] else self.do_build())
        self.empty = tk.Label(mid, text="No scans yet.\nPlug in the Kinect and press New scan.", bg=PANEL, fg=DIM,
                              font=("Segoe UI" if WIN else "DejaVu Sans", 12), justify="center")

        low = tk.Frame(self, bg=BG)
        low.pack(fill="x", padx=20, pady=(4, 16))
        self.status = tk.Label(low, text="", bg=BG, fg=DIM, anchor="w")
        self.status.pack(fill="x")
        self.prog = ttk.Progressbar(low, mode="determinate", maximum=100)
        self.log = tk.Text(low, height=7, bg=PANEL, fg=INK, insertbackground=INK, relief="flat", wrap="word",
                           font=("Consolas" if WIN else "DejaVu Sans Mono", 9), highlightthickness=0)
        self.log.pack(fill="x", pady=(6, 0))
        self.log.configure(state="disabled")

    # -- helpers
    def say(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _sel(self):
        s = self.tree.selection()
        return self.infos.get(s[0]) if s else None

    def _buttons(self):
        i = self._sel()
        busy = self.job is not None
        self.b_build.configure(state="normal" if i and not busy else "disabled",
                               text="Build again" if i and i["built"] else "Build")
        for b in (self.b_view, self.b_export):
            b.configure(state="normal" if i and i["built"] and not busy else "disabled")
        for b in (self.b_folder, self.b_delete):
            b.configure(state="normal" if i and not busy else "disabled")

    def refresh(self, select=None):
        keep = select or (self.tree.selection()[0] if self.tree.selection() else None)
        self.tree.delete(*self.tree.get_children())
        self.infos = {}
        scans = list_scans()
        for s in scans:
            model = f"ready  {s['size']}" if s["built"] else "not built yet"
            cov = s["coverage"] + ("  complete" if s["complete"] else "")
            self.tree.insert("", "end", iid=s["name"], values=(s["when"], cov, s["frames"], s["photos"], model))
            self.infos[s["name"]] = s
        if scans:
            self.empty.place_forget()
            pick = keep if keep in self.infos else scans[0]["name"]
            self.tree.selection_set(pick)
            self.tree.see(pick)
        else:
            self.empty.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.6, relheight=0.4)
        self._snapshot = self._fingerprint()
        self._buttons()

    def _fingerprint(self):
        try:
            return tuple(sorted((d, len(os.listdir(os.path.join(SCANS, d)))) for d in os.listdir(SCANS)))
        except OSError:
            return ()

    def _watch(self):  # new scan saved by the scanner window? show it
        if self.job is None and self._fingerprint() != self._snapshot:
            self.refresh()
        self.after(3000, self._watch)

    def _pump(self):
        try:
            while True:
                kind, val = self.msgs.get_nowait()
                if kind == "log":
                    self.say(val)
                elif kind == "progress":
                    self.prog["value"] = val[0]
                    self.status.configure(text=val[1], fg=INK)
                elif kind == "done":
                    self._job_done(*val)
                elif kind == "update":
                    self.update_lbl.configure(text=f"Version {val} is available  ")
                    self.update_lbl.pack(side="right")
                    self.update_btn.pack(side="right", padx=(0, 8))
        except queue.Empty:
            pass
        self.after(100, self._pump)

    def _run(self, args, title, on_done=None, progress=False):
        """Run a program, stream its output into the log (and a progress bar)."""
        if self.job is not None:
            return
        self.say(f"\n— {title}")
        self.status.configure(text=title + " ...", fg=INK)
        if progress:
            self.prog["value"] = 0
            self.prog.pack(fill="x", pady=(4, 0), before=self.log)
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=flags)
        self.job = (proc, on_done)
        self._buttons()

        def reader():
            buf = b""
            while True:
                ch = proc.stdout.read(1)
                if not ch:
                    break
                if ch in (b"\r", b"\n"):
                    line = buf.decode("utf-8", "replace").strip()
                    buf = b""
                    if not line:
                        continue
                    m = re.search(r"frame (\d+)/(\d+)", line)
                    if m and progress:
                        a, b = int(m.group(1)), int(m.group(2))
                        self.msgs.put(("progress", (80 * a / max(1, b), f"Lining up frames: {a} of {b}")))
                        continue
                    if progress and "Texture" in line:
                        self.msgs.put(("progress", (92, "Painting the photos onto your head ...")))
                    self.msgs.put(("log", line))
                else:
                    buf += ch
            proc.wait()
            self.msgs.put(("done", (proc.returncode, title)))
        threading.Thread(target=reader, daemon=True).start()

    def _job_done(self, code, title):
        proc, on_done = self.job
        self.job = None
        self.prog.pack_forget()
        ok = code == 0
        self.status.configure(text=f"{title}: {'done' if ok else 'failed - see the messages below'}",
                              fg=INK if ok else RED)
        self.refresh()
        if on_done:
            on_done(ok)

    # -- actions
    def do_scan(self):
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen([console_python(), "-m", "kinectface.capture"], cwd=ROOT, creationflags=flags)
        self.say("\n— Scanner opened in its own window. Wait for READY, press R, and turn slowly until the map "
                 "is all white. Your scan shows up here when it's saved.")

    def do_build(self):
        i = self._sel()
        if not i:
            return
        self._run([console_python(), "-m", "kinectface.recon", i["folder"]], f"Building {i['when']}",
                  on_done=lambda ok: ok and self.do_view(i), progress=True)

    def do_view(self, i=None):
        # the scan that was just built, else the selected one, else the newest built one
        i = i or self._sel() or next((s_ for s_ in list_scans() if s_.get("built")), None)
        if not i or not os.path.exists(os.path.join(i["folder"], "face.glb")):
            return
        port = server_port()
        # the model's own address changes with every build, so the browser can never show an older copy
        v = int(os.path.getmtime(os.path.join(i["folder"], "face.glb")))
        webbrowser.open(f"http://127.0.0.1:{port}/viewer/index.html?src=/scans/{i['name']}/face.glb%3Fv%3D{v}"
                        f"&t={int(time.time())}")
        self.say(f"Opened {i['when']} in your browser. Hover the face; scroll to scatter.")

    def do_export(self):
        i = self._sel()
        if not i or not i["built"]:
            return
        out = export_scan(i)
        self.say(f"Exported to {out}: face.glb, kinect-face.js, an example page and HOW-TO-USE.txt.")
        open_path(out)

    def do_folder(self):
        i = self._sel()
        if i:
            open_path(i["folder"])

    def do_delete(self):
        i = self._sel()
        if not i:
            return
        if messagebox.askyesno("Delete scan", f"Delete the scan from {i['when']}?\n\n"
                               f"{i['frames']} frames and {i['photos']} photos will be gone for good.", icon="warning"):
            shutil.rmtree(i["folder"], ignore_errors=True)
            self.say(f"Deleted the scan from {i['when']}.")
            self.refresh()

    def do_check(self):
        self._run([console_python(), "-m", "kinectface.check"], "Checking your setup")

    def do_update(self):
        def after(ok):
            if ok:
                messagebox.showinfo("Updated", "Kinect Face was updated. It will restart now.")
                subprocess.Popen([sys.executable, "-m", "kinectface.app"], cwd=ROOT)
                self.destroy()
        self.update_btn.pack_forget()
        self.update_lbl.pack_forget()
        self._run([console_python(), "-m", "kinectface.update"], "Updating", on_done=after)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
