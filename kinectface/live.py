"""Live head tracking and coverage while scanning, so recording stops when your head is fully covered.

LiveTracker runs on its own thread and always works on the newest frame (it skips frames when it's busy, the
recording itself never does). It uses the same two-step tracking as build.bat, just coarser: head + shoulders
follow the turn, then the head alone is lined up (so tilting your head counts, not only turning the chair).

Coverage keeps a map of your head's surface directions: yaw (front 0, ears +-90) x pitch (chin -35, top +65).
A spot counts as covered when a sharp, steady photo has seen it within 55 degrees of head-on.
"""
import threading
import time

import numpy as np
import open3d as o3d

from kinectface.common import Grid, head_box, head_centre, person_mask, track_region
from kinectface.recon import CHECK_FIT, Levels, QuietStderr, angle_deg, frame_cloud, register

# the map: 10-degree cells
YAWS = np.arange(-105, 106, 10)        # columns, centres
PITCHES = np.arange(-35, 66, 10)       # rows, centres (positive = top of the head)
NEED_YAW, NEED_PITCH = 95, (-35, 55)   # what a full scan needs: ear to ear, under the chin to just below the crown
SEEN_COS = np.cos(np.radians(55))      # a view covers surface facing within 55 deg of it
NEED_HITS = 2                          # good views per cell


def sph(yaw, pitch):
    """Direction (head frame: x right, y down, z away from the Kinect at the start) for yaw/pitch in degrees.
    yaw 0 / pitch 0 = facing the Kinect, pitch > 0 = looking at the top of the head."""
    y, p = np.radians(yaw), np.radians(pitch)
    return np.stack([np.sin(y) * np.cos(p), -np.sin(p), -np.cos(y) * np.cos(p)], -1)


class Coverage:
    def __init__(self):
        Y, P = np.meshgrid(YAWS, PITCHES)
        self.dirs = sph(Y, P)                                      # (rows, cols, 3) surface directions
        self.need = (np.abs(Y) <= NEED_YAW) & (P >= NEED_PITCH[0]) & (P <= NEED_PITCH[1])
        self.hits = np.zeros(Y.shape, np.int32)
        self.view = None                                           # current (yaw, pitch) of the Kinect

    def add(self, view_dir, good):
        d = view_dir / (np.linalg.norm(view_dir) + 1e-9)
        yaw = np.degrees(np.arctan2(d[0], -d[2]))
        pitch = np.degrees(np.arcsin(np.clip(-d[1], -1, 1)))
        self.view = (yaw, pitch)
        if good:
            self.hits += ((self.dirs @ d) > SEEN_COS).astype(np.int32)

    @property
    def done(self):
        return (self.hits >= NEED_HITS) & self.need

    @property
    def fraction(self):
        return float(self.done.sum() / max(1, self.need.sum()))

    def advice(self):
        """One plain instruction towards the biggest missing part, relative to where the Kinect looks now."""
        missing = self.need & ~self.done
        if not missing.any():
            return "Scan complete"
        if self.view is None:
            return "Hold still..."
        Y, P = np.meshgrid(YAWS, PITCHES)
        vy, vp = self.view
        # nearest missing spot the Kinect can't see yet
        dist = np.hypot((Y - vy), 1.5 * (P - vp))
        dist[~missing] = 1e9
        r, c = np.unravel_index(np.argmin(dist), dist.shape)
        ty, tp = Y[r, c], P[r, c]
        if tp > vp + 35:
            return "Tilt your head DOWN a little (shows the top of your head)"
        if tp < vp - 45:
            return "Lift your chin a little (shows under your chin)"
        if abs(ty - vy) < 20:
            return "Hold that angle a moment..."
        return ("Turn a little this way, then pause" if (ty - vy) * self.turn_sign() >= 0
                else "Turn back the other way, pausing as you go")

    def turn_sign(self):
        return getattr(self, "_turn", 1.0)

    def note_turn(self, dyaw):
        if abs(dyaw) > 0.3:
            self._turn = 1.0 if dyaw > 0 else -1.0


class LiveTracker(threading.Thread):
    """Feed it frames with push(); read .cov, .ok, .lost from the UI thread."""

    def __init__(self, proj):
        super().__init__(daemon=True)
        self.grid = Grid(proj)
        self.cov = Coverage()
        self.latest = None
        self.lock = threading.Lock()
        self.stop_flag = False
        self.ok = False
        self.lost = 0
        self.frames = 0
        self.sharp_ref = None
        self.fps = 0.0
        self.T = self.Th = np.eye(4)
        self.vel = np.eye(4)
        self.model = self.head_model = None
        self.head0 = None
        self.vol_t = self._vol(0.006)
        self.vol_h = self._vol(0.004)
        self.n = 0
        self.last_yaw = None
        self.speed = 0.0

    @staticmethod
    def _vol(vs):
        c = o3d.core
        return o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (c.float32, c.float32, c.float32),
                                             ((1), (1), (3)), vs, 8, 20000)

    def push(self, xyz, rgb, body, joint, sharp):
        with self.lock:
            self.latest = (xyz, rgb, body, joint, sharp, time.time())

    def stop(self):
        self.stop_flag = True

    def _fuse(self, vol, pts, cols, pose):
        c = o3d.core
        g = self.grid
        K = c.Tensor([[g.f, 0, g.cx], [0, g.f, g.cy], [0, 0, 1]], c.float64)
        depth, img = g.render(pts, cols)
        di = o3d.t.geometry.Image(c.Tensor(depth))
        ext = c.Tensor(np.linalg.inv(pose), c.float64)
        b = vol.compute_unique_block_coordinates(di, K, ext, 1000.0, 3.0, trunc_voxel_multiplier=4.0)
        vol.integrate(b, di, o3d.t.geometry.Image(c.Tensor(np.ascontiguousarray(img))), K, K, ext, 1000.0, 3.0,
                      trunc_voxel_multiplier=4.0)

    def step(self, xyz, rgb, body, joint, sharp, dt):
        """One frame. Returns True if it was tracked."""
        person = person_mask(xyz, body)
        centre = head_centre(xyz, person, joint)
        m = track_region(xyz, person, centre)
        if m.sum() < 2000:
            self.ok = False
            return False
        pts = self.grid.to_o(xyz[m])
        cols = rgb[m]
        hm = head_box(xyz[m], centre)
        skull = hm & ((xyz[m][:, 1] - centre[1]) > -0.11)
        if skull.sum() < 400:
            self.ok = False
            return False
        src = Levels(frame_cloud(pts, cols, 0.004))
        hsrc = Levels(frame_cloud(pts[skull], cols[skull], 0.003))
        if self.model is None:
            T, fit = np.eye(4), 1.0
            self.head0 = self.grid.to_o(centre[None])[0]
        else:
            with QuietStderr():
                T, fit, _ = register(src, self.model, self.T @ self.vel,
                                     scales=((0.012, 0.024, 15), (0.006, 0.012, 10)))
                if fit < CHECK_FIT:
                    T2, fit2, _ = register(src, self.model, self.T, scales=((0.02, 0.04, 30), (0.006, 0.012, 10)))
                    if fit2 > fit:
                        T, fit = T2, fit2
            if fit < CHECK_FIT or angle_deg(np.linalg.inv(self.T) @ T) > 20:
                self.ok = False
                self.lost += 1
                self.vel = np.eye(4)
                return False
        Th = T @ (np.linalg.inv(self.T) @ self.Th) if self.model is not None else np.eye(4)
        if self.head_model is not None:
            with QuietStderr():
                Th2, hfit, _ = register(hsrc, self.head_model, Th, scales=((0.006, 0.012, 12), (0.004, 0.008, 8)),
                                        lam=0.9)
            if hfit >= 0.6 and angle_deg(np.linalg.inv(Th) @ Th2) < 15:
                Th = Th2
        speed = angle_deg(np.linalg.inv(self.Th) @ Th) / max(dt, 1e-3) if self.model is not None else 0.0
        self.speed = 0.6 * self.speed + 0.4 * speed  # smoothed, deg/s; the scanner shows it and takes photos by it
        self.vel = np.linalg.inv(self.T) @ T
        self.T, self.Th = T, Th
        self._fuse(self.vol_t, pts, cols, T)
        self._fuse(self.vol_h, pts[hm], cols[hm], Th)
        self.n += 1
        if self.model is None or self.n % 6 == 0:
            self.model = Levels(self.vol_t.extract_point_cloud(weight_threshold=0.5).to_legacy())
        if self.head_model is None or self.n % 4 == 0:
            self.head_model = Levels(self.vol_h.extract_point_cloud(weight_threshold=0.5).to_legacy())
        # where is the Kinect, seen from the head? (camera = origin of this frame -> world -> head frame)
        cam_w = Th[:3, 3]
        view = cam_w - self.head0  # in the world frame = the head's frame at the start
        # a view counts when the photo is sharp and you weren't moving fast
        if self.sharp_ref is None:
            self.sharp_ref = sharp
        self.sharp_ref = max(self.sharp_ref * 0.995, sharp)
        good = (sharp >= 0.45 * self.sharp_ref) and speed < 18.0  # (was 25: still smeared the photos)
        self.cov.add(view, good)
        if self.cov.view is not None:
            if self.last_yaw is not None:
                self.cov.note_turn(self.cov.view[0] - self.last_yaw)
            self.last_yaw = self.cov.view[0]
        self.ok = True
        self.frames += 1
        return True

    def run(self):
        last_t = None
        while not self.stop_flag:
            with self.lock:
                item, self.latest = self.latest, None
            if item is None:
                time.sleep(0.003)
                continue
            xyz, rgb, body, joint, sharp, t = item
            t0 = time.time()
            try:
                self.step(xyz, rgb, body, joint, sharp, (t - last_t) if last_t else 1 / 15)
            except Exception:
                self.ok = False
            last_t = t
            self.fps = 0.8 * self.fps + 0.2 / max(time.time() - t0, 1e-3)
