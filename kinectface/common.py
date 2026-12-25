"""Shared helpers: frame files, head segmentation and reprojection.

A recorded frame is one .npz file holding
  xyz_mm  int16 (424, 512, 3)  Kinect camera-space point per depth pixel, millimetres, 0 = no data
  rgb     uint8 (424, 512, 3)  colour of that point (from the 1080p camera, mapped to depth pixels)
  t       float                seconds since the recording started

Kinect camera space: metres, Y up, Z pointing away from the sensor (towards you).
"""
import json
import os

import numpy as np

DEPTH_W, DEPTH_H = 512, 424


# ---------------------------------------------------------------- frame files
def save_frame(path, xyz_m, t, rgb=None, ir=None, body=None, head=None, depth=None):
    """xyz in metres (NaN = no data); rgb uint8 (H,W,3) optional; ir uint16 (H,W) optional."""
    xyz = np.nan_to_num(xyz_m, nan=0.0, posinf=0.0, neginf=0.0)
    xyz_mm = np.clip(np.round(xyz * 1000.0), -32000, 32000).astype(np.int16)
    extra = {}
    if rgb is not None:
        extra["rgb"] = rgb.astype(np.uint8)
    if ir is not None:
        ir = ir.astype(np.uint16).copy()
        ir[xyz_mm[..., 2] == 0] = 0  # only keep IR where we kept points: much smaller files
        extra["ir"] = ir
    if body is not None:
        extra["body"] = body.astype(bool)
    if head is not None:
        extra["head"] = np.asarray(head, np.float32)
    if depth is not None:  # the whole raw depth image (mm), background too: where the Kinect saw past you
        extra["depth"] = np.asarray(depth, np.uint16)
    np.savez_compressed(path, xyz_mm=xyz_mm, t=np.float64(t), **extra)


def load_frame(path):
    """dict with xyz (metres, NaN = none), rgb (uint8 or None), ir (uint16 or None), t."""
    with np.load(path) as f:
        xyz = f["xyz_mm"].astype(np.float32) / 1000.0
        out = dict(xyz=xyz, t=float(f["t"]),
                   rgb=f["rgb"] if "rgb" in f.files else None,
                   ir=f["ir"] if "ir" in f.files else None,
                   body=f["body"] if "body" in f.files else None,
                   head=f["head"].astype(np.float64) if "head" in f.files else None,
                   depth=f["depth"] if "depth" in f.files else None)
    xyz[xyz[..., 2] == 0] = np.nan
    return out


def ir_scale(ir_values):
    """One brightness scale for a whole recording (per-frame scaling would flicker and confuse tracking)."""
    v = ir_values[ir_values > 0]
    return float(np.percentile(v, 99)) if v.size else 20000.0


def ir_to_grey(ir, scale):
    """Kinect IR (uint16) -> grey RGB like Kinect Studio: gamma lifts the dark parts."""
    g = np.clip(ir.astype(np.float32) / scale, 0, 1) ** 0.6
    g = (g * 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=-1)


def list_frames(folder):
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.startswith("frame_") and n.endswith(".npz"))


def write_meta(folder, meta):
    with open(os.path.join(folder, "scan.json"), "w") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------- cleaning depth
def drop_edge_pixels(xyz, gap=0.012):
    """Remove "flying pixels": at a sudden depth change (outline, ear rims, sides of the nose) a time-of-flight
    camera mixes the front and back surface and reports a depth in between, floating in the air. A real edge
    pixel matches one side or the other, so only pixels clearly away from both neighbouring surfaces are dropped."""
    import cv2
    z = xyz[..., 2]
    ok = np.isfinite(z)
    zf = np.where(ok, z, 0).astype(np.float32)
    zb = np.where(ok, z, 9.0).astype(np.float32)
    k3 = np.ones((3, 3), np.uint8)
    zmax = cv2.dilate(zf, k3)
    zmin = cv2.erode(zb, k3)
    flying = ok & ((z - zmin) > gap) & ((zmax - z) > gap)
    out = xyz.copy()
    out[flying] = np.nan
    return out


# ---------------------------------------------------------------- finding you (and your head)
def person_mask(xyz, body=None):
    """Pixels that are you. Uses the Kinect's own body mask when there is one; otherwise the biggest
    near-ish blob after cutting the depth image at depth jumps (so a desk or chair in front doesn't win)."""
    z = xyz[..., 2]
    valid = np.isfinite(z) & (z > 0.4) & (z < 3.0)
    if body is not None and (body & valid).sum() > 1500:
        return body & valid
    if valid.sum() < 1500:
        return np.zeros(z.shape, bool)
    import cv2
    near = np.percentile(z[valid], 1)
    m = valid & (z < near + 1.0)
    zz = np.where(valid, z, 10.0).astype(np.float32)
    jump = np.zeros_like(m)
    jump[:, 1:] |= np.abs(np.diff(zz, axis=1)) > 0.04
    jump[1:, :] |= np.abs(np.diff(zz, axis=0)) > 0.04
    m &= ~jump
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    if n <= 1:
        return m
    best, score = 0, -1.0
    h = z.shape[0]
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA]
        if area < 1500:
            continue
        top = stats[k, cv2.CC_STAT_TOP]
        zk = np.median(z[lab == k])
        if zk > 2.2:
            continue  # the room
        # a person reaches up into the image (head on top); desks, armrests and knees sit low
        sc = area * np.exp(-top / (0.25 * h))
        if sc > score:
            best, score = k, sc
    return lab == best if best else m


def head_centre(xyz, person, joint=None):
    """Centre of the head in Kinect space. The Kinect's head joint when tracked, else the top of you."""
    if joint is not None and np.all(np.isfinite(joint)) and joint[2] > 0.3:
        return np.asarray(joint, np.float64)
    if person.sum() < 300:
        return None
    p = xyz[person]
    top = np.percentile(p[:, 1], 99.7)
    up = p[p[:, 1] > top - 0.12]
    # we only see the near side of the head, so its centre is ~7 cm further away than that surface
    return np.array([np.median(up[:, 0]), top - 0.11, np.median(up[:, 2]) + 0.07])


def head_box(pts, centre, below=0.24, above=0.17, half=0.16, depth=0.18):
    """Points inside a box around the head: the head plus a bit of neck (Kinect space, y up)."""
    d = pts - centre
    return (np.abs(d[:, 0]) < half) & (d[:, 1] > -below) & (d[:, 1] < above) & (np.abs(d[:, 2]) < depth)


def track_region(xyz, person, centre):
    """Head + shoulders: what tracking follows (the chair turns them together, and shoulders stop a round
    head from sliding)."""
    if centre is None:
        return np.zeros(person.shape, bool)
    d = xyz - centre
    with np.errstate(invalid="ignore"):
        return person & (d[..., 1] > -0.45) & (d[..., 1] < 0.20) & (np.abs(d[..., 0]) < 0.36) & (np.abs(d[..., 2]) < 0.38)


def head_mask(xyz, body=None, joint=None):
    """Head + shoulders region for previews and recording (kept for older callers)."""
    person = person_mask(xyz, body)
    return track_region(xyz, person, head_centre(xyz, person, joint))


# ---------------------------------------------------------------- projection
def fit_projection(xyz):
    """Fit u = cx + fx*X/Z and v = cy + fy*Y/Z from one frame's camera-space points.

    The Kinect's own mapper already removed lens distortion, so this linear fit only decides
    the pixel grid we re-project onto. Signs tell us how the axes are oriented.
    """
    z = xyz[..., 2]
    v_idx, u_idx = np.nonzero(np.isfinite(z) & (z > 0.3))
    if len(u_idx) < 1000:
        return dict(fx=-366.0, fy=-366.0, cx=256.0, cy=212.0)  # Kinect v2 typical values
    sel = np.random.default_rng(0).choice(len(u_idx), min(20000, len(u_idx)), replace=False)
    u = u_idx[sel].astype(np.float64)
    v = v_idx[sel].astype(np.float64)
    p = xyz[v_idx[sel], u_idx[sel]].astype(np.float64)
    a = p[:, 0] / p[:, 2]
    b = p[:, 1] / p[:, 2]
    fx, cx = np.polyfit(a, u, 1)
    fy, cy = np.polyfit(b, v, 1)
    return dict(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy))


class Grid:
    """Pinhole grid in 'o-frame' (x right, y down, z forward, as Open3D expects).

    o = D @ kinect, with D = diag(sign fx, sign fy, 1). D is its own inverse.
    """

    def __init__(self, proj, w=DEPTH_W, h=DEPTH_H):
        self.w, self.h = w, h
        self.sx = 1.0 if proj["fx"] >= 0 else -1.0
        self.sy = 1.0 if proj["fy"] >= 0 else -1.0
        self.f = float((abs(proj["fx"]) + abs(proj["fy"])) / 2)
        self.cx, self.cy = proj["cx"], proj["cy"]
        self.D = np.diag([self.sx, self.sy, 1.0])

    def to_o(self, pts_kinect):
        return pts_kinect * np.array([self.sx, self.sy, 1.0], dtype=pts_kinect.dtype)

    def render(self, pts_o, cols):
        """Z-buffer points into a depth image (uint16 mm) and colour image on this grid."""
        depth = np.zeros((self.h, self.w), np.uint16)
        color = np.zeros((self.h, self.w, 3), np.uint8)
        z = pts_o[:, 2]
        ok = z > 0.1
        p, c, z = pts_o[ok], cols[ok], z[ok]
        u = np.round(self.cx + self.f * p[:, 0] / z).astype(np.int64)
        v = np.round(self.cy + self.f * p[:, 1] / z).astype(np.int64)
        inside = (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        u, v, z, c = u[inside], v[inside], z[inside], c[inside]
        order = np.argsort(-z)  # far first, so near points overwrite them
        u, v, z, c = u[order], v[order], z[order], c[order]
        depth[v, u] = np.clip(np.round(z * 1000), 1, 65535).astype(np.uint16)
        color[v, u] = c
        return depth, color
