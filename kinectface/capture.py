"""Kinect v2 capture: live preview, record a head spin, or snap one face photo with depth.

Keys in the preview window
  R      start / stop recording a spin (saved to scans/<time>/)
  S      snap: front photo + matching depth map (saved to snaps/<time>/)
  Q/Esc  quit
"""
import argparse
import json
import ctypes
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from kinectface.common import (DEPTH_H, DEPTH_W, head_box, head_centre, person_mask, save_frame,  # noqa: E402
                               track_region, write_meta)

WHITE = (255, 255, 255)  # BGR, Intent colours: black, white, red
RED = (77, 46, 255)
COLOR_W, COLOR_H = 1920, 1080


class Kinect:
    def __init__(self):
        try:
            from pykinect2 import PyKinectRuntime, PyKinectV2
        except Exception as e:  # pragma: no cover - Windows only
            sys.exit(f"Could not load the Kinect library ({e}).\n"
                     "Is the Kinect for Windows SDK 2.0 installed, and are you on 64-bit Windows?")
        self.V2 = PyKinectV2
        # depth (shape) + infrared (the white look) + colour (your normal face)
        # + body tracking: which pixels are you, and where your head is (so a desk or your shoulders can't fool it)
        self.rt = PyKinectRuntime.PyKinectRuntime(
            PyKinectV2.FrameSourceTypes_Color | PyKinectV2.FrameSourceTypes_Depth | PyKinectV2.FrameSourceTypes_Infrared
            | PyKinectV2.FrameSourceTypes_Body | PyKinectV2.FrameSourceTypes_BodyIndex)
        self.mapper = self.rt._mapper
        n = DEPTH_W * DEPTH_H
        self._cam = np.zeros((n, 3), np.float32)
        self._col = np.zeros((n, 2), np.float32)
        self._d2c = np.zeros((COLOR_W * COLOR_H, 2), np.float32)
        self.depth = None
        self.color = None
        self.ir = None
        self.body_index = None
        self.bodies = None
        self.floor = None

    def poll(self):
        got = False
        if self.rt.has_new_body_index_frame():
            self.body_index = self.rt.get_last_body_index_frame().reshape(DEPTH_H, DEPTH_W)
        if self.rt.has_new_body_frame():
            bf = self.rt.get_last_body_frame()
            if bf is not None and bf.bodies is not None:
                self.bodies = bf.bodies
                fc = bf.floor_clip_plane
                if fc is not None and (fc.x or fc.y or fc.z):
                    self.floor = [float(fc.x), float(fc.y), float(fc.z), float(fc.w)]
        if self.rt.has_new_color_frame():
            self.color = self.rt.get_last_color_frame().reshape(COLOR_H, COLOR_W, 4)
            # the colour camera drops from 30 to 15 photos a second when the room is too dark (it doubles the
            # exposure), and then every photo of a turning head is smeared: track its rate to warn about it
            now = time.time()
            if getattr(self, "_ct", None) is not None:
                self.color_fps = 0.9 * getattr(self, "color_fps", 30.0) + 0.1 / max(now - self._ct, 1e-3)
            self._ct = now
            self.color_n = getattr(self, "color_n", 0) + 1
        if self.rt.has_new_infrared_frame():
            self.ir = self.rt.get_last_infrared_frame().astype(np.uint16).reshape(DEPTH_H, DEPTH_W)
        if self.rt.has_new_depth_frame():
            self.depth = self.rt.get_last_depth_frame().astype(np.uint16).reshape(DEPTH_H, DEPTH_W)
            got = True
        return got and self.color is not None and self.ir is not None

    def me(self):
        """(body mask, head joint) of the person filling most of the view, or (None, None)."""
        if self.body_index is None:
            return None, None
        ids, counts = np.unique(self.body_index[self.body_index < 6], return_counts=True)
        if len(ids) == 0:
            return None, None
        i = int(ids[np.argmax(counts)])
        mask = self.body_index == i
        head = None
        if self.bodies is not None and i < len(self.bodies) and self.bodies[i].is_tracked:
            j = self.bodies[i].joints[self.V2.JointType_Head]
            if j.TrackingState != self.V2.TrackingState_NotTracked:
                head = np.array([j.Position.x, j.Position.y, j.Position.z], np.float64)
        return mask, head

    def to_depth_px(self, p):
        q = self.mapper.MapCameraPointToDepthSpace(self.V2._CameraSpacePoint(*map(float, p)))
        return (q.x, q.y) if np.isfinite(q.x) and np.isfinite(q.y) else None

    def to_color_px(self, p):
        q = self.mapper.MapCameraPointToColorSpace(self.V2._CameraSpacePoint(*map(float, p)))
        return (q.x, q.y) if np.isfinite(q.x) and np.isfinite(q.y) else None

    def _dptr(self, depth):
        d = np.ascontiguousarray(depth, dtype=np.uint16)
        return d, d.ctypes.data_as(ctypes.POINTER(ctypes.c_ushort))

    def camera_points(self, depth):
        """(424,512,3) metres in Kinect camera space, NaN where there is no depth."""
        d, ptr = self._dptr(depth)
        n = d.size
        self.mapper.MapDepthFrameToCameraSpace(
            n, ptr, n, self._cam.ctypes.data_as(ctypes.POINTER(self.V2._CameraSpacePoint)))
        xyz = self._cam.reshape(DEPTH_H, DEPTH_W, 3).copy()
        xyz[~np.isfinite(xyz).all(-1) | (d == 0)] = np.nan
        return xyz

    def depth_colors(self, depth, color_bgra):
        """Colour (RGB) of each depth pixel, sampled from the 1080p camera."""
        d, ptr = self._dptr(depth)
        n = d.size
        self.mapper.MapDepthFrameToColorSpace(
            n, ptr, n, self._col.ctypes.data_as(ctypes.POINTER(self.V2._ColorSpacePoint)))
        cs = self._col
        ok = np.isfinite(cs).all(1)
        u = np.zeros(n, np.int64)
        v = np.zeros(n, np.int64)
        u[ok] = np.round(cs[ok, 0]).astype(np.int64)
        v[ok] = np.round(cs[ok, 1]).astype(np.int64)
        ok &= (u >= 0) & (u < COLOR_W) & (v >= 0) & (v < COLOR_H)
        rgb = np.zeros((n, 3), np.uint8)
        rgb[ok] = color_bgra[v[ok], u[ok], 2::-1]
        return rgb.reshape(DEPTH_H, DEPTH_W, 3)

    def color_depth(self, depth):
        """Depth (mm) for every 1080p colour pixel, 0 where unknown."""
        d, ptr = self._dptr(depth)
        self.mapper.MapColorFrameToDepthSpace(
            d.size, ptr, COLOR_W * COLOR_H, self._d2c.ctypes.data_as(ctypes.POINTER(self.V2._DepthSpacePoint)))
        ds = self._d2c
        ok = np.isfinite(ds).all(1)
        u = np.full(len(ds), -1, np.int64)
        v = np.full(len(ds), -1, np.int64)
        u[ok] = np.round(ds[ok, 0]).astype(np.int64)
        v[ok] = np.round(ds[ok, 1]).astype(np.int64)
        ok &= (u >= 0) & (u < DEPTH_W) & (v >= 0) & (v < DEPTH_H)
        out = np.zeros(len(ds), np.uint16)
        out[ok] = d[v[ok], u[ok]]
        return out.reshape(COLOR_H, COLOR_W)

    def close(self):
        self.rt.close()


# ---------------------------------------------------------------- recording
class Writer(threading.Thread):
    def __init__(self, folder):
        super().__init__(daemon=True)
        self.folder, self.q, self.n = folder, queue.Queue(maxsize=240), 0

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            xyz, rgb, ir, body, head, t, photo, calib, depth = item
            save_frame(os.path.join(self.folder, f"frame_{self.n:05d}.npz"), xyz, t, rgb=rgb, ir=ir,
                       body=body, head=head, depth=depth)
            if photo is not None:  # full 1080p colour photo: build.bat paints the head with these
                cv2.imwrite(os.path.join(self.folder, f"color_{self.n:05d}.jpg"), photo,
                            [cv2.IMWRITE_JPEG_QUALITY, 93])
            if calib is not None:  # where the colour camera sits, straight from the Kinect's factory calibration
                np.savez(os.path.join(self.folder, "calib.npz"), X=calib[0], uv=calib[1])
            self.n += 1


def stamp():
    return time.strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------- snap (photo + depth map)
def snap(k, out_root, frames=15):
    folder = os.path.join(out_root, stamp())
    os.makedirs(folder, exist_ok=True)
    depths, irs, color = [], [], None
    t0 = time.time()
    while len(depths) < frames and time.time() - t0 < 5:
        if k.poll():
            depths.append(k.depth.copy())
            irs.append(k.ir.copy())
            color = k.color.copy()
        else:
            time.sleep(0.005)
    if not depths:
        print("No frames from the Kinect.")
        return None
    stack = np.stack(depths).astype(np.float32)
    stack[stack == 0] = np.nan
    depth = np.nan_to_num(np.nanmedian(stack, 0)).astype(np.uint16)  # median of 15 frames = much less noise
    cd = k.color_depth(depth).astype(np.float32)
    valid = (cd > 400) & (cd < 3000)
    if valid.sum() < 1000:
        print("Nothing in range. Sit 0.6-0.9 m from the Kinect.")
        return None
    near = np.percentile(cd[valid], 1)
    person = valid & (cd < near + 350)
    ys, xs = np.nonzero(person)
    top = np.percentile(ys, 0.5)
    cx = np.median(xs[ys < top + 300])
    side = int(max(500, (np.percentile(ys, 99) - top) * 0.9))
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, top - side * 0.12))
    x1, y1 = int(min(COLOR_W, x0 + side)), int(min(COLOR_H, y0 + side))
    rgb = color[y0:y1, x0:x1, :3]
    dcrop = cd[y0:y1, x0:x1]
    pcrop = person[y0:y1, x0:x1]
    # fill holes (hair, edges) so the depth map is smooth
    hole = (pcrop & (dcrop == 0)).astype(np.uint8)
    far = near + 350
    vis = np.where(pcrop & (dcrop > 0), 1.0 - (dcrop - near) / (far - near), 0.0)
    vis8 = np.clip(vis * 255, 0, 255).astype(np.uint8)
    vis8 = cv2.inpaint(vis8, hole, 5, cv2.INPAINT_TELEA)
    vis8 = cv2.bilateralFilter(vis8, 9, 30, 9)
    mask = (cv2.GaussianBlur(pcrop.astype(np.uint8) * 255, (0, 0), 3))
    cv2.imwrite(os.path.join(folder, "color.png"), rgb)
    cv2.imwrite(os.path.join(folder, "depth.png"), vis8)
    cv2.imwrite(os.path.join(folder, "mask.png"), mask)
    cv2.imwrite(os.path.join(folder, "depth_mm.png"), dcrop.astype(np.uint16))
    # infrared view, cropped around the head in the depth camera's pixels (2x upscaled)
    ir = np.median(np.stack(irs), 0)
    xyz = k.camera_points(depth)
    hm = track_region(xyz, person_mask(xyz, k.me()[0]), head_centre(xyz, person_mask(xyz, k.me()[0]), k.me()[1]))
    if hm.sum() > 300:
        ys, xs = np.nonzero(hm)
        cyx, side2 = (int(np.median(xs)), int(ys.min())), int(max(140, (ys.max() - ys.min()) * 1.05))
        X0, Y0 = max(0, cyx[0] - side2 // 2), max(0, cyx[1] - side2 // 10)
        X1, Y1 = min(DEPTH_W, X0 + side2), min(DEPTH_H, Y0 + side2)
        from kinectface.common import ir_scale, ir_to_grey
        g = ir_to_grey(ir, ir_scale(ir[hm]))[Y0:Y1, X0:X1, 0]
        g = np.where(hm[Y0:Y1, X0:X1], g, (g * 0.25).astype(np.uint8))
        cv2.imwrite(os.path.join(folder, "ir.png"), cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    print(f"Snap saved to {folder}  (color.png, ir.png, depth.png = near is white, mask.png)")
    return folder


# ---------------------------------------------------------------- preview
BOX = dict(below=0.24, above=0.17, half=0.16, depth=0.18)  # same as common.head_box
NOSE_MIN, NOSE_MAX = 0.60, 0.85
STEADY = 12.0  # deg/s: below this a photo counts as steady (sharp)
PHOTO_EVERY = 3  # save a full 1080p colour photo every 3rd recorded frame (5 per second, ~0.4 MB each)  # metres from the Kinect to the tip of your nose


def box_corners(c):
    xs = (c[0] - BOX["half"], c[0] + BOX["half"])
    ys = (c[1] - BOX["below"], c[1] + BOX["above"])
    zs = (c[2] - BOX["depth"], c[2] + BOX["depth"])
    return [np.array([x, y, z]) for x in xs for y in ys for z in zs]


EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_box(img, corners_px, scale, colour):
    for a, b in EDGES:
        pa, pb = corners_px[a], corners_px[b]
        if pa is None or pb is None:
            continue
        cv2.line(img, (int(pa[0] * scale[0] + scale[2]), int(pa[1] * scale[1] + scale[3])),
                 (int(pb[0] * scale[0] + scale[2]), int(pb[1] * scale[1] + scale[3])), colour, 1, cv2.LINE_AA)


def draw_coverage(panel, x, y, cov, recording, font):
    """Head map: columns = around your head (ears at the edges, face in the middle), rows = chin (bottom) to
    top of the head. White = covered, grey = half way, red = still needed, dark = not needed."""
    from kinectface.live import NEED_HITS, PITCHES, YAWS
    cw, ch = 17, 13
    cv2.putText(panel, "HEAD COVERAGE", (x, y + 12), font, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
    if cov is not None:
        cv2.putText(panel, f"{cov.fraction * 100:.0f}%", (x + 330, y + 12), font, 0.5, WHITE, 1, cv2.LINE_AA)
    y0 = y + 22
    rows, cols = len(PITCHES), len(YAWS)
    for r_ in range(rows):
        for c_ in range(cols):
            px, py = x + c_ * cw, y0 + (rows - 1 - r_) * ch
            if cov is None:
                need = abs(YAWS[c_]) <= 95 and -35 <= PITCHES[r_] <= 55
                colr = (55, 30, 110) if need else (22, 22, 22)
            elif not cov.need[r_, c_]:
                colr = (22, 22, 22)
            elif cov.hits[r_, c_] >= NEED_HITS:
                colr = (235, 235, 235)
            elif cov.hits[r_, c_] > 0:
                colr = (120, 120, 120)
            else:
                colr = (55, 30, 110) if not recording else (60, 40, 200)
            cv2.rectangle(panel, (px, py), (px + cw - 2, py + ch - 2), colr, -1)
    # where the Kinect is looking right now
    if cov is not None and cov.view is not None:
        vy, vp = cov.view
        cx_ = x + (vy - YAWS[0] + 5) / 10.0 * cw
        cy_ = y0 + (PITCHES[-1] + 5 - vp) / 10.0 * ch
        cv2.circle(panel, (int(cx_), int(cy_)), 7, RED, 2, cv2.LINE_AA)
    yb = y0 + rows * ch + 14
    cv2.putText(panel, "ear", (x, yb), font, 0.42, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.putText(panel, "face", (x + cols * cw // 2 - 16, yb), font, 0.42, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.putText(panel, "ear", (x + cols * cw - 24, yb), font, 0.42, (140, 140, 140), 1, cv2.LINE_AA)
    return yb + 14


def face_sharpness(k, centre):
    """How sharp the colour camera's view of your face is (variance of the Laplacian on a small crop).
    Blurry frames (moving too fast, camera hunting focus/exposure) don't count towards coverage."""
    if centre is None or k.color is None:
        return 0.0
    try:
        cp = k.to_color_px(centre)
    except Exception:
        return 0.0
    if not cp:
        return 0.0
    r_ = int(np.clip(0.11 * 1060 / max(centre[2], 0.3), 60, 400))
    x0, y0 = int(cp[0]) - r_, int(cp[1]) - r_
    crop = k.color[max(0, y0):max(0, y0 + 2 * r_), max(0, x0):max(0, x0 + 2 * r_), :3]
    if crop.size < 300:
        return 0.0
    g = cv2.cvtColor(cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def preview_image(st, to_depth_px, to_color_px=None, color_bgra=None):
    """Depth view with the head box on the left; colour close-up of your head and a status list on the right.

    st: depth, mask, head_px, centre, source ('body' | 'fallback' | None), body (bool), recording, frames,
        found_pct, msg
    """
    depth, mask, head_px, centre = st["depth"], st["mask"], st["head_px"], st["centre"]
    d = np.clip(depth.astype(np.float32) / 4500.0, 0, 1)
    img = cv2.cvtColor((255 - d * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[depth == 0] = 0
    img = (img * 0.4).astype(np.uint8)
    if mask.any():
        z = depth[mask].astype(np.float32)
        shade = 1.0 - (z - z.min()) / max(1.0, float(np.ptp(z)))
        img[mask] = (55 + 85 * shade)[:, None].astype(np.uint8)  # shoulders: dim, only used to follow the turn
    if head_px is not None and head_px.any():
        zh = depth[head_px].astype(np.float32)
        sh = 1.0 - (zh - zh.min()) / max(1.0, float(np.ptp(zh)))
        img[head_px] = (130 + 125 * sh)[:, None].astype(np.uint8)  # head: bright, becomes the model
    S = 2
    img = cv2.resize(img, (DEPTH_W * S, DEPTH_H * S), interpolation=cv2.INTER_NEAREST)
    font = cv2.FONT_HERSHEY_SIMPLEX
    found = centre is not None
    if found:
        cpx = to_depth_px(centre)
        draw_box(img, [to_depth_px(p) for p in box_corners(centre)], (S, S, 0, 0), WHITE if st["source"] == "body" else RED)
        if cpx:
            x, y = int(cpx[0] * S), int(cpx[1] * S)
            cv2.drawMarker(img, (x, y), RED, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            cv2.putText(img, "HEAD", (x + 14, y - 10), font, 0.6, RED, 2, cv2.LINE_AA)
    if st["recording"]:
        cv2.circle(img, (DEPTH_W * S - 40, 36), 12, RED, -1)
        cv2.putText(img, f"REC {st['frames']}", (DEPTH_W * S - 180, 46), font, 0.9, RED, 2, cv2.LINE_AA)
        if not found:
            cv2.rectangle(img, (0, DEPTH_H * S // 2 - 40), (DEPTH_W * S, DEPTH_H * S // 2 + 40), RED, -1)
            cv2.putText(img, "HEAD LOST", (DEPTH_W * S // 2 - 120, DEPTH_H * S // 2 + 14), font, 1.4, WHITE, 3, cv2.LINE_AA)

    # ---- right panel
    PW = 420
    panel = np.zeros((DEPTH_H * S, PW, 3), np.uint8)
    cv2.putText(panel, "WHAT IT SEES", (20, 34), font, 0.6, (140, 140, 140), 1, cv2.LINE_AA)
    crop_box = (PW // 2 - 125, 46, 250)  # x, y, size
    cx0, cy0, cs = crop_box
    cv2.rectangle(panel, (cx0, cy0), (cx0 + cs, cy0 + cs), (40, 40, 40), 1)
    if found and to_color_px is not None and color_bgra is not None:
        cp = to_color_px(centre)
        if cp:
            side = int(np.clip(0.55 * 1060 / max(centre[2], 0.3), 160, 1000))  # ~55 cm around the head
            x0, y0 = int(cp[0] - side / 2), int(cp[1] - side * 0.55)
            H, W = color_bgra.shape[:2]
            src = np.zeros((side, side, 3), np.uint8)
            sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + side), min(H, y0 + side)
            if sx1 > sx0 and sy1 > sy0:
                src[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = color_bgra[sy0:sy1, sx0:sx1, :3]
            crop = cv2.resize(src, (cs, cs), interpolation=cv2.INTER_AREA)
            k = cs / side
            draw_box(crop, [to_color_px(p) for p in box_corners(centre)], (k, k, -x0 * k, -y0 * k),
                     WHITE if st["source"] == "body" else RED)  # drawn on the crop, so it stays inside it
            panel[cy0:cy0 + cs, cx0:cx0 + cs] = crop
    elif not found:
        cv2.putText(panel, "no head found", (cx0 + 90, cy0 + cs // 2), font, 0.8, RED, 2, cv2.LINE_AA)

    y = cy0 + cs + 32
    def row(label, value, good):
        nonlocal y
        cv2.putText(panel, label, (20, y), font, 0.55, (140, 140, 140), 1, cv2.LINE_AA)
        cv2.circle(panel, (160, y - 6), 6, WHITE if good else RED, -1)
        cv2.putText(panel, value, (176, y), font, 0.6, WHITE if good else RED, 1, cv2.LINE_AA)
        y += 30

    src_txt = {"body": "found - body tracking", "fallback": "found - fallback", None: "NOT FOUND"}[st["source"]]
    row("HEAD", src_txt, st["source"] == "body")
    row("BODY", "tracked" if st["body"] else "not tracked - sit back", st["body"])
    nose = st.get("nose")
    if found and nose is not None:
        # measured to the nearest point of the face (the nose), not the head's middle: the Kinect sees
        # nothing closer than 0.5 m, so a nose under ~0.58 m gets cut off
        okd = NOSE_MIN <= nose <= NOSE_MAX
        row("NOSE DISTANCE", f"{nose:.2f} m " + ("good" if okd else ("too close - nose cut" if nose < NOSE_MIN
                                                                   else "come closer")), okd)
    else:
        row("NOSE DISTANCE", "-", False)
    hp = int(head_px.sum()) if head_px is not None else 0
    row("HEAD PIXELS", f"{hp:,}", hp > 2500)
    cfps = st.get("color_fps")
    if cfps is not None:
        bright = cfps >= 24
        row("LIGHT", "good" if bright else "too dark - photos blur, light your face", bright)
    if st["recording"]:
        lt = st.get("live")
        row("TRACKING", "following you" if lt is None or lt.ok else "lost - slow down", lt is None or lt.ok)
        if lt is not None and lt.ok:
            calm = lt.speed < STEADY * 1.5
            row("SPEED", "steady - sharp photos" if calm else "too fast - pause at each angle", calm)
    ready = (st["source"] == "body" and found and nose is not None and NOSE_MIN <= nose <= NOSE_MAX
             and hp > 2500)
    # coverage map of your head: what's been seen by a sharp, steady photo
    cov = st.get("cov")
    y = draw_coverage(panel, 20, y + 4, cov, st["recording"], font)
    if st["recording"] and cov is not None:
        import textwrap
        for k_, line in enumerate(textwrap.wrap(cov.advice(), 42)[:2]):
            cv2.putText(panel, line, (20, y + 4 + 20 * k_), font, 0.52, WHITE, 1, cv2.LINE_AA)
        y += 34
    y += 4
    if st["recording"]:
        pct = f" {cov.fraction * 100:.0f}%" if cov is not None else ""
        label, bg, fg = f"SCANNING{pct} - R to stop", RED, WHITE
    elif st.get("complete"):
        label, bg, fg = "SCAN COMPLETE - run build.bat", WHITE, (0, 0, 0)
    elif ready:
        label, bg, fg = "READY - press R", WHITE, (0, 0, 0)
    else:
        label, bg, fg = "NOT READY", (25, 25, 25), RED
    cv2.rectangle(panel, (20, y), (PW - 20, y + 44), bg, -1)
    cv2.putText(panel, label, (34, y + 30), font, 0.72, fg, 2, cv2.LINE_AA)
    out = np.concatenate([img, panel], 1)
    cv2.putText(out, st["msg"], (20, DEPTH_H * S - 24), font, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "scans"), help="where spins are saved")
    ap.add_argument("--snaps", default=os.path.join(ROOT, "snaps"), help="where snaps are saved")
    ap.add_argument("--seconds", type=float, default=240,
                    help="safety limit only: a recording normally stops by itself when your head is fully covered")
    ap.add_argument("--snap", action="store_true", help="take one snap and exit")
    args = ap.parse_args()

    k = Kinect()
    print("Waiting for the Kinect...")
    t0 = time.time()
    while not k.poll():
        if time.time() - t0 > 10:
            sys.exit("No frames after 10 s. Check the adapter's power light and use a USB 3 port "
                     "(Intel or ASMedia controllers work best).")
        time.sleep(0.01)
    if args.snap:
        snap(k, args.snaps)
        return

    win = "Kinect face scan"
    cv2.namedWindow(win)
    writer, rec_t0, last_save = None, 0.0, 0.0
    rec_total = rec_found = 0
    last_photo_n = -1
    live = None          # live head tracker + coverage map while recording
    last_cov = None      # the finished map stays on screen after a scan
    complete = False

    def finish(reason):
        nonlocal writer, live, last_cov, msg
        writer.q.put(None)
        writer.join()
        if live is not None:
            live.stop()
            last_cov = live.cov
        try:  # remember how complete this scan was (the app lists it)
            mp = os.path.join(writer.folder, "scan.json")
            meta = json.load(open(mp)) if os.path.exists(mp) else {}
            meta.update(frames=writer.n, coverage=round(last_cov.fraction, 3) if last_cov is not None else None,
                        complete=bool(last_cov is not None and last_cov.fraction >= 1.0),
                        seconds=round(time.time() - rec_t0, 1))
            write_meta(writer.folder, meta)
        except Exception:
            pass
        msg = f"{reason} Saved {writer.n} frames to {writer.folder}. Next: build it in the Kinect Face app"
        print(msg)
        writer = None
        live = None
    msg = "R = record spin   S = snap photo   Q = quit"
    from kinectface import update
    upd = {}
    update.check_in_background(lambda v: upd.setdefault("v", v))  # never slows the scanner down
    while True:
        if not k.poll():
            if cv2.waitKey(5) & 0xFF in (ord("q"), 27):
                break
            continue
        depth = k.depth.copy()
        xyz = k.camera_points(depth)
        body, joint = k.me()
        person = person_mask(xyz, body)
        centre = head_centre(xyz, person, joint)
        mask = track_region(xyz, person, centre)
        source = None if centre is None else ("body" if joint is not None else "fallback")
        if writer:
            now = time.time()
            if now - last_save >= 1 / 15:  # 15 fps is plenty, halves the files
                last_save = now
                x = xyz.copy()
                x[~person] = np.nan  # keep all of you; build.bat decides what is head
                rgb = k.depth_colors(depth, k.color)
                if live is not None:  # how sharp is the colour camera's view of your face right now?
                    live.push(xyz, rgb, body, joint, face_sharpness(k, centre))
                photo = calib = None
                # a photo every 3rd frame, and every frame while your head is nearly still: those are the sharp
                # ones, so the texture has plenty of them to pick from
                steady = live is not None and live.ok and live.speed < STEADY
                cn = getattr(k, "color_n", None)  # same colour frame twice = no new photo
                if (rec_total % PHOTO_EVERY == 0 or steady) and (cn is None or cn != last_photo_n):
                    last_photo_n = cn
                    photo = np.ascontiguousarray(k.color[:, :, :3]).copy()  # BGRA -> BGR
                if rec_total == 0:
                    # 3D point <-> colour pixel pairs from the mapper we just ran (k._col holds them)
                    okp = np.isfinite(xyz).all(-1).ravel() & np.isfinite(k._col).all(1)
                    sel = np.nonzero(okp)[0]
                    sel = sel[np.random.default_rng(0).permutation(len(sel))[:20000]]
                    calib = (xyz.reshape(-1, 3)[sel].astype(np.float32), k._col[sel].astype(np.float32))
                try:
                    writer.q.put_nowait((x, rgb, k.ir.copy(), body, joint, now - rec_t0, photo, calib, depth))
                    rec_total += 1
                    rec_found += centre is not None
                except queue.Full:
                    pass
            if live is not None and live.cov.fraction >= 1.0:
                complete = True
                finish("Scan complete: every part of your head was seen by a sharp photo.")
            elif now - rec_t0 > args.seconds:
                finish(f"Stopped after {args.seconds:.0f} s (safety limit) - check the map for gaps.")
        n = writer.n + writer.q.qsize() if writer else 0
        head_px = np.zeros_like(mask)
        if centre is not None:
            hb = np.zeros(mask.sum(), bool)
            hb[:] = head_box(xyz[mask], centre)
            head_px[mask] = hb
        nose = float(np.percentile(xyz[head_px][:, 2], 1)) if head_px.sum() > 300 else None
        st = dict(depth=depth, mask=mask, head_px=head_px, centre=centre, source=source, body=body is not None, nose=nose,
                  recording=writer is not None, frames=n, found_pct=100.0 * rec_found / max(1, rec_total), msg=msg,
                  live=live, cov=live.cov if live is not None else last_cov, complete=complete and writer is None,
                  color_fps=getattr(k, "color_fps", None))
        cv2.imshow(win, preview_image(st, k.to_depth_px, k.to_color_px, k.color))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if upd.get("v") and not writer and "update" not in msg:
            msg = f"Update {upd['v']} available - press U to update (you have {update.local_version()})"
        if key == ord("u") and upd.get("v") and not writer:
            k.close()
            cv2.destroyAllWindows()
            print()
            try:
                update.apply()
                print("Done. Start scan.bat again to use the new version.")
            except Exception as e:
                print(f"Update failed: {e}")
            return
        if key == ord("s") and not writer:
            f = snap(k, args.snaps)
            msg = f"Snap saved: {f}" if f else "Snap failed: nobody in range"
        if key == ord("r"):
            if writer:
                cov = live.cov if live is not None else None
                gaps = f" (head {cov.fraction * 100:.0f}% covered - gaps stay red on the map)" if cov else ""
                finish(f"Stopped by you{gaps}.")
            else:
                folder = os.path.join(args.out, stamp())
                os.makedirs(folder, exist_ok=True)
                proj_src = xyz
                from kinectface.common import fit_projection
                write_meta(folder, dict(device="Kinect v2", fps=15, projection=fit_projection(proj_src), floor=k.floor))
                writer = Writer(folder)
                writer.start()
                rec_t0 = last_save = time.time()
                rec_total = rec_found = 0
                last_photo_n = -1
                complete = False
                from kinectface.live import LiveTracker
                live = LiveTracker(fit_projection(proj_src))
                live.start()
                msg = "Turn slowly ear to ear. It stops by itself when the map is all white."
                print("Recording to", folder)
    if writer:
        finish("Stopped.")
    k.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        print("Starting Kinect Face scanner...", flush=True)
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            with open(os.path.join(ROOT, "scan-log.txt"), "w") as f:
                f.write(str(e.code))
        raise
    except BaseException:
        import traceback
        tb = traceback.format_exc()
        print("\nThe scanner crashed:\n" + tb, flush=True)
        with open(os.path.join(ROOT, "scan-log.txt"), "w") as f:
            f.write(tb)
        print("Saved scan-log.txt - send it to Claude.", flush=True)
        sys.exit(1)
