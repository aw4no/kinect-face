"""Make a fake Kinect v2 spin of a synthetic head, so the pipeline can be tested without a Kinect.

python tests/synth.py out_folder [--seconds 30] [--noise 0.0015]
Also writes gt.ply (the true surface, in Kinect space at frame 0).
"""
import argparse
import os
import sys

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kinectface.common import DEPTH_H, DEPTH_W, save_frame, write_meta  # noqa: E402

FX = FY = -365.6  # Kinect-like: mirrored x, y up
CX, CY = 257.3, 207.9
K1 = 0.09  # mild radial distortion of the pixel rays


def ellipsoid(r, c, res=60):
    m = o3d.geometry.TriangleMesh.create_sphere(1.0, res)
    v = np.asarray(m.vertices) * np.array(r) + np.array(c)
    m.vertices = o3d.utility.Vector3dVector(v)
    return m


def colour(v, part, rng):
    n = len(v)
    skin = np.array([222, 172, 142], float)
    c = np.tile(skin, (n, 1))
    if part == "head":
        hair = (v[:, 1] > 0.035) | ((v[:, 2] > 0.01) & (v[:, 1] > -0.06))
        c[hair] = [58, 40, 30]
        for ex in (-0.032, 0.032):  # eyes and brows
            d = np.linalg.norm((v - [ex, 0.022, -0.09]) * [1, 1.6, 1], axis=1)
            c[d < 0.013] = [30, 25, 25]
            b = np.linalg.norm((v - [ex, 0.045, -0.085]) * [0.8, 3, 1], axis=1)
            c[b < 0.018] = [70, 50, 40]
        lips = np.linalg.norm((v - [0, -0.055, -0.088]) * [0.7, 2.5, 1], axis=1) < 0.02
        c[lips] = [190, 90, 90]
    if part == "shirt":
        c[:] = [40, 60, 150]
        stripe = (np.floor((v[:, 0] + 1) * 40) % 2) == 0
        c[stripe] = [230, 230, 235]
    if part == "cheek":
        c[:] = [210, 120, 110]
    c += rng.normal(0, 12, c.shape)  # fine texture so colour ICP has something to hold on to
    return np.clip(c, 0, 255)


def build_person(rng):
    parts = [
        ("head", ellipsoid((0.075, 0.10, 0.095), (0, 0, 0))),
        ("skin", ellipsoid((0.014, 0.026, 0.024), (0, -0.012, -0.09), 30)),       # nose
        ("skin", ellipsoid((0.012, 0.03, 0.02), (-0.077, 0.0, 0.005), 30)),       # ears
        ("skin", ellipsoid((0.012, 0.03, 0.02), (0.077, 0.0, 0.005), 30)),
        ("cheek", ellipsoid((0.02, 0.02, 0.02), (-0.052, -0.045, -0.066), 30)),   # asymmetric bump
        ("skin", ellipsoid((0.048, 0.08, 0.045), (0, -0.15, 0.01), 40)),          # neck
        ("shirt", ellipsoid((0.20, 0.07, 0.11), (0, -0.25, 0.02), 80)),           # shoulders
    ]
    mesh = o3d.geometry.TriangleMesh()
    is_head, tri_face = [], []
    for k, (name, m) in enumerate(parts):
        v = np.asarray(m.vertices)
        m.vertex_colors = o3d.utility.Vector3dVector(colour(v, name, rng) / 255.0)
        mesh += m
        is_head += [k < 5] * len(v)  # head, nose, ears, cheek move on the neck; neck + shoulders don't
        tri_face += [name in ("head", "skin", "cheek") and k < 5] * len(m.triangles)
    return mesh, np.array(is_head), np.array(tri_face)


def detail(p):
    """Fine skin detail: a 3 mm checker, finer than the depth camera can resolve (~1.4 mm per pixel at 0.7 m)."""
    return 1.0 + 0.22 * np.sign(np.sin(2 * np.pi * p[:, 0] / 0.006) * np.sin(2 * np.pi * p[:, 1] / 0.006))


# colour camera, like the Kinect's: 5.2 cm to the side, slightly turned, own lens; y up, x mirrored like depth
CC = dict(c=np.array([0.052, 0.002, 0.003]), fx=-1060.0, fy=-1058.0, cx=962.0, cy=538.0, k1=0.04, yaw=np.radians(0.6))


def cc_R():
    a = CC["yaw"]
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def cc_project(X):
    xc = (X - CC["c"]) @ cc_R()  # world -> colour camera
    a, b = xc[:, 0] / xc[:, 2], xc[:, 1] / xc[:, 2]
    r2 = a * a + b * b
    k = 1 + CC["k1"] * r2
    return np.stack([CC["cx"] + CC["fx"] * a * k, CC["cy"] + CC["fy"] * b * k], 1)


def cc_rays(w=1920, h=1080):
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    a = (u - CC["cx"]) / CC["fx"]
    b = (v - CC["cy"]) / CC["fy"]
    a0, b0 = a.copy(), b.copy()
    for _ in range(4):  # undo the lens distortion
        k = 1 + CC["k1"] * (a * a + b * b)
        a, b = a0 / k, b0 / k
    d = np.stack([a, b, np.ones_like(a)], -1).reshape(-1, 3) @ cc_R().T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def rays(z_dummy=1.0):
    u, v = np.meshgrid(np.arange(DEPTH_W), np.arange(DEPTH_H))
    a = (u - CX) / FX
    b = (v - CY) / FY
    r2 = a * a + b * b
    a = a * (1 + K1 * r2)
    b = b * (1 + K1 * r2)
    d = np.stack([a, b, np.ones_like(a)], -1)
    return d  # points = d * Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--noise", type=float, default=0.0015)
    ap.add_argument("--turn", type=float, default=380, help="degrees turned over the recording")
    ap.add_argument("--nobody", action="store_true", help="no Kinect body tracking (tests the fallback)")
    ap.add_argument("--neck", type=float, default=0, help="degrees the head moves on the neck (nods/turns) while scanning")
    ap.add_argument("--jitter", type=float, default=0.01, help="head-joint jitter in metres (real Kinect: 1-3 cm)")
    ap.add_argument("--hairnoise", type=float, default=0.008, help="noise on the hair pixels that do come back (m)")
    ap.add_argument("--hairspike", type=float, default=0.0, help="fraction of hair pixels that are 1-3 cm off")
    ap.add_argument("--hair", type=float, default=0, help="black hair: fraction of hair pixels with no depth (e.g. 0.7)")
    ap.add_argument("--lag", type=float, default=0, help="seconds between the depth frame and its colour photo (e.g. 0.03)")
    ap.add_argument("--mixed", action="store_true", help="add time-of-flight mixed pixels at depth edges")
    ap.add_argument("--pitch", type=float, default=3, help="degrees of forward/back tilt while turning")
    ap.add_argument("--photos", type=int, default=3, help="save a 1080p colour photo every N frames (0 = none)")
    ap.add_argument("--sway", type=float, default=0, help="degrees: turn back and forth (+-sway) instead of a full turn")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1)
    person, is_head, tri_face = build_person(rng)
    centre = np.array([0.02, 0.06, 0.78])  # head centre in Kinect space
    pv = np.asarray(person.vertices)
    pf = np.asarray(person.triangles)
    pc = np.asarray(person.vertex_colors)
    gt = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pv + centre), o3d.utility.Vector3iVector(pf))
    gt.vertex_colors = person.vertex_colors
    o3d.io.write_triangle_mesh(os.path.join(a.out, "gt.ply"), gt)

    d = rays()
    n = int(a.seconds * a.fps)
    # the colour camera's calibration, the way scan.bat saves it from the Kinect's mapper
    Xc = np.stack([rng.uniform(-0.6, 0.6, 20000), rng.uniform(-0.4, 0.4, 20000), rng.uniform(0.5, 1.6, 20000)], 1)
    Xc[:, :2] *= Xc[:, 2:3]
    np.savez(os.path.join(a.out, "calib.npz"), X=Xc, uv=cc_project(Xc))
    crays = cc_rays() if a.photos else None
    truth = []
    def pose_verts(t):
        if a.sway:
            th = np.radians(a.sway * np.sin(2 * np.pi * t / a.seconds) + 4 * np.sin(t * 1.3))
        else:
            th = np.radians(a.turn * t / a.seconds + 4 * np.sin(t * 1.3))
        tilt = np.radians(a.pitch * np.sin(t * (0.7 if a.pitch <= 3 else 0.45)))
        Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
        R = Rx @ Ry
        wobble = np.array([0.004 * np.sin(t * 2.1), 0.002 * np.sin(t * 1.7), 0.004 * np.cos(t * 1.1)])
        local = pv
        if a.neck:  # head moves relative to the shoulders, pivoting at the base of the skull
            ny, npit = np.radians(a.neck * np.sin(1.1 * t)), np.radians(0.6 * a.neck * np.sin(0.8 * t))
            Hy = np.array([[np.cos(ny), 0, np.sin(ny)], [0, 1, 0], [-np.sin(ny), 0, np.cos(ny)]])
            Hx = np.array([[1, 0, 0], [0, np.cos(npit), -np.sin(npit)], [0, np.sin(npit), np.cos(npit)]])
            piv = np.array([0, -0.09, 0.01])
            local = pv.copy()
            local[is_head] = (pv[is_head] - piv) @ (Hx @ Hy).T + piv
        return local @ R.T + centre + wobble, th, tilt, wobble

    def make_scene(verts):
        sc = o3d.t.geometry.RaycastingScene()
        m_id = sc.add_triangles(o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(pf.astype(np.int32))))
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
            o3d.geometry.TriangleMesh.create_box(4, 3, 0.01).translate((-2, -1.5, 2.4))))
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
            o3d.geometry.TriangleMesh.create_box(1.0, 0.06, 0.25).translate((-0.5, -0.36, 0.40))))
        return sc, m_id

    for i in range(n):
        t = i / a.fps
        verts, th, tilt, wobble = pose_verts(t)
        scene = o3d.t.geometry.RaycastingScene()
        mid = scene.add_triangles(o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(pf.astype(np.int32))))
        wall = o3d.geometry.TriangleMesh.create_box(4, 3, 0.01).translate((-2, -1.5, 2.4))
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(wall))
        # a desk edge closer to the Kinect than you are (this is what fooled the first version)
        desk = o3d.geometry.TriangleMesh.create_box(1.0, 0.06, 0.25).translate((-0.5, -0.36, 0.40))
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(desk))
        dirs = d.reshape(-1, 3)
        dn = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        rr = np.concatenate([np.zeros_like(dn), dn], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rr))
        dist = hit["t_hit"].numpy()
        gid = hit["geometry_ids"].numpy()
        prim = hit["primitive_ids"].numpy()
        uv = hit["primitive_uvs"].numpy()
        ok = np.isfinite(dist)
        pts = dn * dist[:, None]
        # depth noise along the ray, grows with distance; a few flying pixels
        pts += dn * rng.normal(0, a.noise * (pts[:, 2:3] / 0.8) ** 2, (len(pts), 1))
        fly = rng.random(len(pts)) < 0.004
        pts[fly] += dn[fly] * rng.normal(0, 0.03, (fly.sum(), 1))
        if a.mixed:  # time-of-flight "mixed pixels": at a depth step the pixel reports somewhere in between
            zz = np.where(np.isfinite(dist), dist, 9.0).reshape(DEPTH_H, DEPTH_W)
            zmax = np.maximum.reduce([np.roll(zz, s_, ax) for s_ in (-1, 0, 1) for ax in (0, 1)])
            zmin = np.minimum.reduce([np.roll(zz, s_, ax) for s_ in (-1, 0, 1) for ax in (0, 1)])
            edge = ((zmax - zmin) > 0.03).ravel() & np.isfinite(dist) & (zmax.ravel() < 5)
            mix = edge & (rng.random(len(pts)) < 0.6)
            frac = rng.uniform(0.15, 0.85, mix.sum())
            target = zmin.ravel()[mix] + frac * (zmax.ravel()[mix] - zmin.ravel()[mix])
            pts[mix] = dn[mix] * target[:, None]
        col = np.zeros((len(pts), 3), np.uint8)
        col[ok] = 140
        on = ok & (gid == mid)
        tri = pf[prim[on]]
        w1, w2 = uv[on, 0:1], uv[on, 1:2]
        c = pc[tri[:, 0]] * (1 - w1 - w2) + pc[tri[:, 1]] * w1 + pc[tri[:, 2]] * w2
        rest = pv[tri[:, 0]] * (1 - w1 - w2) + pv[tri[:, 1]] * w1 + pv[tri[:, 2]] * w2
        fc = tri_face[prim[on]]
        c[fc] *= detail(rest[fc])[:, None]
        col[on] = np.clip(c * 255, 0, 255).astype(np.uint8)
        nrm = hit["primitive_normals"].numpy()
        cosang = np.abs(np.sum(nrm * dn, 1))
        alb = col.astype(np.float32).mean(1) / 255.0
        ir = 9000 + 52000 * alb * cosang * (0.75 / np.maximum(dist, 0.3)) ** 2
        ir = np.clip(ir * rng.normal(1, 0.03, len(ir)), 0, 65535)
        ir[~ok] = 0
        if a.hair:  # black hair reflects little infrared: many pixels come back empty, the rest noisy
            dark = on.copy()
            dark[on] = col[on].astype(np.float32).mean(1) < 75
            drop = dark & (rng.random(len(pts)) < a.hair)
            noisy = dark & ~drop
            pts[noisy] += dn[noisy] * rng.normal(0, a.hairnoise, (noisy.sum(), 1))
            # and some come back a centimetre or more off (light bouncing around inside the hair): spikes
            spike = noisy & (rng.random(len(pts)) < a.hairspike)
            pts[spike] += dn[spike] * rng.uniform(-0.03, 0.01, (spike.sum(), 1))
            ok = ok & ~drop
            on = on & ~drop
            ir[drop] = 0
        pts[~ok] = np.nan
        body = None if a.nobody else (on & ok).reshape(DEPTH_H, DEPTH_W)
        head = None if a.nobody else centre + wobble + rng.normal(0, a.jitter, 3)  # Kinect head joint jitter
        if a.photos and i % a.photos == 0:  # 1080p colour photo from the colour camera
            org = np.tile(CC["c"], (len(crays), 1))
            pscene, pmid = (scene, mid) if not a.lag else make_scene(pose_verts(t - a.lag)[0])
            h2 = pscene.cast_rays(o3d.core.Tensor(np.concatenate([org, crays], 1).astype(np.float32)))
            t2 = h2["t_hit"].numpy()
            g2 = h2["geometry_ids"].numpy()
            p2 = h2["primitive_ids"].numpy()
            uv2 = h2["primitive_uvs"].numpy()
            img = np.full((len(crays), 3), 120.0)
            on2 = np.isfinite(t2) & (g2 == pmid)
            tri2 = pf[p2[on2]]
            a1, a2 = uv2[on2, 0:1], uv2[on2, 1:2]
            c2 = pc[tri2[:, 0]] * (1 - a1 - a2) + pc[tri2[:, 1]] * a1 + pc[tri2[:, 2]] * a2
            rest2 = pv[tri2[:, 0]] * (1 - a1 - a2) + pv[tri2[:, 1]] * a1 + pv[tri2[:, 2]] * a2
            f2 = tri_face[p2[on2]]
            c2[f2] *= detail(rest2[f2])[:, None]
            n2 = h2["primitive_normals"].numpy()[on2]
            shade = 0.75 + 0.25 * np.abs((n2 * crays[on2]).sum(1))[:, None]
            img[on2] = c2 * 255 * shade
            img *= 1 + 0.06 * np.sin(i * 0.7)  # auto-exposure flicker between photos
            img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8).reshape(1080, 1920, 3)
            cv2.imwrite(os.path.join(a.out, f"color_{i:05d}.jpg"), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth.append(dict(i=i, yaw=float(np.degrees(th)), pitch=float(np.degrees(tilt))))
        save_frame(os.path.join(a.out, f"frame_{i:05d}.npz"), pts.reshape(DEPTH_H, DEPTH_W, 3), t,
                   rgb=col.reshape(DEPTH_H, DEPTH_W, 3), ir=ir.reshape(DEPTH_H, DEPTH_W).astype(np.uint16),
                   body=body, head=head,
                   depth=np.where(ok, np.clip(np.nan_to_num(pts[:, 2]) * 1000, 0, 65535), 0).reshape(DEPTH_H, DEPTH_W).astype(np.uint16))
    write_meta(a.out, dict(device="synthetic", fps=a.fps))
    import json
    json.dump(truth, open(os.path.join(a.out, "truth.json"), "w"))
    print(f"wrote {n} frames to {a.out}")


if __name__ == "__main__":
    main()
