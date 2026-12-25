"""Paint the head with the 1080p photos taken while scanning (a real texture, not per-point colour).

1. Unwrap the finished head into a flat texture image (xatlas).
2. Every texel knows its 3D spot on the head and which way it faces.
3. For each saved photo, project every texel into it: keep it if that photo really sees the spot (not hidden
   behind the nose or an ear, compared against the depth the Kinect measured at that moment) and sees it head-on.
4. Blend, strongly favouring the most head-on, sharpest, least-moving photo for each texel, after evening out
   each photo's brightness, so you get the detail of one good photo instead of an average of many.
5. Anything no photo saw keeps the scan's own colour; edges are padded so no seams show.
"""
import os
import time

import cv2
import numpy as np

from kinectface import colorcam


def unwrap(v, f, size=2048):
    """UV-unwrap into ONE texture, packed as densely as fits (tries 50% fill, backs off until one atlas)."""
    import xatlas
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    fill = 0.5
    while True:
        atlas = xatlas.Atlas()
        atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
        co = xatlas.ChartOptions()
        co.max_iterations = 1
        co.max_cost = 6  # bigger charts: fewer seams and less padding wasted
        po = xatlas.PackOptions()
        po.resolution = size
        po.padding = 3
        po.bilinear = True
        po.texels_per_unit = float(np.sqrt(fill * size * size / max(area, 1e-6)))
        atlas.generate(co, po)
        if atlas.atlas_count == 1 or fill < 0.1:
            break
        fill *= 0.85
    vmap, idx, uvs = atlas[0]
    return vmap, idx, uvs


def rasterize(uvs, idx, size):
    """For every texel: which triangle covers it (-1 none) and its barycentric weights."""
    tri_uv = uvs[idx] * [size - 1, size - 1]
    ids = np.full((size, size), -1, np.int32)
    # draw triangles into an id image (OpenCV draws ints into a float32 image exactly up to 16M)
    canvas = np.full((size, size), -1.0, np.float32)
    pts = np.round(tri_uv * 16).astype(np.int32)  # 4 bits of sub-pixel precision
    for t in range(len(idx)):
        cv2.fillConvexPoly(canvas, pts[t], float(t), lineType=cv2.LINE_8, shift=4)
    ids[:] = canvas.astype(np.int32)
    ys, xs = np.nonzero(ids >= 0)
    t = ids[ys, xs]
    a, b, c = tri_uv[t, 0], tri_uv[t, 1], tri_uv[t, 2]
    p = np.stack([xs, ys], 1).astype(np.float64)
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den[np.abs(den) < 1e-12] = 1e-12
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    bary /= bary.sum(1, keepdims=True)
    return ys, xs, t, bary


def sample(img, uv):
    """Bilinear colour lookup of float pixel positions in a uint8 image -> float32 (N,3)."""
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0], 0, w - 1.001)
    y = np.clip(uv[:, 1], 0, h - 1.001)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    fx = (x - x0)[:, None].astype(np.float32)
    fy = (y - y0)[:, None].astype(np.float32)
    I = img.astype(np.float32) if img.dtype != np.float32 else img
    c00, c10 = I[y0, x0], I[y0, x0 + 1]
    c01, c11 = I[y0 + 1, x0], I[y0 + 1, x0 + 1]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def sharpness(img_gray, box):
    x0, y0, x1, y1 = box
    crop = img_gray[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
    if crop.size < 100:
        return 0.0
    return float(cv2.Laplacian(crop, cv2.CV_32F).var())


def bake(v_world, f, n_world, base_rgb, keyframes, cam, grid, size=2048, max_views=40, log=print):
    """Return (uv_mesh, texture) where uv_mesh = (vmap, faces, uvs) for the GLB and texture is RGB uint8.

    v_world, n_world: (N,3) head vertices and normals in the scan's world o-frame (what poses map into).
    base_rgb: (N,3) 0-1 colours from the scan itself (used where no photo sees the head).
    keyframes: list of dict(image=path, pose=4x4 frame-o -> world, depth=(H,W) uint16 mm in grid pixels,
               speed=deg per frame). cam: colorcam model. grid: common.Grid (depth pixels + o-frame flips).
    """
    t0 = time.time()
    vmap, idx, uvs = unwrap(v_world, f, size)
    ys, xs, tri, bary = rasterize(uvs, idx, size)
    V = v_world[vmap]
    N = n_world[vmap]
    C = base_rgb[vmap]
    tv = idx[tri]
    P = (V[tv] * bary[:, :, None]).sum(1)  # texel positions (world)
    Nn = (N[tv] * bary[:, :, None]).sum(1)
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
    base = (C[tv] * bary[:, :, None]).sum(1) * 255.0
    log(f"  Texture: {len(P):,} texels on a {size}x{size} image ({time.time() - t0:.0f} s)")

    # choose views: sharp, slow-moving frames, spread over the turn
    scored = []
    for kf in keyframes:
        img = cv2.imread(kf["image"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        Rinv = np.linalg.inv(kf["pose"])
        hc = (Rinv[:3, :3] @ v_world.mean(0) + Rinv[:3, 3]) * [grid.sx, grid.sy, 1]
        uvc, _ = colorcam.project(cam, hc[None])
        r = int(0.12 * cam["K"][0, 0] / max(hc[2], 0.3))
        cx, cy = uvc[0]
        kf["sharp"] = sharpness(g, (int(cx - r), int(cy - r), int(cx + r), int(cy + r)))
        yaw = np.degrees(np.arctan2(kf["pose"][0, 2], kf["pose"][2, 2]))
        scored.append((kf, yaw))
    if not scored:
        return (vmap, idx, uvs), None
    smax = max(k["sharp"] for k, _ in scored) or 1.0
    bins = {}
    for kf, yaw in scored:
        q = max(0.05, kf["sharp"] / smax) / (1 + (kf.get("speed", 0) / 1.5) ** 2)  # never zero: soft beats nothing
        kf["quality"] = q
        b = int(np.floor(yaw / 6.0))
        if b not in bins or q > bins[b]["quality"]:
            bins[b] = kf
    views = sorted(bins.values(), key=lambda k: -k["quality"])[:max_views]

    acc = np.zeros((len(P), 3), np.float64)
    wsum = np.zeros(len(P), np.float64)
    best_w = np.zeros(len(P), np.float32)
    seen_any = np.zeros(len(P), bool)
    cam_c = colorcam.centre(cam)
    samples = []
    imgs = {}

    def project(kf, sub=None):
        """Texels this photo sees well: (texel ids, photo pixel, weight, colour)."""
        if id(kf) not in imgs:
            imgs[id(kf)] = cv2.cvtColor(cv2.imread(kf["image"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img = imgs[id(kf)]
        Ps = P if sub is None else P[sub]
        Ns = Nn if sub is None else Nn[sub]
        Rinv = np.linalg.inv(kf["pose"])
        po = Ps @ Rinv[:3, :3].T + Rinv[:3, 3]          # texel in this frame's o-frame (the depth picture)
        no = Ns @ Rinv[:3, :3].T
        pk = po * [grid.sx, grid.sy, 1]                 # Kinect camera space
        nk = no * [grid.sx, grid.sy, 1]
        view = cam_c - pk
        dist = np.linalg.norm(view, axis=1) + 1e-9
        cos = (nk * view).sum(1) / dist
        cand = cos > 0.30
        if not cand.any():
            return None
        # hidden? compare with the depth the Kinect measured at this moment (in the depth camera's pixels)
        z = po[cand, 2]
        u = np.round(grid.cx + grid.f * po[cand, 0] / z).astype(np.int64)
        v = np.round(grid.cy + grid.f * po[cand, 1] / z).astype(np.int64)
        inside = (u >= 1) & (u < grid.w - 1) & (v >= 1) & (v < grid.h - 1)
        vis = np.zeros(cand.sum(), bool)
        if "good_px" not in kf:
            d16 = kf["depth"]
            d16 = np.where(d16 > 0, d16, cv2.medianBlur(d16, 5))  # close the pinholes between depth pixels
            D = d16.astype(np.float32) / 1000.0
            D[D == 0] = np.inf
            kf["Dmin"] = cv2.erode(D, np.ones((3, 3), np.uint8))  # nearest measured surface around the pixel
            # stay a few pixels inside your outline: the colour camera sits 5 cm to the side, so right at the
            # edge it can see past you (that's where grey background patches came from)
            fg = cv2.erode(np.isfinite(D).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            # ...and away from depth steps (nose and ear edges) for the same reason
            Df = np.where(np.isfinite(D), D, 0).astype(np.float32)
            Dn = np.where(np.isfinite(D), D, 9.0).astype(np.float32)
            k5 = np.ones((5, 5), np.uint8)
            step = (cv2.dilate(Df, k5) - cv2.erode(Dn, k5)) > 0.03
            step &= np.isfinite(D)
            kf["good_px"] = fg & ~step
        zi = kf["Dmin"][v[inside], u[inside]]
        vis[inside] = (z[inside] <= zi + 0.010) & kf["good_px"][v[inside], u[inside]]
        ci = np.nonzero(cand)[0][vis]
        if len(ci) == 0:
            return None
        uvc, _ = colorcam.project(cam, pk[ci])
        ok = (uvc[:, 0] >= 1) & (uvc[:, 0] < img.shape[1] - 2) & (uvc[:, 1] >= 1) & (uvc[:, 1] < img.shape[0] - 2)
        ci, uvc = ci[ok], uvc[ok]
        w = ((cos[ci] ** 2) * kf["quality"]).astype(np.float32)
        return ci, uvc, w, sample(img, uvc)

    # (tested: estimating the colour camera's delay and moving each photo to the pose at that moment found the
    # delay, but didn't make the texture measurably closer to the truth, so it's not done)
    for kf in views:
        got = project(kf)
        if got is None:
            continue
        ci, uvc, w, col = got
        # even out this photo's brightness against the scan's own colour on the same spots
        ref = base[ci].mean(0) + 1
        gain = np.clip(ref / (col.mean(0) + 1), 0.7, 1.4)
        best_w[ci] = np.maximum(best_w[ci], w)
        seen_any[ci] = True
        samples.append((ci.astype(np.int32), w, np.clip(col * gain, 0, 255).astype(np.uint8)))
    imgs.clear()
    # each spot takes the photo that sees it best; neighbouring photos only blend where they're nearly as good
    # (a soft hand-over), so small misalignments between photos can't double the detail
    for ci, w, col in samples:
        rel = (w - 0.88 * best_w[ci]) / (0.12 * best_w[ci] + 1e-9)
        k = np.clip(rel, 0, 1) ** 2
        keep = k > 0
        acc[ci[keep]] += col[keep].astype(np.float64) * k[keep, None]
        wsum[ci[keep]] += k[keep]
    out = base.copy()
    have = wsum > 0
    out[have] = acc[have] / wsum[have, None]
    tex = np.zeros((size, size, 3), np.uint8)
    tex[ys, xs] = np.clip(out, 0, 255).astype(np.uint8)
    # pad chart edges so filtering never pulls in the black background (no seams)
    mask = np.zeros((size, size), np.uint8)
    mask[ys, xs] = 255
    for _ in range(6):
        grown = cv2.dilate(tex, np.ones((3, 3), np.uint8))
        edge = (cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0) & (mask == 0)
        tex[edge] = grown[edge]
        mask[edge] = 255
    log(f"  Texture: {len(views)} photos used, {have.mean() * 100:.0f}% of the head painted from photos "
        f"({time.time() - t0:.0f} s)")
    return (vmap, idx, uvs), tex
