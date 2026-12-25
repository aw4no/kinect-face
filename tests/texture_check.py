"""Compare the photo texture with the old per-point colour on a synthetic scan, against the true face.

python tests/texture_check.py <synthetic scan folder> <out.png>
Renders the face straight on three ways (true / old colour / photo texture) and prints how far each is from
the truth, and how much fine detail (the 3 mm checker) survives.
"""
import os
import sys

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kinectface.recon import reconstruct  # noqa: E402
from tests import synth  # noqa: E402

W, H, FOV = 520, 620, 22.0


def cast(v, f, eye, look):
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(fov_deg=FOV, center=look, eye=eye, up=[0, 1, 0],
                                                              width_px=W, height_px=H)
    h = sc.cast_rays(rays)
    return h["t_hit"].numpy(), h["primitive_ids"].numpy(), h["primitive_uvs"].numpy()


def bary(f, pid, uv, attr):
    tri = f[pid]
    w1, w2 = uv[..., 0:1], uv[..., 1:2]
    return attr[tri[..., 0]] * (1 - w1 - w2) + attr[tri[..., 1]] * w1 + attr[tri[..., 2]] * w2


def main(folder, out):
    full, small, info = reconstruct(folder, log=lambda s: print(s, flush=True))
    R, c = info["R"], info["center"]
    # truth: the synthetic person at frame 0, in the same web coordinates
    rng = np.random.default_rng(1)
    person, is_head, tri_face = synth.build_person(rng)
    pv = np.asarray(person.vertices)
    pf = np.asarray(person.triangles)
    pc = np.asarray(person.vertex_colors)
    centre = np.array([0.02, 0.06, 0.78])
    gv = (pv + centre + [0, 0, 0.004]) * [-1, 1, -1] - c  # frame 0 wobble is (0, 0, 0.004)
    look = gv[is_head].mean(0)
    eye = look + [0, 0, 0.42]
    t, pid, uv = cast(gv, pf, eye, look)
    ok = np.isfinite(t)
    truth = np.zeros((H, W, 3))
    col = bary(pf, pid[ok], uv[ok], pc)
    rest = bary(pf, pid[ok], uv[ok], pv)
    fm = tri_face[pid[ok]]
    col[fm] *= synth.detail(rest[fm])[:, None]
    truth[ok] = col
    # old look: per-vertex colour from the scan
    sv, sf = np.asarray(small.vertices), np.asarray(small.triangles)
    t2, p2, u2 = cast(sv, sf, eye, look)
    ok2 = np.isfinite(t2)
    old = np.zeros((H, W, 3))
    old[ok2] = bary(sf, p2[ok2], u2[ok2], np.asarray(small.vertex_colors))
    # new look: photo texture
    vmap, idx, uvs = info["uv"]
    tex = info["tex"].astype(np.float32) / 255.0
    tv = sv[vmap]
    t3, p3, u3 = cast(tv, idx, eye, look)
    ok3 = np.isfinite(t3)
    new = np.zeros((H, W, 3))
    tuv = bary(idx, p3[ok3], u3[ok3], uvs)
    s = tex.shape[0] - 1
    from kinectface.texture import sample
    new[ok3] = sample(tex, tuv * s)
    both = ok & ok2 & ok3
    # face area only: the middle of the picture
    face = np.zeros_like(both)
    face[int(H * 0.25):int(H * 0.75), int(W * 0.25):int(W * 0.75)] = True
    m = both & face
    truth, old, new = truth, old, new

    def detail_energy(img):  # how much of the fine checker survives: high-pass energy on the face
        g = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), 3)
        return float(np.abs(hp[m]).mean())

    for name, img in (("old per-point colour", old), ("photo texture", new)):
        err = np.abs(img[m] - truth[m]).mean() * 255
        # the same, but each 40x40 patch may slide up to 3 px first: a 3 mm checker that sits a fraction of a
        # millimetre off looks "wrong" above even when it is perfectly sharp; this one only counts blur/ghosting
        errs = []
        for y0 in range(0, H - 40, 40):
            for x0 in range(0, W - 40, 40):
                mm = m[y0:y0 + 40, x0:x0 + 40]
                if mm.mean() < 0.9:
                    continue
                t_ = truth[y0:y0 + 40, x0:x0 + 40]
                errs.append(min(np.abs(img[y0 + dy:y0 + dy + 40, x0 + dx:x0 + dx + 40] - t_).mean()
                                for dy in range(-3, 4) for dx in range(-3, 4)
                                if 0 <= y0 + dy and y0 + dy + 40 <= H and 0 <= x0 + dx and x0 + dx + 40 <= W))
        print(f"{name:22s} colour error {err:5.1f} /255   allowing a tiny slide {np.mean(errs) * 255:5.1f} /255   "
              f"fine detail {detail_energy(img) / detail_energy(truth) * 100:4.0f}% of the truth")
    strip = np.concatenate([truth, old, new], 1)
    strip = (np.clip(strip[::-1], 0, 1) * 255).astype(np.uint8)  # Open3D's pinhole rays come out upside down
    for k, lab in enumerate(("truth", "old: per-point colour", "new: photo texture")):
        cv2.putText(strip, lab, (k * W + 12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out, strip[:, :, ::-1])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
