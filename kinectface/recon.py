"""Turn a recorded spin into a 3D head: face.glb (for the web) and face_full.ply.

Usage:  python -m kinectface.recon scans/<folder> [--tris 60000] [--show]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from kinectface.common import (Grid, fit_projection, head_box, head_centre, ir_scale, ir_to_grey, list_frames,  # noqa: E402
                               load_frame, person_mask, track_region)

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
REG = o3d.pipelines.registration


def frame_cloud(pts, cols, voxel):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
    pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30))
    pc.orient_normals_towards_camera_location(np.zeros(3))
    return pc


# coarse to fine: voxel, max match distance, iterations. Distances are sized for real Kinect v2 noise
# (2-5 mm on skin and hair at 0.7 m), with a robust kernel so noisy points can't drag the result.
SCALES = ((0.012, 0.024, 20), (0.006, 0.012, 12))  # shoulders only need to be close: the head step refines
WIDE = ((0.02, 0.04, 40), (0.005, 0.010, 15), (0.003, 0.006, 10))  # retry after losing track
CHECK_DIST = 0.008  # a frame counts as lined up when most of its points are within 8 mm of the model
CHECK_FIT = 0.55
# the head step starts from where the shoulders put the head (already within a few mm), so it skips the coarse level
HEAD_SCALES = ((0.005, 0.010, 15), (0.0025, 0.005, 12))


class Levels:
    """A cloud downsampled once per ICP scale, with normals, so each is built only once."""

    def __init__(self, pc):
        self.pc, self.cache = pc, {}

    def at(self, voxel):
        if voxel not in self.cache:
            d = self.pc.voxel_down_sample(voxel)
            d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
            self.cache[voxel] = d
        return self.cache[voxel]


def crop_near(tgt, src, T, margin):
    """Only the part of the model the frame can overlap. Coloured ICP preprocesses every target point on every
    call (colour gradients, search tree), so a model of the whole head costs ~2-3x more than it needs to."""
    p = np.asarray(src.points)
    if len(p) == 0:
        return tgt
    q = p @ T[:3, :3].T + T[:3, 3]
    box = o3d.geometry.AxisAlignedBoundingBox(q.min(0) - margin, q.max(0) + margin)
    c = tgt.crop(box)
    return c if len(c.points) > 100 else tgt


def register(src, tgt, init, scales=SCALES, lam=0.94):
    """Multi-scale coloured ICP (geometry + colour, so a round head doesn't slide). src/tgt are Levels."""
    T = init
    res = None
    for voxel, dist, iters in scales:
        s = src.at(voxel)
        t = crop_near(tgt.at(voxel), s, T, max(0.03, 2 * dist))
        if REG.evaluate_registration(s, t, dist, T).fitness < 0.05:
            return T, 0.0, 1.0  # nothing overlaps: lost, don't make Open3D complain
        try:
            res = REG.registration_colored_icp(
                s, t, dist, T, REG.TransformationEstimationForColoredICP(
                    lambda_geometric=lam, kernel=REG.TukeyLoss(k=dist / 2)),
                REG.ICPConvergenceCriteria(relative_fitness=1e-4, relative_rmse=1e-4, max_iteration=iters))
        except RuntimeError:
            res = REG.registration_icp(s, t, dist, T, REG.TransformationEstimationPointToPlane(),
                                       REG.ICPConvergenceCriteria(max_iteration=iters))
        T = res.transformation
    # judge the result at a noise-aware distance, not at the last (tight) ICP distance
    s3 = src.at(0.003)
    chk = REG.evaluate_registration(s3, crop_near(tgt.at(0.003), s3, T, 0.02), CHECK_DIST, T)
    return T, chk.fitness, chk.inlier_rmse


class QuietStderr:
    """Open3D prints harmless 'No correspondences' lines from C++ while ICP searches; hide them.
    Thread-safe: the first thread in hides stderr, the last one out restores it."""
    import threading
    _lock, _depth, _saved, _null = threading.Lock(), 0, None, None

    def __enter__(self):
        C = QuietStderr
        with C._lock:
            if C._depth == 0:
                try:
                    sys.stderr.flush()
                    C._saved = os.dup(2)
                    C._null = os.open(os.devnull, os.O_WRONLY)
                    os.dup2(C._null, 2)
                except OSError:
                    C._saved = None
            C._depth += 1
        return self

    def __exit__(self, *exc):
        C = QuietStderr
        with C._lock:
            C._depth -= 1
            if C._depth == 0 and C._saved is not None:
                os.dup2(C._saved, 2)
                os.close(C._saved)
                os.close(C._null)
                C._saved = None


def angle_deg(T):
    c = (np.trace(T[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def yaw_deg(T):
    """Rotation about the vertical axis (o-frame y), signed."""
    return float(np.degrees(np.arctan2(T[0, 2], T[2, 2])))


def reconstruct(folder, voxel=0.002, tris=60000, step=None, texture="auto", shoulders=False, texture_size=2048,
                log=print, hair=None):
    if hair is None:
        hair = os.environ.get("KF_HAIR", "1") != "0"
    paths = list_frames(folder)
    if len(paths) < 10:
        raise SystemExit(f"Only {len(paths)} frames in {folder}; record a spin first.")
    meta_path = os.path.join(folder, "scan.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    f0 = load_frame(paths[0])
    proj = meta.get("projection") or fit_projection(f0["xyz"])
    has_ir, has_rgb = f0["ir"] is not None, f0["rgb"] is not None
    if not (has_ir or has_rgb):
        raise SystemExit("This scan has neither infrared nor colour.")
    # Track on camera colour when there is any. Infrared is lit by the Kinect itself, so a cheek gets darker
    # as it turns away: that changing shading fights the colour term of ICP (tested: tracking lost after ~45 deg).
    track_ir = (not has_rgb) or texture == "ir"
    scale = None
    if has_ir:
        sample = [load_frame(q)["ir"] for q in paths[:: max(1, len(paths) // 12)]]
        scale = ir_scale(np.concatenate([x.ravel() for x in sample]))
    log(f"Streams: {'colour + ' if has_rgb else ''}{'infrared + ' if has_ir else ''}depth; tracking on {'infrared' if track_ir else 'colour'}")
    grid = Grid(proj)
    if step is None:
        step = max(1, round(len(paths) / 220))  # ~220 frames is plenty for a 180-360 deg turn
    paths = paths[::step]
    o3c = o3d.core
    K = o3c.Tensor([[grid.f, 0, grid.cx], [0, grid.f, grid.cy], [0, 0, 1]], o3c.float64)
    def new_volume(vs=voxel):
        return o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)), voxel_size=vs, block_resolution=8, block_count=40000)
    # Two-stage tracking: head + shoulders follow the chair's turn (robust), then the head alone is lined up
    # against the head built so far (so nods and small head turns on the neck don't make a second face).
    vol_track = new_volume(0.004)                        # head + shoulders, coarse: only for following the turn
    vol = new_volume()                                   # the head, colour (or IR if no colour)
    vol_ir = new_volume() if (has_ir and has_rgb) else None  # the head, infrared, for the hover effect
    head_model = None
    Th = np.eye(4)
    head_fixes = []

    T = np.eye(4)
    vel = np.eye(4)
    model = None
    used = skipped = 0
    total_turn = 0.0
    last_T = np.eye(4)
    t0 = time.time()
    small_mask = lost = 0
    head0 = None
    fits = []

    def progress(i, fit):
        el = time.time() - t0
        msg = (f"  frame {i + 1}/{len(paths)} | tracked {used} | skipped {skipped} | turned {total_turn:4.0f} deg"
               f" | fit {fit:.2f} | {el / (i + 1):.2f} s/frame | ~{el / (i + 1) * (len(paths) - i - 1) / 60:.0f} min left   ")
        print(msg, end="\r", flush=True) if log is print else None
        if (i + 1) % 50 == 0 and log is not print:
            log(msg)

    def prepare(path):  # load + cut out the head + build the cloud; runs on several cores ahead of tracking
        fr = load_frame(path)
        xyz = fr["xyz"]  # (tested: dropping "flying pixels" at depth edges made heads worse, so it's not done)
        grey = ir_to_grey(fr["ir"], scale) if has_ir else None
        rgb = fr["rgb"] if has_rgb else grey
        person = person_mask(xyz, fr["body"])
        centre = head_centre(xyz, person, fr["head"])
        m = track_region(xyz, person, centre)
        if m.sum() < 2000:
            return None
        pts = grid.to_o(xyz[m])
        cols = rgb[m]
        g = grey[m] if grey is not None else None
        hm = head_box(xyz[m], centre)
        if hm.sum() < 800:
            return None
        # for lining up the head: only from the chin up (the neck moves with the shoulders, not the head)
        skull = hm & ((xyz[m][:, 1] - centre[1]) > -0.11)
        if skull.sum() < 600:
            skull = hm
        hsrc = Levels(frame_cloud(pts[skull], g[skull] if track_ir else cols[skull], 0.0015))
        return pts, cols, g, Levels(frame_cloud(pts, g if track_ir else cols, 0.002)), centre, hm, hsrc

    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=max(2, min(12, (os.cpu_count() or 4) - 2)))
    ahead = deque(pool.submit(prepare, q) for q in paths[:24])
    nxt = len(ahead)

    def fuse(volume, p_, c_, pose):
        depth, img = grid.render(p_, c_)
        di = o3d.t.geometry.Image(o3c.Tensor(depth))
        ext = o3c.Tensor(np.linalg.inv(pose), o3c.float64)
        b = volume.compute_unique_block_coordinates(di, K, ext, 1000.0, 3.0, trunc_voxel_multiplier=4.0)
        volume.integrate(b, di, o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(img))),
                         K, K, ext, 1000.0, 3.0, trunc_voxel_multiplier=4.0)

    # The head step runs on its own thread right behind the shoulder step: frame i's head is lined up and fused
    # while frame i+1's shoulders are being tracked. Same order and same models as doing it one after the other,
    # just two cores busy instead of one (Open3D releases Python's lock while it works).
    H = dict(Th=np.eye(4), model=None, n=0)

    head_poses = {}  # frame file number -> head pose (frame o-space -> world), for painting the photos on

    def head_step(fidx, hsrc, pts_h, cols_h, gm_h, T_prev, T_new, first):
        Th_guess = np.eye(4) if first else T_new @ (np.linalg.inv(T_prev) @ H["Th"])
        if H["model"] is not None:
            with QuietStderr():
                Th_new, hfit, _ = register(hsrc, H["model"], Th_guess,
                                           scales=HEAD_SCALES, lam=0.9)
            fix = angle_deg(np.linalg.inv(Th_guess) @ Th_new)
            if hfit >= 0.6 and fix < 15:
                Th_guess = Th_new
                head_fixes.append(fix)
        H["Th"] = Th_guess
        head_poses[fidx] = Th_guess
        fuse(vol, pts_h, cols_h, Th_guess)
        if vol_ir is not None:
            fuse(vol_ir, pts_h, gm_h, Th_guess)
        H["n"] += 1
        if H["model"] is None or H["n"] % 5 == 0:
            H["model"] = Levels((vol_ir if (track_ir and vol_ir is not None) else vol).extract_point_cloud(
                weight_threshold=0.5).to_legacy())

    head_pool = ThreadPoolExecutor(max_workers=1)
    head_jobs = deque()

    for i, p in enumerate(paths):
        prepared = ahead.popleft().result()
        if nxt < len(paths):
            ahead.append(pool.submit(prepare, paths[nxt]))
            nxt += 1
        if i == 40 and used < 5:
            print()
            log(f"  Tracking isn't holding: {used} frames tracked, {small_mask} with too little of you in view, "
                f"{lost} lost (best fits {sorted(fits)[-5:] if fits else []}).")
            log("  Common causes: turning faster than ~15 deg per second, sitting closer than 0.5 m, "
                "or a dim room (the colour camera drops to 15 fps and blurs).")
        if prepared is None:
            skipped += 1
            small_mask += 1
            progress(i, 0)
            continue
        pts, cols, gm, src, centre, hm, hsrc = prepared
        if head0 is None:
            head0 = centre  # Kinect space of the first tracked frame = the world frame
        if model is None:
            T_new, fit = np.eye(4), 1.0
        else:
            guess = T @ vel
            lam = 0.985 if track_ir else 0.94  # IR shading changes with angle: lean on geometry
            with QuietStderr():  # only around ICP, so real errors still show
                T_new, fit, rmse = register(src, model, guess, lam=lam)
            if fit < CHECK_FIT:  # lost: retry from the last good pose with a wide search
                with QuietStderr():
                    T2, fit2, _ = register(src, model, T, scales=WIDE, lam=lam)
                if fit2 > fit:
                    T_new, fit = T2, fit2
            fits.append(round(fit, 2))
            if fit < CHECK_FIT or angle_deg(np.linalg.inv(T) @ T_new) > 15:
                skipped += 1
                lost += 1
                vel = np.eye(4)
                progress(i, fit)
                continue
        # stage 2 (the head on its own) goes to the head thread, in order
        head_jobs.append(head_pool.submit(head_step, int(os.path.basename(p)[6:11]), hsrc, pts[hm], cols[hm], gm[hm] if gm is not None else None,
                                          T, T_new, model is None))
        while len(head_jobs) > 24:  # don't let the shoulder step run too far ahead
            head_jobs.popleft().result()
        vel = np.linalg.inv(T) @ T_new
        T = T_new
        total_turn += abs(yaw_deg(np.linalg.inv(last_T) @ T))
        last_T = T
        fuse(vol_track, pts, gm if track_ir else cols, T)
        used += 1
        if model is None or used % 8 == 0:
            model = Levels(vol_track.extract_point_cloud(weight_threshold=0.5).to_legacy())
        progress(i, fit)
    while head_jobs:  # let the head thread finish (and surface any error from it)
        head_jobs.popleft().result()
    head_pool.shutdown()
    if log is print:
        print()
    pool.shutdown(wait=False, cancel_futures=True)
    log(f"Tracked {used} frames, skipped {skipped}, turned about {total_turn:.0f} deg "
        f"in {time.time() - t0:.0f} s")
    if head_fixes:
        log(f"  Head lined up on its own in {len(head_fixes)} of {used} frames "
            f"(typical correction {np.median(head_fixes):.1f} deg per frame)")
    if total_turn < 150:
        log("  Note: under 150 deg tracked; the sides of the head may be open.")

    if used < 5 or head0 is None:
        raise SystemExit("Tracking failed on almost every frame, so there is nothing to build. Scan again: "
                         "sit back so your head and shoulders are in view, turn slower.")
    # (tested: lining every frame up again against the finished head made it worse, 1.18 vs 1.01 mm, so no)
    mesh = (vol_track if shoulders else vol).extract_triangle_mesh(weight_threshold=3.0).to_legacy()
    D = grid.D
    if not shoulders:  # keep the head and a bit of neck; tracking needed the shoulders, the website doesn't
        vk = np.asarray(mesh.vertices) @ D.T  # o-frame -> Kinect space (same frame as head0)
        mesh.remove_vertices_by_mask(~head_box(vk, head0))
    if hair and not shoulders:
        from kinectface.hair import complete_head
        by_num_d = {int(os.path.basename(q)[6:11]): q for q in paths}
        dnums = sorted(head_poses)[:: max(1, len(head_poses) // 60)]
        depths = {n_: load_frame(by_num_d[n_])["depth"] for n_ in dnums if n_ in by_num_d}
        done = complete_head(vol, head0, D, {n_: head_poses[n_] for n_ in depths}, depths, grid, log=log,
                             measured=mesh)
        if done is not None:
            mesh = done
    mesh = clean(mesh)
    # level the head using the floor the Kinect saw, if it saw one
    Rup = np.eye(3)
    fl = meta.get("floor")
    if fl and abs(fl[1]) > 0.7:
        n = np.array(fl[:3], float)
        n /= np.linalg.norm(n)
        a = np.cross(n, [0, 1, 0])
        sa, ca = np.linalg.norm(a), n[1]
        if sa > 1e-6:
            a /= sa
            Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            Rup = np.eye(3) + sa * Kx + (1 - ca) * Kx @ Kx
        log(f"  Levelled with the floor (Kinect tilted {np.degrees(np.arccos(np.clip(ca, -1, 1))):.0f} deg)")
    # o-frame -> Kinect camera space -> level -> web (y up, face looking at +z, i.e. at the viewer)
    R = np.diag([-1.0, 1.0, -1.0]) @ Rup @ D  # 180 deg about y after undoing the grid flips
    v = np.asarray(mesh.vertices) @ R.T
    f = np.asarray(mesh.triangles)
    if np.linalg.det(R) < 0:
        f = f[:, ::-1]
    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.triangles = o3d.utility.Vector3iVector(np.ascontiguousarray(f))
    # centre on the head: x/z centre of the top 25 cm, y = middle of the head
    c = R @ (D @ head0)  # head0 is Kinect space; D @ head0 = its o-frame position (D is its own inverse)
    mesh.translate(-c)
    mesh.compute_vertex_normals()
    full = os.path.join(folder, "face_full.ply")
    o3d.io.write_triangle_mesh(full, mesh)
    small = mesh.simplify_quadric_decimation(tris) if len(mesh.triangles) > tris else mesh
    small = small.remove_unreferenced_vertices()
    small.compute_vertex_normals()
    # infrared brightness per vertex (from the second layer), or the colour itself when there is only IR
    if vol_ir is not None:
        pc = vol_ir.extract_point_cloud(weight_threshold=1.0).to_legacy()
        pv = (np.asarray(pc.points) @ R.T) - c
        tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pv)))
        pcol = np.asarray(pc.colors)[:, 0]
        ir_v = np.array([pcol[tree.search_knn_vector_3d(q, 1)[1][0]] for q in np.asarray(small.vertices)])
    elif has_ir:
        ir_v = np.asarray(small.vertex_colors)[:, 0]
    else:
        ir_v = None
    # paint the head with the 1080p photos taken while scanning (if this scan has them)
    uvpack = tex = None
    calib = os.path.join(folder, "calib.npz")
    jpgs = {int(n_[6:11]): os.path.join(folder, n_) for n_ in os.listdir(folder)
            if n_.startswith("color_") and n_.endswith(".jpg")}
    if texture_size and os.path.exists(calib) and jpgs:
        from kinectface import colorcam
        from kinectface import texture as texmod
        with np.load(calib) as cal:
            cam = colorcam.fit(cal["X"], cal["uv"])
        log(f"  Colour camera calibrated from the Kinect's mapper ({cam['err']:.2f} px error)")
        by_num = {int(os.path.basename(q)[6:11]): q for q in list_frames(folder)}
        nums = sorted(head_poses)
        speed = {}
        for a_, b_ in zip(nums, nums[1:]):
            speed[b_] = angle_deg(np.linalg.inv(head_poses[a_]) @ head_poses[b_]) / max(1, b_ - a_)
        keyframes = []
        for num, jp in sorted(jpgs.items()):
            if num not in head_poses or num not in by_num:
                continue
            fr = load_frame(by_num[num])
            pm = person_mask(fr["xyz"], fr["body"])
            pts_k = fr["xyz"][pm]
            dimg, _ = grid.render(grid.to_o(pts_k), np.zeros((len(pts_k), 3), np.uint8))
            keyframes.append(dict(image=jp, pose=head_poses[num], depth=dimg, speed=speed.get(num, 0.0)))
        vw = np.asarray(small.vertices)
        nw = np.asarray(small.vertex_normals)
        vo = (vw + c) @ R  # web -> world o-frame (R is orthonormal)
        no_ = nw @ R
        base = np.asarray(small.vertex_colors) if small.has_vertex_colors() else np.full((len(vw), 3), 0.7)
        try:
            uvpack, tex = texmod.bake(vo, np.asarray(small.triangles), no_, base, keyframes, cam, grid,
                                      size=texture_size, log=log)
        except ImportError:
            log("  (Photo texture skipped: run update.bat or setup.bat once to install xatlas.)")
        if tex is not None:
            cv2.imwrite(os.path.join(folder, "face_texture.jpg"), tex[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    glb = os.path.join(folder, "face.glb")
    export_glb(small, glb, ir=ir_v, uv=uvpack if tex is not None else None, tex=tex)
    log(f"Saved {glb} ({len(small.triangles)} triangles, {os.path.getsize(glb) / 1e6:.1f} MB) and {full}")
    return mesh, small, dict(used=used, skipped=skipped, turn=total_turn, R=R, center=c, uv=uvpack, tex=tex)


def clean(mesh):
    tri_clusters, counts, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    counts = np.asarray(counts)
    if len(counts):
        mesh.remove_triangles_by_mask(tri_clusters != counts.argmax())
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh = fill_small_holes(mesh)  # dark hair and eye sockets reflect little infrared: the Kinect misses bits
    mesh = mesh.filter_smooth_taubin(number_of_iterations=6)
    return mesh


def fill_small_holes(mesh, max_perimeter=0.10):
    """Close holes whose edge is shorter than max_perimeter with a fan to their centre, coloured like their rim.
    (Open3D's own fill_holes scrambles vertex colours and adds spikes, so this is done by hand.)"""
    from collections import defaultdict
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    col = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    count = defaultdict(int)
    for a, b in np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]):
        count[(min(a, b), max(a, b))] += 1
    nxt = {}
    for a, b in np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]):
        if count[(min(a, b), max(a, b))] == 1:
            if b in nxt:  # a vertex where two holes touch: leave it alone
                nxt[b] = -1
            else:
                nxt[b] = a  # walk the hole opposite to the triangles' winding
    seen, new_v, new_c, new_f = set(), [], [], []
    for start in list(nxt):
        if start in seen or nxt.get(start, -1) < 0:
            continue
        loop, x = [], start
        while x not in seen and nxt.get(x, -1) >= 0 and len(loop) < 400:
            seen.add(x)
            loop.append(x)
            x = nxt[x]
        if x != start or len(loop) < 3:
            continue
        pts = v[loop]
        per = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1).sum()
        if per > max_perimeter:
            continue  # the open bottom of the neck, or a hole too big to invent
        ci = len(v) + len(new_v)
        new_v.append(pts.mean(0))
        if col is not None:
            new_c.append(col[loop].mean(0))
        for k in range(len(loop)):
            new_f.append([loop[(k + 1) % len(loop)], loop[k], ci])
    if not new_v:
        return mesh
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack([v, new_v])),
                                    o3d.utility.Vector3iVector(np.vstack([f, np.array(new_f)]).astype(np.int32)))
    if col is not None:
        out.vertex_colors = o3d.utility.Vector3dVector(np.vstack([col, new_c]))
    return out


def export_glb(mesh, path, ir=None, uv=None, tex=None):
    """Minimal glTF 2.0 binary: POSITION, NORMAL, _IR (infrared, 0-1) per vertex, and either a photo texture
    (TEXCOORD_0 + an embedded JPEG) or COLOR_0 (the scan's own colour) when there are no photos.

    three.js GLTFLoader reads _IR as geometry.attributes._ir.
    """
    import struct
    v = np.asarray(mesh.vertices, np.float32)
    n = np.asarray(mesh.vertex_normals, np.float32)
    f = np.asarray(mesh.triangles, np.uint32).ravel()
    cols = np.asarray(mesh.vertex_colors)
    uvs = None
    if uv is not None and tex is not None:  # unwrapped: vertices are split along texture seams
        vmap, idx_, uvs = uv
        v, n = v[vmap], n[vmap]
        cols = np.zeros((0, 3))  # the texture replaces vertex colour (three.js would multiply them)
        ir = None if ir is None else np.asarray(ir)[vmap]
        f = np.asarray(idx_, np.uint32).ravel()
        uvs = np.asarray(uvs, np.float32)
    chunks, views, accs = [], [], []
    off = 0

    def add(arr, comp, typ, count, normalized=False, minmax=False, target=None):
        nonlocal off
        b = np.ascontiguousarray(arr).tobytes()
        pad = (-len(b)) % 4
        chunks.append(b + b"\0" * pad)
        view = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if target:
            view["target"] = target
        views.append(view)
        off += len(b) + pad
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": count, "type": typ}
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accs.append(acc)
        return len(accs) - 1

    attrs = {"POSITION": add(v, 5126, "VEC3", len(v), minmax=True, target=34962),
             "NORMAL": add(n, 5126, "VEC3", len(v), target=34962)}
    if len(cols) == len(v):
        c8 = np.clip(np.round(cols * 255), 0, 255).astype(np.uint8)
        c8 = np.concatenate([c8, np.full((len(v), 1), 255, np.uint8)], 1)  # VEC4 keeps 4-byte alignment
        attrs["COLOR_0"] = add(c8, 5121, "VEC4", len(v), normalized=True, target=34962)
    if ir is not None and len(ir) == len(v):
        ir8 = np.clip(np.round(np.asarray(ir) * 255), 0, 255).astype(np.uint8)
        ir8 = np.repeat(ir8[:, None], 4, 1)  # padded to 4 bytes per vertex for alignment
        attrs["_IR"] = add(ir8, 5121, "VEC4", len(v), normalized=True, target=34962)
    if uvs is not None:
        attrs["TEXCOORD_0"] = add(uvs, 5126, "VEC2", len(v), target=34962)
    idx = add(f, 5125, "SCALAR", len(f), target=34963)
    pbr = {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.8}
    extra = {}
    if uvs is not None:
        ok_, jpg = cv2.imencode(".jpg", tex[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        b = jpg.tobytes()
        pad = (-len(b)) % 4
        chunks.append(b + b"\0" * pad)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
        off += len(b) + pad
        extra = {"images": [{"bufferView": len(views) - 1, "mimeType": "image/jpeg"}],
                 "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
                 "textures": [{"source": 0, "sampler": 0}]}
        pbr["baseColorTexture"] = {"index": 0}
    gltf = {"asset": {"version": "2.0", "generator": "kinect-face"},
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "face"}],
            "meshes": [{"name": "face", "primitives": [{"attributes": attrs, "indices": idx, "material": 0, "mode": 4}]}],
            "materials": [{"name": "skin", "pbrMetallicRoughness": pbr}],
            "buffers": [{"byteLength": off}], "bufferViews": views, "accessors": accs, **extra}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    binb = b"".join(chunks)
    total = 12 + 8 + len(js) + 8 + len(binb)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(binb), 0x004E4942) + binb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="scan folder (default: newest in scans/)")
    ap.add_argument("--tris", type=int, default=60000, help="triangles in face.glb")
    ap.add_argument("--voxel", type=float, default=0.002, help="detail in metres (0.002 = 2 mm)")
    ap.add_argument("--texture", choices=["auto", "ir", "color"], default="auto",
                    help="what tracking follows (auto = colour when recorded); the GLB always gets both layers")
    ap.add_argument("--texture-size", type=int, default=2048, help="photo texture size in pixels (0 = no photo texture)")
    ap.add_argument("--shoulders", action="store_true", help="keep the shoulders in the model too")
    ap.add_argument("--show", action="store_true", help="open a 3D window with the result")
    a = ap.parse_args()
    folder = a.folder
    if not folder:
        root = os.path.join(os.path.dirname(HERE), "scans")
        subs = sorted((d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))), key=lambda d: os.path.getmtime(os.path.join(root, d))) if os.path.isdir(root) else []
        if not subs:
            raise SystemExit("No scans yet. Run scan.bat and record a spin first.")
        folder = os.path.join(root, subs[-1])
    # everything printed also goes to build-log.txt in the scan folder (send that file when asking for help)
    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, t):
            for st in self.streams:
                try:
                    st.write(t if st is sys.__stdout__ or st is sys.stdout or "\r" not in t else t.replace("\r", "\n"))
                    st.flush()
                except Exception:
                    pass

        def flush(self):
            pass
    logf = open(os.path.join(folder, "build-log.txt"), "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, logf)
    from kinectface import update
    v = update.check(timeout=2)
    if v:
        print(f"(Update {v} available - run update.bat or press U in the scanner. You have {update.local_version()}.)")
    print("Building", folder)
    _, small, _ = reconstruct(folder, voxel=a.voxel, tris=a.tris, texture=a.texture, shoulders=a.shoulders,
                              texture_size=a.texture_size)
    import shutil
    viewer = os.path.join(os.path.dirname(HERE), "viewer", "face.glb")
    shutil.copyfile(os.path.join(folder, "face.glb"), viewer)
    print("Ready: View it in the Kinect Face app (or view.bat).")
    if a.show:
        o3d.visualization.draw_geometries([small], window_name="Your head", mesh_show_back_face=True)


if __name__ == "__main__":
    main()
