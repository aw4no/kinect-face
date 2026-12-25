"""Finish the parts of the head the Kinect can't measure well, mostly dark hair.

Black hair absorbs the Kinect's infrared light, so many hair pixels come back empty and the rest are noisy:
the fused head gets holes and a lumpy top. Here:

1. A smooth, closed surface is fitted through everything that *was* measured (screened Poisson
   reconstruction), which fills the gaps the way the surrounding hair curves.
2. It is carved back with what the Kinect saw *past* you: if, in some frame, the depth camera measured the room
   behind a spot, that spot is empty air and the surface there is removed. So the filled hair can never be
   bigger than your real outline, from any angle the scan covered.
"""
import numpy as np
import open3d as o3d

from kinectface.common import head_box

DARK = float(__import__("os").environ.get("KF_DARK", 0.3))  # colour brightness 0..1 counted as hair
SNAP = float(__import__("os").environ.get("KF_SNAP", 0.004))  # m
SMOOTH = int(__import__("os").environ.get("KF_SMOOTH", 30))


def complete_head(vol, head0_k, D, poses, frames, grid, log=print, depth_level=9, measured=None):
    """vol: the fused head (o-frame world). head0_k: head centre, Kinect space of the world frame.
    poses: {frame number: 4x4 frame o-space -> world}. frames: {frame number: dict with 'depth' (mm) or None}.
    Returns an o3d TriangleMesh with vertex colours, or None if there's too little to work with."""
    pc = vol.extract_point_cloud(weight_threshold=1.0).to_legacy()
    if len(pc.points) < 5000:
        return None
    pts = np.asarray(pc.points)
    keep = head_box(pts @ D.T, head0_k, below=0.26, above=0.19, half=0.18, depth=0.20)
    pc = pc.select_by_index(np.nonzero(keep)[0])
    pc = pc.voxel_down_sample(0.0015)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.008, max_nn=40))
    centre_o = D @ head0_k
    P = np.asarray(pc.points)
    N = np.asarray(pc.normals)
    flip = ((P - centre_o) * N).sum(1) < 0  # a head is roughly convex: normals point away from its centre
    N[flip] *= -1
    pc.normals = o3d.utility.Vector3dVector(N)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth_level, scale=1.1)
    v = np.asarray(mesh.vertices)
    vk = v @ D.T
    inside = head_box(vk, head0_k)
    # Poisson closes every opening, including the cut below the neck: drop made-up surface down there
    # (far from anything measured and below the chin). Up top, the made-up surface is the filled hair: kept.
    tree = o3d.geometry.KDTreeFlann(pc)
    far = np.array([tree.search_knn_vector_3d(p, 1)[2][0] for p in v]) > 0.006 ** 2
    low = (vk[:, 1] - head0_k[1]) < -0.10
    mesh.remove_vertices_by_mask(~inside | (far & low))
    v = np.asarray(mesh.vertices)

    # carve with what the Kinect saw past you
    nums = [n for n in sorted(poses) if frames.get(n) is not None]
    if len(nums) > 60:
        nums = nums[:: max(1, len(nums) // 60)]
    free = np.zeros(len(v), np.int32)
    seen = np.zeros(len(v), np.int32)
    for n in nums:
        depth = frames[n]
        Pi = np.linalg.inv(poses[n])
        q = v @ Pi[:3, :3].T + Pi[:3, 3]  # this frame's o-space
        z = q[:, 2]
        u = np.round(grid.cx + grid.f * q[:, 0] / z).astype(np.int64)
        w = np.round(grid.cy + grid.f * q[:, 1] / z).astype(np.int64)
        ok = (z > 0.3) & (u >= 0) & (u < grid.w) & (w >= 0) & (w < grid.h)
        raw = np.zeros(len(v), np.float32)
        raw[ok] = depth[w[ok], u[ok]] / 1000.0
        has = raw > 0  # 0 = the Kinect got nothing back there (dark hair): no evidence either way
        free += (has & (raw > z + 0.015)).astype(np.int32)
        seen += (has & (np.abs(raw - z) < 0.012)).astype(np.int32)
    if nums:
        air = (free >= 3) & (free > 2 * seen)
        mesh.remove_vertices_by_mask(air)
        log(f"  Hair: filled the gaps, then carved {air.mean() * 100:.0f}% away using {len(nums)} frames' view of the room")
    else:
        log("  Hair: filled the gaps (this scan has no room depth, so nothing could be carved; rescan for that)")
    # keep the main piece and colour it from the fused head
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters = np.asarray(clusters)
    if len(counts):
        mesh.remove_triangles_by_mask(clusters != int(np.argmax(counts)))
        mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) < 1000:
        return None
    if measured is not None and SNAP > 0:
        # Poisson rounds everything off a little. Where the normal build has real surface close by, put the
        # vertex back on it (full detail where you were measured); the made-up surface only fills real gaps.
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(measured))
        mv0 = np.asarray(mesh.vertices)
        cp = sc.compute_closest_points(o3d.core.Tensor(mv0.astype(np.float32)))["points"].numpy().astype(np.float64)
        d = np.linalg.norm(cp - mv0, axis=1)
        w = np.clip((SNAP + 0.002 - d) / 0.002, 0, 1)[:, None]  # full within SNAP, fading out over 2 mm
        mesh.vertices = o3d.utility.Vector3dVector(mv0 * (1 - w) + cp * w)
    cols = np.asarray(pc.colors)
    mv = np.asarray(mesh.vertices)
    idx = np.array([tree.search_knn_vector_3d(p, 1)[1][0] for p in mv])
    mesh.vertex_colors = o3d.utility.Vector3dVector(cols[idx])
    # The measured hair is noisy (a few mm either way per frame), which leaves the hair pitted. Real hair has no
    # detail the Kinect could resolve anyway, so smooth the dark parts and the filled-in parts, not the face.
    dark = cols[idx].mean(1) < DARK
    # never the face itself (dark skin or a dim room mustn't get smoothed): the front, below the forehead,
    # as seen at the start of the scan when you face the Kinect
    mk = mv @ D.T
    face = (mk[:, 2] < head0_k[2] - 0.02) & (mk[:, 1] < head0_k[1] + 0.05)
    dark &= ~face
    filled = np.array([tree.search_knn_vector_3d(p, 1)[2][0] for p in mv]) > 0.003 ** 2
    soft = dark | filled
    if soft.any():
        sm = o3d.geometry.TriangleMesh(mesh).filter_smooth_taubin(number_of_iterations=SMOOTH)
        w = soft.astype(float)
        # widen the blend by two rings so there's no step at the hairline
        f = np.asarray(mesh.triangles)
        for _ in range(2):
            nb = np.zeros(len(w))
            np.maximum.at(nb, f.ravel(), np.repeat(w[f].max(1), 3))
            w = np.maximum(w, 0.5 * nb)
        mv2 = mv * (1 - w[:, None]) + np.asarray(sm.vertices) * w[:, None]
        mesh.vertices = o3d.utility.Vector3dVector(mv2)
    mesh.compute_vertex_normals()
    return mesh
