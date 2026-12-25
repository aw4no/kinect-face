"""Reconstruct a synthetic spin and compare with the true surface."""
import os
import sys
import time

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kinectface.recon import reconstruct  # noqa: E402


def dist_to(mesh_v, mesh_f, pts):
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(mesh_v.astype(np.float32)), o3d.core.Tensor(mesh_f.astype(np.uint32)))
    return sc.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()


def main(folder):
    t0 = time.time()
    import pickle
    cache = os.path.join(folder, "_eval.pkl")
    if os.environ.get("REUSE") and os.path.exists(cache):
        full = o3d.io.read_triangle_mesh(os.path.join(folder, "face_full.ply")); small = full; info = pickle.load(open(cache, "rb"))
    else:
        full, small, info = reconstruct(folder, voxel=float(os.environ.get('KF_VOXEL', 0.002)), log=lambda s: print(s, flush=True))
        pickle.dump(info, open(cache, "wb"))
    gt = o3d.io.read_triangle_mesh(os.path.join(folder, "gt.ply"))
    R, c = info["R"], info["center"]
    gv = np.asarray(gt.vertices) * [-1, 1, -1] - c  # GT is in Kinect space; web = 180 deg about y
    gf = np.asarray(gt.triangles)
    rv = np.asarray(full.vertices)
    # the synthetic head wobbles a few mm, so align rigidly before measuring (standard for scan evaluation)
    head_top = gv[:, 1].max()
    sel = rv[:, 1] > head_top - 0.30  # head + neck
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rv[sel]))
    tgt = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(gv), o3d.utility.Vector3iVector(gf)).sample_points_uniformly(150000)
    tgt.estimate_normals()
    A = o3d.pipelines.registration.registration_icp(src, tgt, 0.02, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane()).transformation
    print(f"  alignment moved {np.linalg.norm(A[:3, 3]) * 1000:.1f} mm, rotated {np.degrees(np.arccos(np.clip((np.trace(A[:3, :3]) - 1) / 2, -1, 1))):.2f} deg")
    rv = rv @ A[:3, :3].T + A[:3, 3]
    full.vertices = o3d.utility.Vector3dVector(rv)
    acc = dist_to(gv, gf, rv[sel])
    # handedness: where did the one-sided red cheek bump end up?
    col = np.asarray(full.vertex_colors)
    red = (col[:, 0] > 0.70) & (col[:, 0] - col[:, 1] > 0.25) & (col[:, 2] < 0.55) & (rv[:, 1] > head_top - 0.25) & (rv[:, 1] < head_top - 0.10) & (np.abs(rv[:, 0] - (-0.0)) > 0.025)
    bump = (np.array([-0.052, -0.045, -0.066]) + [0.02, 0.06, 0.78]) * [-1, 1, -1] - c
    if red.sum() > 20:
        rc = rv[red].mean(0)
        same, mirrored = np.linalg.norm(rc - bump), np.linalg.norm(rc - bump * [-1, 1, 1])
        print(f"  cheek bump: {red.sum()} red vertices, {same * 1000:.0f} mm from the true side, {mirrored * 1000:.0f} mm from the mirrored side")
        mir = (same, np.linalg.norm(rc[0] - (-bump[0])))
    else:
        mir = (np.nan, np.nan)
    # completeness: GT points on the outer head surface, found by casting rays at GT from all around
    gtm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(gv), o3d.utility.Vector3iVector(gf))
    gtm.vertex_colors = gt.vertex_colors
    sp = gtm.sample_points_uniformly(200000)
    samp, scol = np.asarray(sp.points), np.asarray(sp.colors)
    keep = samp[:, 1] > head_top - 0.22
    samp, scol = samp[keep], scol[keep]
    # keep only points not buried inside another part: distance from GT surface along outward test
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(gtm))
    occ = sc.compute_occupancy(o3d.core.Tensor(samp.astype(np.float32)), nsamples=3).numpy()
    outer = samp[occ < 0.5]
    hair = scol[occ < 0.5].mean(1) < 0.3  # dark = hair (the synthetic hair colour)
    comp_d = dist_to(np.asarray(full.vertices), np.asarray(full.triangles), outer)
    # hair accuracy: recon points whose nearest true surface is hair
    tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(outer)))
    rv_sel = rv[sel]
    near_hair = np.array([hair[tree.search_knn_vector_3d(q, 1)[1][0]] for q in rv_sel[::7]])
    acc_hair = acc[::7][near_hair] if near_hair.any() else np.array([np.nan])
    print(f"\nRESULT  frames used {info['used']}, skipped {info['skipped']}, turn {info['turn']:.0f} deg, {time.time() - t0:.0f} s")
    print(f"accuracy  median {np.median(acc) * 1000:.2f} mm, 95% {np.percentile(acc, 95) * 1000:.2f} mm")
    print(f"handedness  cheek bump x: recon side {'OK' if mir[0] < 0.02 else 'WRONG'} (off by {mir[0] * 1000:.0f} mm)")
    print(f"completeness  {np.mean(comp_d < 0.004) * 100:.1f}% of the true head surface within 4 mm")
    print(f"hair  {np.mean(comp_d[hair] < 0.004) * 100:.1f}% of the true hair within 4 mm, "
          f"median error {np.nanmedian(acc_hair) * 1000:.2f} mm, 95% {np.nanpercentile(acc_hair, 95) * 1000:.2f} mm")
    print(f"glb triangles {len(small.triangles)}")
    return acc, mir, comp_d


if __name__ == "__main__":
    main(sys.argv[1])
