"""Where the Kinect's 1080p colour camera sits, learned from the SDK's own mapper.

While recording, scan.bat saves ~20k pairs (3D point in Kinect camera space, colour pixel it lands on), straight
from the Kinect's factory calibration (MapDepthFrameToColorSpace). Here we fit a normal camera model to them
(lens, position, rotation), so the build can project any 3D point into any saved photo, without the Kinect.
"""
import cv2
import numpy as np

SIZE = (1920, 1080)


def fit(X, uv, size=SIZE):
    """X: (N,3) Kinect camera-space metres. uv: (N,2) colour pixels. Returns a model dict (with 'err' in px)."""
    X = np.asarray(X, np.float64)
    uv = np.asarray(uv, np.float64)
    ok = np.isfinite(X).all(1) & np.isfinite(uv).all(1) & (X[:, 2] > 0.3)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    X, uv = X[ok], uv[ok]
    if len(X) > 20000:
        sel = np.random.default_rng(0).choice(len(X), 20000, replace=False)
        X, uv = X[sel], uv[sel]
    best = None
    # the Kinect's images can be mirrored ("selfie view"); a mirror isn't a camera rotation, so try both
    for mirror in (1.0, -1.0):
        Xm = (X * [mirror, 1, 1]).astype(np.float32)
        K0 = np.array([[1060.0, 0, size[0] / 2], [0, 1060.0, size[1] / 2], [0, 0, 1]])
        for flip in (False, True):  # start the solver looking forward and upside-down: one of them converges
            try:
                ok_, rvec, tvec = cv2.solvePnP(Xm, uv.astype(np.float32), K0, None, flags=cv2.SOLVEPNP_EPNP)
                if not ok_:
                    continue
                err, K, dist, rv, tv = cv2.calibrateCamera(
                    [Xm], [uv.astype(np.float32)], size, K0.copy(), np.zeros(5),
                    rvecs=[rvec], tvecs=[tvec],
                    flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_USE_EXTRINSIC_GUESS | cv2.CALIB_FIX_K3)
            except cv2.error:
                continue
            if best is None or err < best["err"]:
                best = dict(mirror=mirror, K=K, dist=dist.ravel(), rvec=rv[0].ravel(), tvec=tv[0].ravel(),
                            err=float(err))
            break
    if best is None:
        raise RuntimeError("could not fit the colour camera")
    return best


def project(model, X):
    """(N,3) Kinect camera space -> (N,2) colour pixels, and depth along the colour camera's axis."""
    X = np.asarray(X, np.float64) * [model["mirror"], 1, 1]
    uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3), model["rvec"], model["tvec"], model["K"], model["dist"])
    R, _ = cv2.Rodrigues(model["rvec"])
    zc = X @ R[2] + model["tvec"][2]
    return uv.reshape(-1, 2), zc


def centre(model):
    """Colour camera position in Kinect camera space."""
    R, _ = cv2.Rodrigues(model["rvec"])
    c = -R.T @ model["tvec"]
    return c * [model["mirror"], 1, 1]


def save(path, model):
    np.savez(path, **{k: np.asarray(v) for k, v in model.items()})


def load(path):
    with np.load(path) as f:
        return {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}
