#!/usr/bin/env python

##  hw11_skeleton.py

__version__   = '1.0.0'
__author__    = "Aditya Abhang (aabhang@purdue.edu)"
__date__      = '2026-December-04'


__doc__ = '''
    hw11_skeleton.py

    This is the skeleton for Homework 11 of ECE 661, Computer Vision, Fall 2026.

    Rename this file to hw11_<FirstName><LastName>.py before you submit it.

    In Lectures 24, 25 and 26 we studied two-view reconstruction, dense stereo
    matching with SGM, and optimal subspaces for classification.  This
    homework applies all three to Google Earth renderings of downtown Chicago.

        Task 1    rectification and reconstruction: F by RANSAC and by a
                  geometric cost, rectification with the given Loop and Zhang
                  program (LoopAndZhang.zip) and with rectify_hz(),
                  triangulation, and the projective -> affine -> metric
                  restoration
        Task 2    dense matching of a rectified pair with SGM, the left-right
                  check, and the height of Marina City from the disparities
        Task 3    PCA and LDA on nine buildings seen from 24 headings
        Bonus     an autoencoder and a VAE on the same buildings (PyTorch)

    Libraries:  numpy, scipy, Pillow, matplotlib (torch for the bonus).
                scipy.optimize.least_squares, np.linalg.svd / eigh / cholesky
                and scipy.ndimage.median_filter are fine.  Not allowed:
                cv2.findFundamentalMat, cv2.stereoRectify(Uncalibrated),
                cv2.triangulatePoints, cv2.StereoSGBM / StereoBM,
                cv2.PCACompute, sklearn.decomposition,
                sklearn.discriminant_analysis, skimage.

    The functions under "Given helpers" are already written; do not change
    them.  Fill in every place marked TODO and delete the NotImplementedError.
    Run check_setup() first: it checks that the data are where this file
    expects them and prints the versions your README asks for.  The functions
    task1() ... task3() and bonus() print the numbers of each task by calling
    your functions; add to them as you like, and make the figures the handout
    asks for.

    Keep the work inside functions and the calls behind the __main__ guard
    at the bottom.  The grader may import this file on a machine with no
    display and no data.

    Usage:      python hw11_skeleton.py [data_dir]
                data_dir defaults to hw11_data.  Build and run LoopAndZhang.zip
                first (see its README.md); task1() reads its H.txt and Hp.txt
                from LZ_OUT.
    Requires:   numpy, scipy, Pillow, matplotlib (and torch for the bonus)

    Course policy on AI assistants applies to this file.  Your report opens
    with an "AI Usage: XX%" line, and any function here generated entirely by
    an AI assistant must say so in its docstring.
'''

import os
import sys
import time

import numpy as np

##  --------------------------------------------------------------------------
##  Paths.  Keep the data path here at the top; main() lets a data_dir on the
##  command line replace DATA_DIR.
##  --------------------------------------------------------------------------

DATA_DIR = "hw11_data"
LZ_OUT = os.path.join("LoopAndZhang", "build", "out")   # where LoopAndZhang.zip wrote H.txt and Hp.txt
FIG_DIR = "figures"                                      # the PNGs of the report
FILES = ["oblique_A.png", "oblique_B.png", "camera.txt", "matches_AB.txt", "points_AB.txt",
         "vanishing_points.txt", "rect_A.png", "rect_C.png", "rect_camera.txt", "check_disparities.txt",
         "probes.txt", "river_mask.png", "buildings/marina_west_h000.png"]
FT = 0.3048                 # meters per foot (Google Earth reports the eye altitude in feet)
BUILDINGS = ["marina_west", "marina_east", "wabash_330", "green_roof", "white_south", "dark_north",
             "white_southeast", "glass_west", "blue_southwest"]


##  ============================================================================
##  Given helpers
##  ============================================================================

def load_gray(name, data_dir=None):
    """A picture of hw11_data/ as a 2-D float array in [0, 1]."""
    from PIL import Image
    return np.asarray(Image.open(os.path.join(data_dir or DATA_DIR, name)).convert("L"), float) / 255.0


def load_points(name, data_dir=None):
    """The rows of numbers of a text file of hw11_data/ ('#' lines are comments), always 2-D."""
    return np.loadtxt(os.path.join(data_dir or DATA_DIR, name), comments="#", ndmin=2)


def load_camera(data_dir=None):
    """camera.txt as a dict {name: value}."""
    out = {}
    with open(os.path.join(data_dir or DATA_DIR, "camera.txt")) as fh:
        for line in fh:
            line = line.split("#")[0].split()
            if len(line) >= 2:
                out[line[0]] = float(line[1])
    return out


def load_keyvalue(name, data_dir=None):
    """A 'key value ...' text file as a dict; a key that appears on several lines (R_rect) becomes a matrix."""
    out = {}
    with open(os.path.join(data_dir or DATA_DIR, name)) as fh:
        for line in fh:
            line = line.split("#")[0].split()
            if len(line) >= 2:
                out.setdefault(line[0], []).append([float(v) for v in line[1:]])
    return {k: (float(v[0][0]) if len(v) == 1 and len(v[0]) == 1 else np.array(v)) for k, v in out.items()}


def camera_K(cam):
    """K of the rendering camera: square pixels, no skew, principal point at the center, f = (W / 2) / tan(fov / 2)."""
    W, H = cam["image_width_px"], cam["image_height_px"]
    f = W / 2 / np.tan(np.radians(cam["horizontal_fov_deg"]) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def camera_R(heading_deg, tilt_deg):
    """World (X east, Y north, Z up) to camera (x right, y down, z forward), as in Homework 10."""
    h, t = np.radians(heading_deg), np.radians(tilt_deg)
    fwd_h = np.array([np.sin(h), np.cos(h), 0.0])
    d = np.cos(t) * np.array([0, 0, -1.0]) + np.sin(t) * fwd_h
    right = np.array([np.cos(h), -np.sin(h), 0.0])
    return np.vstack([right, np.cross(d, right), d])


def latlon_to_xy(cam, lat, lon):
    """East and north offsets in meters of (lat, lon) from the origin of camera.txt."""
    p = np.radians(cam["origin_lat_deg"])
    m_lat = 111132.954 - 559.822 * np.cos(2 * p) + 1.175 * np.cos(4 * p)
    m_lon = 111412.84 * np.cos(p) - 93.5 * np.cos(3 * p)
    return np.array([(lon - cam["origin_lon_deg"]) * m_lon, (lat - cam["origin_lat_deg"]) * m_lat])


def camera_pose(cam, tag):
    """(R, C) of the view tag ('A', 'B' or 'C') from camera.txt, as in Homework 10."""
    R = camera_R(cam[tag + "_heading_deg"], cam[tag + "_tilt_deg"])
    xy = latlon_to_xy(cam, cam[tag + "_lat_deg"], cam[tag + "_lon_deg"]) - cam[tag + "_range_m"] * R[2][:2]
    return R, np.array([xy[0], xy[1], cam[tag + "_eye_alt_ft"] * FT])


def projection_matrix(K, R, C):
    """P = K R [I | -C]."""
    return K @ np.hstack([R, -(R @ C)[:, None]])


def skew(a):
    """[a]x, the matrix with [a]x b = a x b."""
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def hom(p):
    """(n, 2) pixels -> (n, 3) homogeneous."""
    return np.column_stack([p, np.ones(len(p))])


def dehom(X):
    """(n, 4) homogeneous world points -> (n, 3)."""
    return X[:, :3] / X[:, 3:]


def project(P, X):
    """The pixels (n, 2) of the homogeneous world points X (n, 4) in the camera P."""
    h = X @ P.T
    return h[:, :2] / h[:, 2:]


def apply_h(H, p):
    """The 3x3 homography H applied to the pixels p (n, 2)."""
    q = hom(p) @ H.T
    return q[:, :2] / q[:, 2:]


def normalize_points(p):
    """Hartley normalization: homogeneous points (n, 3) with centroid 0 and mean distance sqrt(2), and T."""
    c = p.mean(axis=0)
    s = np.sqrt(2) / np.linalg.norm(p - c, axis=1).mean()
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return hom(p) @ T.T, T


def fundamental_8point(xA, xB):
    """The normalized 8-point algorithm of Homework 10: xB^T F xA = 0, rank 2, unit Frobenius norm, F[2, 2] >= 0."""
    a, TA = normalize_points(xA)
    b, TB = normalize_points(xB)
    A = np.column_stack([b[:, [0]] * a, b[:, [1]] * a, a])
    F = np.linalg.svd(A)[2][-1].reshape(3, 3)
    U, s, Vt = np.linalg.svd(F)
    F = TB.T @ (U @ np.diag([s[0], s[1], 0]) @ Vt) @ TA
    F /= np.linalg.norm(F)
    return F if F[2, 2] >= 0 else -F


def epipolar_distances(F, xA, xB):
    """(dA, dB): the distance in pixels of each xA from its epipolar line F^T xB, and of each xB from F xA."""
    ha, hb = hom(xA), hom(xB)
    lB = ha @ F.T
    lA = hb @ F
    dB = np.abs(np.sum(lB * hb, 1)) / np.hypot(lB[:, 0], lB[:, 1])
    dA = np.abs(np.sum(lA * ha, 1)) / np.hypot(lA[:, 0], lA[:, 1])
    return dA, dB


def epipoles(F):
    """(e_A, e_B) as unit 3-vectors: F e_A = 0, F^T e_B = 0."""
    return np.linalg.svd(F)[2][-1], np.linalg.svd(F.T)[2][-1]


def F_angle(F, G):
    """The angle in degrees between F and G as unit vectors of R^9, up to sign."""
    c = abs(np.sum(F * G)) / np.linalg.norm(F) / np.linalg.norm(G)
    return float(np.degrees(np.arccos(min(1.0, c))))


def F_from_cameras(PA, PB, CA):
    """F_cam of Homework 10: [e_B]x P_B P_A^+, unit norm, F[2, 2] >= 0."""
    eB = PB @ np.append(CA, 1)
    F = skew(eB) @ PB @ np.linalg.pinv(PA)
    F /= np.linalg.norm(F)
    return F if F[2, 2] >= 0 else -F


def canonical_cameras(F):
    """P = [I | 0] and P' = [[e']x F | e'], with e' the epipole of the second picture."""
    eA, eB = epipoles(F)
    return np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([skew(eB) @ F, eB[:, None]])


def camera_center(P):
    """The center of the camera P, dehomogenized."""
    c = np.linalg.svd(P)[2][-1]
    return c[:3] / c[3]


def fit_residual(X, Xtrue, kind):
    """RMS distance (m) between Xtrue (n, 3) and the best similarity ('similarity', a reflection allowed) or
    affine ('affine') map of the reconstructed points X (n, 3)."""
    if kind == "affine":
        A = np.column_stack([X, np.ones(len(X))])
        M = np.linalg.lstsq(A, Xtrue, rcond=None)[0]
        r = A @ M - Xtrue
    else:
        ms, md = X.mean(0), Xtrue.mean(0)
        S, Dd = X - ms, Xtrue - md
        U, s, Vt = np.linalg.svd(Dd.T @ S / len(X))
        R = U @ Vt
        c = s.sum() / ((S ** 2).sum() / len(X))
        r = (c * S @ R.T + md) - Xtrue
    return float(np.sqrt((r ** 2).sum(1).mean()))


def warp(img, H, size):
    """The picture img (H x W or H x W x 3) mapped by the homography H into a frame of size (width, height)."""
    from scipy.ndimage import map_coordinates
    W, Hh = size
    yy, xx = np.mgrid[0:Hh, 0:W]
    q = np.linalg.inv(H) @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    q = q[:2] / q[2]
    chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    out = [map_coordinates(c, [q[1].reshape(Hh, W), q[0].reshape(Hh, W)], order=1, cval=0) for c in chans]
    return out[0] if img.ndim == 2 else np.stack(out, -1)


def check_score(d, chk):
    """(within 1 px, within 2 px, fraction of check points with a disparity): the disparity map d (invalid
    pixels < 0) at the check points of check_disparities.txt (rows x, y, disparity)."""
    i, j = np.round(chk[:, 1]).astype(int), np.round(chk[:, 0]).astype(int)
    v = d[i, j]
    has = v >= 0
    e = np.abs(v[has] - chk[has, 2])
    return float((e <= 1).mean()), float((e <= 2).mean()), float(has.mean())


def show_disparity(ax, d, dmin=24, dmax=112, title=""):
    """Shows the disparity map d on the matplotlib axis ax, invalid pixels (< 0) in white."""
    ax.imshow(np.where(d >= 0, d, np.nan), cmap="turbo", vmin=dmin, vmax=dmax)
    ax.set_title(title)
    ax.axis("off")


def load_buildings(data_dir=None):
    """The 216 crops as rows of X (gray, 24 x 48 vectorized to 1152 values, unit length), the labels y (0..8, in
    the order of BUILDINGS) and the headings h (degrees)."""
    from PIL import Image
    X, y, h = [], [], []
    for c, b in enumerate(BUILDINGS):
        for hd in range(0, 360, 15):
            img = Image.open(os.path.join(data_dir or DATA_DIR, "buildings", "%s_h%03d.png" % (b, hd))).convert("L")
            v = np.asarray(img, float).ravel()
            X.append(v / np.linalg.norm(v))
            y.append(c)
            h.append(hd)
    return np.array(X), np.array(y), np.array(h)


def toy_two_class(n=200, seed=0):
    """Two long, parallel clouds in the plane, separated along their short axis (Fig. 13 of the tutorial):
    X (2n, 2) and y (2n,)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 2)) * [5.0, 0.4] + [0, 1.0]
    b = rng.normal(size=(n, 2)) * [5.0, 0.4] + [0, -1.0]
    th = np.radians(30)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return np.vstack([a, b]) @ R.T, np.r_[np.zeros(n, int), np.ones(n, int)]


def timed(fn, *args, repeat=1, **kw):
    """(result of fn(*args, **kw), median running time in seconds over repeat runs)."""
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn(*args, **kw)
        ts.append(time.perf_counter() - t)
    return out, float(np.median(ts))


def check_setup():
    """Prints the versions the README asks for and checks the data folder."""
    import platform
    import scipy
    import PIL
    import matplotlib
    try:
        import torch
        tv = torch.__version__
    except ImportError:
        tv = "not installed (needed only for the bonus)"
    print("  Python %s | NumPy %s | SciPy %s | Pillow %s | Matplotlib %s | PyTorch %s" % (
        platform.python_version(), np.__version__, scipy.__version__, PIL.__version__, matplotlib.__version__, tv))
    for f in FILES:
        p = os.path.join(DATA_DIR, f)
        print("  %-40s %s" % (p, "ok" if os.path.exists(p) else "MISSING"))


def rectify_hz(F, xA, xB, shape):
    """Given: the rectification of Lecture 24.  H' = G R T for picture B; H = H_A H' M for picture A with
    M = [e']x F + e' (1, 1, 1)^T and H_A from the least-squares a, b, c (Hartley and Zisserman, Sec. 11.12);
    both framed by frame_pair().  Returns (H, H', (frame width, frame height))."""
    H, W = shape
    eA, eB = epipoles(F)
    eB = eB / eB[2]
    T = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1.0]])
    e = T @ eB
    th = np.arctan2(e[1], e[0])
    c, s = np.cos(-th), np.sin(-th)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    f = (R @ e)[0]
    G = np.array([[1, 0, 0], [0, 1, 0], [-1 / f, 0, 1.0]])
    Hb = G @ R @ T
    M = skew(eB) @ F + np.outer(eB, [1, 1, 1])
    H0 = Hb @ M
    a = hom(xA) @ H0.T
    a = a[:, :2] / a[:, 2:]
    b = hom(xB) @ Hb.T
    b = b[:, :2] / b[:, 2:]
    abc = np.linalg.lstsq(np.column_stack([a, np.ones(len(a))]), b[:, 0], rcond=None)[0]
    HA = np.array([[abc[0], abc[1], abc[2]], [0, 1, 0], [0, 0, 1.0]])
    Ha = HA @ H0
    return frame_pair(Ha, Hb, shape)


def frame_pair(Ha, Hb, shape):
    """Given: one translation for both (the same vertical offset) so that both rectified pictures fit one frame."""
    H, W = shape
    cor = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    allc = []
    for Hx in (Ha, Hb):
        q = hom(cor) @ Hx.T
        allc.append(q[:, :2] / q[:, 2:])
    allc = np.vstack(allc)
    Tsh = np.array([[1, 0, -allc[:, 0].min()], [0, 1, -allc[:, 1].min()], [0, 0, 1.0]])
    size = (int(np.ceil(allc[:, 0].max() - allc[:, 0].min())), int(np.ceil(allc[:, 1].max() - allc[:, 1].min())))
    return Tsh @ Ha, Tsh @ Hb, size


def rectification_distortion(H, shape):
    """Given: the angle (degrees) between the images of the picture's horizontal and vertical midlines, and their
    length ratio divided by the picture's (w - 1)/(h - 1): 90 and 1 for no distortion (as in Loop and Zhang)."""
    h, w = shape
    p = np.array([[(w - 1) / 2, 0], [w - 1, (h - 1) / 2], [(w - 1) / 2, h - 1], [0, (h - 1) / 2]], float)
    q = apply_h(H, p)
    x, y = q[1] - q[3], q[2] - q[0]
    ang = np.degrees(np.arccos(abs(x @ y) / np.linalg.norm(x) / np.linalg.norm(y)))
    return float(ang), float((np.linalg.norm(x) / np.linalg.norm(y)) / ((w - 1) / (h - 1)))


##  ----- given for the bonus (PyTorch) -----

def make_autoencoder(p, variational=False):
    """AutoEncoder(p, variational): 1 x 48 x 24 -> two strided convolutions -> p numbers (2p for the VAE: mu and
    log sigma^2) -> a linear layer and two transposed convolutions -> 1 x 48 x 24."""
    import torch
    import torch.nn as nn

    class AutoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.p, self.variational = p, variational
            self.enc = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                     nn.Flatten(), nn.Linear(32 * 12 * 6, 2 * p if variational else p))
            self.dec = nn.Sequential(nn.Linear(p, 32 * 12 * 6), nn.ReLU(), nn.Unflatten(1, (32, 12, 6)),
                                     nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose2d(16, 1, 4, 2, 1))

        def encode(self, x):
            z = self.enc(x)
            return (z[:, :self.p], z[:, self.p:]) if self.variational else (z, None)

        def forward(self, x):
            mu, logvar = self.encode(x)
            if self.variational:
                z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)     # the reparameterization trick
            else:
                z = mu
            return self.dec(z), mu, logvar

    return AutoEncoder()


def train_autoencoder(X, train, p, variational=False, epochs=300, kl_weight=1e-3, seed=0):
    """Trains make_autoencoder(p, variational) on the crops X[train] (each scaled to a maximum of 1) with Adam,
    learning rate 1e-3, full batch; the loss is the mean squared reconstruction error, plus kl_weight times the
    KL divergence from N(0, I) for the VAE.  Returns (the network, the codes mu of all crops (n, p), the final loss)."""
    import torch
    torch.manual_seed(seed)
    imgs = torch.tensor(X.reshape(-1, 1, 48, 24), dtype=torch.float32)
    imgs = imgs / imgs.amax(dim=(1, 2, 3), keepdim=True)
    net = make_autoencoder(p, variational)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    xt = imgs[torch.tensor(train)]
    for _ in range(epochs):
        rec, mu, lv = net(xt)
        loss = ((rec - xt) ** 2).mean()
        if variational:
            loss = loss + kl_weight * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        codes = net.encode(imgs)[0].numpy()
    return net, codes, float(loss.item())


##  ============================================================================
##  Task 1: rectification and reconstruction
##  ============================================================================

def ransac_fundamental(xA, xB, n_iter=2000, thr=1.5, seed=0):
    """F by RANSAC: n_iter samples of 8 distinct matches, each rng.choice(len(xA), 8, replace=False) with
    rng = np.random.default_rng(seed), and fundamental_8point on each.  An inlier has the larger of its two
    epipolar distances below thr.  Keep the first sample with the most inliers and refit on its inliers.
    Returns (F, inliers), inliers a boolean array for the refit F."""
    ##  TODO
    #raise NotImplementedError
    rng = np.random.default_rng(seed)
    n = len(xA)

    best_inliers = None
    max_inliers = -1

    def get_inliers(F):
        
        dA, dB = epipolar_distances(F, xA, xB)
        return np.maximum(dA, dB) < thr

    for _ in range(n_iter):
        idx = rng.choice(n, 8, replace=False)
        F_cand = fundamental_8point(xA[idx], xB[idx])
        
        inliers = get_inliers(F_cand)
        count = np.sum(inliers)

        if count > max_inliers:
            max_inliers = count
            best_inliers = inliers

    F_refit = fundamental_8point(xA[best_inliers], xB[best_inliers])
    final_inliers = get_inliers(F_refit)
    
    return F_refit, final_inliers

def triangulate(P1, P2, xA, xB):
    """The world points (n, 4, homogeneous) of the pixel pairs: for each pair the 4 x 4 system A X = 0 of Lecture 24
    (two rows from each picture), X the right singular vector of the smallest singular value."""
    ##  TODO
    #raise NotImplementedError
    n = xA.shape[0]
    X_hom = np.zeros((n, 4))

    for i in range(n):
        u1, v1 = xA[i]
        u2, v2 = xB[i]

        A = np.array([
            u1 * P1[2] - P1[0],
            v1 * P1[2] - P1[1],
            u2 * P2[2] - P2[0],
            v2 * P2[2] - P2[1]
        ])

        _, _, Vt = np.linalg.svd(A)
        X_hom[i] = Vt[-1]

    return X_hom

def refine_fundamental(F, xA, xB):
    """Levenberg-Marquardt (scipy.optimize.least_squares, method='lm') on the 12 entries of P', P = [I | 0] fixed,
    starting from canonical_cameras(F) with P' divided by its norm.  Every evaluation normalizes the 12 numbers to
    unit Frobenius norm (so that the optimizer cannot lower the error by rescaling P'), triangulates the points with
    the current cameras and returns the reprojection residuals in both pictures.
    Returns (F_refined (unit norm, F[2, 2] >= 0), P'_refined (unit norm), RMS reprojection error before, RMS after),
    the RMS over the points of the 2-D error vectors.  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO: F = [p'_4]x M' for P' = [M' | p'_4].
    #raise NotImplementedError
    from scipy.optimize import least_squares
    xA = np.asarray(xA, dtype=np.float64)
    xB = np.asarray(xB, dtype=np.float64)

    P1, P2_init = canonical_cameras(F)
    P2_init = P2_init / np.linalg.norm(P2_init)

    def residuals(p):
        P2 = (p / np.linalg.norm(p)).reshape(3, 4)
        X = triangulate(P1, P2, xA, xB)
        return np.concatenate([project(P1, X) - xA, project(P2, X) - xB]).ravel()

    def rms(r):
        return float(np.sqrt((r.reshape(-1, 2) ** 2).sum(1).mean()))

    rms_before = rms(residuals(P2_init.ravel()))
    sol = least_squares(residuals, P2_init.ravel(), method="lm")
    P2_ref = (sol.x / np.linalg.norm(sol.x)).reshape(3, 4)
    rms_after = rms(sol.fun)

    F_ref = skew(P2_ref[:, 3]) @ P2_ref[:, :3]
    F_ref /= np.linalg.norm(F_ref)
    if F_ref[2, 2] < 0:
        F_ref = -F_ref
    return F_ref, P2_ref, rms_before, rms_after


def plane_at_infinity(P1, P2, vA, vB):
    """The three vanishing-point pairs (vA[i], vB[i], homogeneous 3-vectors) triangulated as points X_inf (3, 4),
    and the plane pi through them, scaled to pi[3] = 1.  Returns (pi, X_inf)."""
    ##  TODO
    #raise NotImplementedError
    X_inf = np.zeros((3, 4))

    for i in range(3):
        xA, yA, wA = vA[i]
        xB, yB, wB = vB[i]

        A = np.vstack([
            xA * P1[2, :] - wA * P1[0, :],
            yA * P1[2, :] - wA * P1[1, :],
            xB * P2[2, :] - wB * P2[0, :],
            yB * P2[2, :] - wB * P2[1, :],
        ])

        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        X_inf[i] = X / np.linalg.norm(X)  

    _, _, Vt_pi = np.linalg.svd(X_inf)
    pi = Vt_pi[-1]

    pi = pi / pi[3]

    return pi, X_inf

def metric_homography(P, K):
    """With P = [M | m] the first camera after the affine step: L L^T = (M^T w M)^-1, w = (K K^T)^-1, L by
    Cholesky; returns the 4 x 4 H_m = [L^-1 0; 0 1] that is applied to the points (cameras: P H_m^-1)."""
    ##  TODO
    #raise NotImplementedError
    M = P[:, :3]

    K_inv = np.linalg.inv(K)
    w = K_inv.T @ K_inv

    Mt_w_M = M.T @ w @ M
    A = np.linalg.inv(Mt_w_M)
    A = 0.5 * (A + A.T)
    L = np.linalg.cholesky(A)

    L_inv = np.linalg.inv(L)
    H_m = np.eye(4, dtype=P.dtype)
    H_m[:3, :3] = L_inv

    return H_m

##  ============================================================================
##  Task 2: SGM
##  ============================================================================

DIRS8 = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]   # r = (dy, dx)


def census(img, w=7):
    """(H, W, w*w - 1) booleans: neighbor > center over the w x w window, the picture padded by repeating its border."""
    ##  TODO
    #raise NotImplementedError
    h, w_img = img.shape[:2]
    pad = w // 2
    padded = np.pad(img, pad_width=pad, mode="edge")
    flat = np.lib.stride_tricks.sliding_window_view(padded, (w, w)).reshape(h, w_img, w * w)
    neighbors = np.delete(flat, pad * w + pad, axis=-1)      
    return neighbors > img[..., np.newaxis]

def cost_volume(L, R, dmin, dmax, w=7):
    """C (H, W, dmax - dmin), float32: the number of differing census bits of L(y, x) and R(y, x - d),
    d = dmin + k; the number of bits (48 for w = 7) where x - d < 0.  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO: loop over d, not over the pixels.
    #raise NotImplementedError
    cL, cR = census(L, w), census(R, w)
    H, W, nbits = cL.shape
    C = np.full((H, W, dmax - dmin), nbits, np.float32)      
    for k, d in enumerate(range(dmin, dmax)):
        C[:, d:, k] = (cL[:, d:] != cR[:, :W - d]).sum(-1)
    return C

def sgm_direction(C, r, P1, P2):
    """L_r(p, d) = C(p, d) + min(L_r(p - r, d), L_r(p - r, d +- 1) + P1, min_i L_r(p - r, i) + P2)
    - min_k L_r(p - r, k), Eq. (11) of the tutorial, along r = (dy, dx); L_r = C where p - r is off the picture.  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO: a whole row or column of pixels per step.
    #raise NotImplementedError
    dy, dx = r
    if dy == 0:    
        return sgm_direction(C.transpose(1, 0, 2), (dx, 0), P1, P2).transpose(1, 0, 2)
    H, W, D = C.shape
    L = C.astype(np.float32)                                 
    xp = np.arange(W) - dx
    ok = (xp >= 0) & (xp < W)
    for y in (range(1, H) if dy > 0 else range(H - 2, -1, -1)):
        prev = L[y - dy, xp[ok]]                              
        m = prev.min(1, keepdims=True)
        best = np.minimum(prev, m + P2)
        best[:, 1:] = np.minimum(best[:, 1:], prev[:, :-1] + P1)
        best[:, :-1] = np.minimum(best[:, :-1], prev[:, 1:] + P1)
        L[y, ok] = C[y, ok] + best - m
    return L

def sgm(C, P1, P2, dirs=DIRS8):
    """S(p, d), the sum of sgm_direction over the directions dirs, Eq. (12)."""
    ##  TODO
    #raise NotImplementedError
    s = np.zeros_like(C, dtype=np.float32)
    for r in dirs:
        L_r = sgm_direction(C, r, P1, P2)
        s += L_r
    return s
    

def lr_check(dL, dR, tol=1):
    """Booleans (H, W): True where q = p - (dL(p), 0) is in the picture and |dL(p) - dR(q)| <= tol, Eq. (14).  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO
    #raise NotImplementedError
    H, W = dL.shape
    yy, xx = np.indices((H, W))
    q = xx - dL.astype(int)                                  
    ok = (q >= 0) & (q < W)                                   
    out = np.zeros((H, W), bool)
    out[ok] = np.abs(dL[ok] - dR[yy[ok], q[ok]]) <= tol
    return out

def disparity_to_world(x, y, d, rc, R_A, C_A):
    """The world point (3,) of the pixel (x, y) of rect_A with disparity d: Z = f B / d, the point
    Z ((x - cx)/f, (y - cy)/f, 1) of the rectified camera, then X = C_A + R_A^T R_rect^T X_rect in the world.
    rc = load_keyvalue('rect_camera.txt')."""
    ##  TODO
    #raise NotImplementedError
    f, cx, cy, B = rc["f_px"], rc["cx_px"], rc["cy_px"], rc["baseline_m"]
    Z = f * B / d
    X_rect = Z * np.array([(x - cx) / f, (y - cy) / f, 1.0])
    return C_A + R_A.T @ rc["R_rect"].T @ X_rect

##  ============================================================================
##  Task 3: optimal subspaces
##  ============================================================================

def pca_gram(X, K):
    """PCA of the rows of X with the N x N trick of Sec. 3.1 of the tutorial.  Returns (m, W, lam): the mean (d,),
    the K unit eigenvectors as columns (d, K) in order of decreasing eigenvalue, and all N eigenvalues of Z^T Z.  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO
    #raise NotImplementedError
    m = X.mean(0)
    Z = (X - m).T                                             
    lam, U = np.linalg.eigh(Z.T @ Z)                          
    lam, U = lam[::-1], U[:, ::-1]                            
    W = Z @ U[:, :K]
    return m, W / np.linalg.norm(W, axis=0), lam

def lda_yuyang(X, y, K):
    """Yu and Yang's direct LDA.  Returns (m, W, ev): the mean (d,), K directions as columns (d, K), and the
    eigenvalues of Z^T S_W Z in increasing order.  Never form or invert a d x d matrix.  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO: S_B = B B^T with the columns sqrt(N_c) (m_c - m); work with B^T B (C x C).
    #raise NotImplementedError
    m = X.mean(0)
    cs = np.unique(y)
    mc = np.array([X[y == c].mean(0) for c in cs])
    B = np.column_stack([np.sqrt((y == c).sum()) * (mc[i] - m) for i, c in enumerate(cs)])
    lb, Ub = np.linalg.eigh(B.T @ B)                         
    keep = lb > 1e-10 * lb.max()                             
    Y = B @ Ub[:, keep] / np.sqrt(lb[keep])                  
    Z = Y / np.sqrt(lb[keep])                                
    G = Z.T @ (X - mc[np.searchsorted(cs, y)]).T             
    ev, V = np.linalg.eigh(G @ G.T)                         
    return m, Z @ V[:, :K], ev

def lda_two_class(X, y):
    """Two classes with S_W invertible: (mean (d,), the unit direction S_W^-1 (m_1 - m_0) as a (d, 1) column).  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO
    #raise NotImplementedError
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    D = np.vstack([X[y == 0] - m0, X[y == 1] - m1])
    w = np.linalg.solve(D.T @ D, m1 - m0)                    
    return X.mean(0), (w / np.linalg.norm(w))[:, None]

def nn_classify(Ftr, ytr, Fte):
    """The label of the nearest training feature (Euclidean) for each row of Fte.  [Generated entirely by an AI assistant (Claude).]"""
    ##  TODO
    #raise NotImplementedError
    return ytr[((Fte[:, None] - Ftr[None]) ** 2).sum(-1).argmin(1)]

##  ============================================================================
##  The tasks
##  ============================================================================

def task1():
    """Task 1: (a) RANSAC and the refinement, (b) rectification, (c) the projective reconstruction, (d) affine
    and metric."""
    cam = load_camera()
    K = camera_K(cam)
    (RA, CA), (RB, CB) = camera_pose(cam, "A"), camera_pose(cam, "B")
    PA, PB = projection_matrix(K, RA, CA), projection_matrix(K, RB, CB)
    Fcam = F_from_cameras(PA, PB, CA)
    M = load_points("matches_AB.txt")
    xA, xB = M[:, :2], M[:, 2:4]
    F, inl = ransac_fundamental(xA, xB)
    xa, xb = xA[inl], xB[inl]
    Fr, P2, r0, r1 = refine_fundamental(F, xa, xb)
    print("Task 1(a) %d inliers of %d; angle to F_cam %.4f deg; LM: RMS %.4f -> %.4f px, angle %.4f deg"
          % (inl.sum(), len(xA), F_angle(F, Fcam), r0, r1, F_angle(Fr, Fcam)))
    import matplotlib
    matplotlib.use("Agg")                     
    import matplotlib.pyplot as plt
    os.makedirs(FIG_DIR, exist_ok=True)
    for name, G in (("F (RANSAC)", F), ("F (refined)", Fr)):
        dA, dB = epipolar_distances(G, xa, xb)
        print("   %s =\n%s\n   mean distance A %.2f px, B %.2f px" % (name, sci(G), dA.mean(), dB.mean()))

    ##  1(a): the ten points of points_AB.txt, judged on the other 307 inliers.
    T = load_points("points_AB.txt")[:10]
    tA, tB = T[:, :2], T[:, 2:4]
    near = np.linalg.norm(xa[:, None] - tA[None], axis=2).min(1)
    other = near > 0.05                        # ponytail: the ten are inliers too; match them by position
    F10 = fundamental_8point(tA, tB)
    F10r = refine_fundamental(F10, tA, tB)[0]
    for name, G in (("linear", F10), ("refined", F10r)):
        d = np.concatenate(epipolar_distances(G, xa[other], xb[other]))
        print("Task 1(a) 10 points, %-7s on the other %d inliers: mean %.2f px, max %.2f px; angle to F_cam %.2f deg"
              % (name, other.sum(), d.mean(), d.max(), F_angle(G, Fcam)))

    ##  1(b): H and H' written by LoopAndZhang.zip (./main oblique_A.png oblique_B.png matches_AB.txt out).
    dy0 = np.abs(xa[:, 1] - xb[:, 1])
    print("Task 1(b) before rectification |y_A - y_B| mean %.2f, max %.2f px" % (dy0.mean(), dy0.max()))
    methods = [("Hartley-Zisserman", rectify_hz(Fr, xa, xb, (693, 1280))[:2])]
    if os.path.exists(os.path.join(LZ_OUT, "H.txt")):
        LA, LB = np.loadtxt(os.path.join(LZ_OUT, "H.txt")), np.loadtxt(os.path.join(LZ_OUT, "Hp.txt"))
        methods.insert(0, ("Loop-Zhang", (LA, LB)))
    else:
        print("Task 1(b) %s/H.txt not found: build and run LoopAndZhang.zip first (see its README.md)" % LZ_OUT)
    for name, (H, Hp) in methods:
        dy = np.abs(apply_h(H, xa)[:, 1] - apply_h(Hp, xb)[:, 1])
        dA, dB = rectification_distortion(H, (693, 1280)), rectification_distortion(Hp, (693, 1280))
        print("Task 1(b) %-17s |y_A - y_B| mean %.3f, max %.3f px; distortion A %.2f deg, %.3f; B %.2f deg, %.3f"
              % (name, dy.mean(), dy.max(), *dA, *dB))
        eA, eB = epipoles(Fr)
        hA, hB = H @ eA, Hp @ eB
        print("   H =\n%s\n   H' =\n%s\n   epipoles after: A %s, B %s"
              % (sci(H), sci(Hp), sci(hA / np.linalg.norm(hA)), sci(hB / np.linalg.norm(hB))))
        rectified_figure(H, Hp, xa, xb, name, plt)
    report = os.path.join(LZ_OUT, "report.txt")
    if os.path.exists(report):
        z = [ln for ln in open(report) if ln.startswith("z =")]
        print("Task 1(b) Loop-Zhang %s" % (z[0].strip() if z else "z not found in report.txt"))

    ##  1(c): the projective reconstruction.
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    X = triangulate(P1, P2, xa, xb)
    Xt = dehom(triangulate(PA, PB, xa, xb))
    err = np.concatenate([project(P1, X) - xa, project(P2, X) - xb])
    print("Task 1(c) RMS reprojection error %.2f px" % np.sqrt((err ** 2).sum(1).mean()))
    print("Task 1(c) similarity %.1f m, affine %.1f m" % (fit_residual(dehom(X), Xt, "similarity"),
                                                         fit_residual(dehom(X), Xt, "affine")))
    plot_3d([("projective", dehom(X)), ("true (camera.txt)", Xt)], "task1c_projective.png", plt)
    V = load_points("vanishing_points.txt")
    vA = [np.array([r[2], r[3], 1.0]) for r in V if r[0] == 0]
    vB = [np.array([r[2], r[3], 1.0]) for r in V if r[0] == 1]
    pi, Xinf = plane_at_infinity(P1, P2, vA, vB)
    Ha = np.eye(4)
    Ha[3] = pi
    Xa = X @ Ha.T
    print("Task 1(d) affine: affine fit %.2f m" % fit_residual(dehom(Xa), Xt, "affine"))
    Hm = metric_homography(P1 @ np.linalg.inv(Ha), K)
    print("   metric: similarity fit %.2f m" % fit_residual(dehom(Xa @ Hm.T), Xt, "similarity"))
    print("   pi = %s" % sci(pi))
    print("   affine: similarity fit %.2f m" % fit_residual(dehom(Xa), Xt, "similarity"))

    ##  1(d): turn each direction of A by 0.5 deg and project it with K R_A in place of the given vanishing point.
    t = np.radians(0.5)
    turned = {"east": np.array([np.cos(t), -np.sin(t), 0]),    # clockwise seen from above
              "north": np.array([np.sin(t), np.cos(t), 0]),    # clockwise seen from above
              "up": np.array([np.sin(t), 0, np.cos(t)])}       # toward the east
    for i, (name, dvec) in enumerate(turned.items()):
        vAp = list(vA)
        vAp[i] = K @ RA @ dvec
        Hp_a = np.eye(4)
        Hp_a[3] = plane_at_infinity(P1, P2, vAp, vB)[0]
        print("Task 1(d) %-5s turned 0.5 deg: affine fit %.2f m" % (name, fit_residual(dehom(X @ Hp_a.T), Xt, "affine")))

    ##  1(d): the angles between the restored directions, the scale from the cameras, the heights.
    Hx = Hm @ Ha
    D = (Xinf @ Hx.T)[:, :3]                   
    D /= np.linalg.norm(D, axis=1)[:, None]
    for i, j, name in ((0, 1, "east-north"), (0, 2, "east-up"), (1, 2, "north-up")):
        print("   angle %-10s %.2f deg" % (name, np.degrees(np.arccos(abs(D[i] @ D[j])))))
    Xm = dehom(X @ Hx.T)
    c1, c2 = camera_center(P1 @ np.linalg.inv(Hx)), camera_center(P2 @ np.linalg.inv(Hx))
    s = np.linalg.norm(CA - CB) / np.linalg.norm(c1 - c2)
    up = D[2] if ((Xm - c1) @ D[2]).mean() < 0 else -D[2]   # the points are below camera A
    Z = CA[2] + s * (Xm - c1) @ up             # ponytail: heights anchored at camera A's altitude
    print("   scale %.2f m per unit; RMS height error %.1f m" % (s, np.sqrt(((Z - Xt[:, 2]) ** 2).mean())))
    plot_3d([("affine", dehom(Xa)), ("metric", Xm)], "task1d_affine_metric.png", plt)


def sci(a):
    """An array in scientific notation with four significant figures.  [Generated entirely by an AI assistant (Claude).]"""
    return np.array2string(np.asarray(a), formatter={"float_kind": lambda v: "%.3e" % v})


def rectified_figure(H, Hp, xa, xb, name, plt):
    """The rectified pair side by side with a few horizontal lines and 20 matched points.  [Generated entirely by an AI assistant (Claude).]"""
    Ha, Hb, (W, Hh) = frame_pair(H, Hp, (693, 1280))
    img = np.hstack([warp(load_gray("oblique_A.png"), Ha, (W, Hh)), warp(load_gray("oblique_B.png"), Hb, (W, Hh))])
    pa, pb = apply_h(Ha, xa), apply_h(Hb, xb)
    k = np.linspace(0, len(xa) - 1, 20).astype(int)
    fig, ax = plt.subplots(figsize=(14, 14 * Hh / (2 * W)))
    ax.imshow(img, cmap="gray")
    for yl in np.linspace(0.1, 0.9, 8) * Hh:
        ax.axhline(yl, color="y", lw=0.6)
    ax.scatter(pa[k, 0], pa[k, 1], c=np.arange(20), cmap="tab20", s=25)
    ax.scatter(pb[k, 0] + W, pb[k, 1], c=np.arange(20), cmap="tab20", s=25)
    ax.set_title("Task 1(b) %s" % name)
    ax.axis("off")
    fig.savefig(os.path.join(FIG_DIR, "task1b_%s.png" % name.split("-")[0].lower()), dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_maps(maps, fname, plt):
    """Disparity maps [(d, title), ...] side by side with show_disparity(), saved to FIG_DIR.  [Generated entirely by an AI assistant (Claude).]"""
    fig, axs = plt.subplots(1, len(maps), figsize=(6 * len(maps), 3.6))
    for ax, (d, title) in zip(np.atleast_1d(axs), maps):
        show_disparity(ax, d, title=title)
    fig.colorbar(axs[-1].images[0], ax=list(np.atleast_1d(axs)), shrink=0.8, label="disparity (px)")
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)


def accuracy(X, y, tr, te, W=None, m=None):
    """Nearest-neighbor accuracy on te after projecting on the columns of W (raw vectors when W is None).  [Generated entirely by an AI assistant (Claude).]"""
    if W is None:
        return float((nn_classify(X[tr], y[tr], X[te]) == y[te]).mean())
    return float((nn_classify((X[tr] - m) @ W, y[tr], (X[te] - m) @ W) == y[te]).mean())


def plot_3d(sets, fname, plt):
    """Each (title, points (n, 3)) of sets seen from two viewpoints, one row per set.  [Generated entirely by an AI assistant (Claude).]"""
    fig = plt.figure(figsize=(10, 5 * len(sets)))
    for r, (title, P) in enumerate(sets):
        for c, (el, az) in enumerate(((20, -60), (60, 30))):
            ax = fig.add_subplot(len(sets), 2, 2 * r + c + 1, projection="3d")
            ax.scatter(*P.T, c=P[:, 2], cmap="viridis", s=4)
            ax.view_init(el, az)
            ax.set_box_aspect(np.ptp(P, 0))   # equal units on the three axes, so the shape is not stretched
            ax.set_title("%s (elev %d, azim %d)" % (title, el, az))
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)


def task2():
    """Task 2: SGM on rect_A (reference) and rect_C."""
    rc = load_keyvalue("rect_camera.txt")
    dmin, dmax = int(rc["d_min"]), int(rc["d_max"])
    L = np.round(load_gray("rect_A.png") * 255)
    R = np.round(load_gray("rect_C.png") * 255)
    chk = load_points("check_disparities.txt")
    C, t = timed(cost_volume, L, R, dmin, dmax)
    print("Task 2(a) winner of C: within 1 px %.3f, 2 px %.3f" % check_score(C.argmin(2) + dmin, chk)[:2])
    S, t = timed(sgm, C, 8, 32)
    dL = S.argmin(2) + dmin
    print("   SGM: within 1 px %.3f, 2 px %.3f (%.2f s)" % (*check_score(dL, chk)[:2], t))
    print("   cost volume %s, %.2f s" % (C.shape, timed(cost_volume, L, R, dmin, dmax)[1]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import median_filter
    os.makedirs(FIG_DIR, exist_ok=True)
    save_maps([(C.argmin(2) + dmin, "winner of C (no SGM)"), (dL, "SGM, 8 directions, P1 = 8, P2 = 32")],
              "task2a_disparity.png", plt)

    ##  2(b): the penalties, then the directions.
    print("Task 2(b) P1   P2   within 1 px  within 2 px")
    for p1, p2 in ((2, 16), (8, 32), (8, 96), (16, 128), (32, 256)):
        print("         %3d %4d   %.3f        %.3f" % ((p1, p2) + check_score(sgm(C, p1, p2).argmin(2) + dmin, chk)[:2]))
    print("Task 2(b) directions  within 1 px  within 2 px  time")
    for name, dirs in (("1 (left to right)", [(0, 1)]), ("2 (rows)", [(0, 1), (0, -1)]),
                       ("4 (rows, columns)", DIRS8[:4]), ("8", DIRS8)):
        S2, t2 = timed(sgm, C, 8, 32, dirs=dirs)
        print("         %-18s %.3f        %.3f        %.2f s" % ((name,) + check_score(S2.argmin(2) + dmin, chk)[:2] + (t2,)))

    ##  2(c): rect_C as the reference, C_R(x, y, d) = C(x + d, y, d), 48 past the right edge; the left-right check.
    W = C.shape[1]
    CR = np.full_like(C, 7 * 7 - 1)            # 48 bits where x + d is past the right edge
    for k, d in enumerate(range(dmin, dmax)):
        CR[:, :W - d, k] = C[:, d:, k]
    dR = sgm(CR, 8, 32).argmin(2) + dmin
    ok = lr_check(dL, dR)
    d_chk = np.where(ok, dL, -1)
    d_fin = np.where(ok, median_filter(dL, 3, mode="nearest"), -1)   # median of the raw map, then the check
    bad = ~ok
    print("Task 2(c) invalid: overall %.3f, x < 56 %.3f, elsewhere %.3f" % (bad.mean(), bad[:, :56].mean(), bad[:, 56:].mean()))
    for name, d in (("raw SGM", dL), ("after the check", d_chk), ("after the median", d_fin)):
        print("   %-17s within 1 px %.3f, 2 px %.3f, check points kept %.3f" % ((name,) + check_score(d, chk)))
    save_maps([(dR, "rect_C as the reference"), (d_fin, "after the left-right check and the 3x3 median")],
              "task2c_lr_check.png", plt)

    ##  2(d): the roofs, the river and the height of Marina City.
    cam = load_camera()
    RA, CA = camera_pose(cam, "A")
    f, B = rc["f_px"], rc["baseline_m"]
    roofs = []
    for line in open(os.path.join(DATA_DIR, "probes.txt")):
        if line.strip() and not line.startswith("#"):
            name, x, y = line.split()[:3]
            x, y = float(x), float(y)
            j, i = int(round(x)), int(round(y))
            win = d_fin[i - 1:i + 2, j - 1:j + 2]
            d = float(np.median(win[win >= 0]))
            Z = f * B / d
            alt = disparity_to_world(x, y, d, rc, RA, CA)[2]
            roofs.append(alt)
            print("Task 2(d) %-17s d %.1f px, Z %.1f m, one pixel of d changes Z by %.1f m, altitude %.1f m"
                  % (name, d, Z, Z / d, alt))
    mask = load_gray("river_mask.png") > 0.5
    yy, xx = np.nonzero(mask & (d_fin >= 0))
    river = np.median([disparity_to_world(x, y, d_fin[y, x], rc, RA, CA)[2] for y, x in zip(yy, xx)])
    print("Task 2(d) river: %d of %d pixels valid, median altitude %.1f m" % (len(yy), mask.sum(), river))
    for alt in roofs:
        print("   tower height above the river %.1f m (published %.0f m)" % (alt - river, cam["tower_height_m"]))


def task3():
    """Task 3: PCA and LDA on the buildings; training = headings 0, 30, ..., 330."""
    X, y, h = load_buildings()
    tr, te = h % 30 == 0, h % 30 != 0
    m, W, lam = pca_gram(X[tr], tr.sum() - 1)
    for K in (5, 15, 50):
        acc = (nn_classify((X[tr] - m) @ W[:, :K], y[tr], (X[te] - m) @ W[:, :K]) == y[te]).mean()
        print("Task 3(a) PCA K = %d: %.3f" % (K, acc))
    mL, WL, ev = lda_yuyang(X[tr], y[tr], 8)
    acc = (nn_classify((X[tr] - mL) @ WL, y[tr], (X[te] - mL) @ WL) == y[te]).mean()
    print("Task 3(b) LDA K = 8: %.3f" % acc)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG_DIR, exist_ok=True)

    ##  3(a): eigenvalues, the d x d check, the variance kept, the pictures, the accuracy against K.
    Z = (X[tr] - m).T
    print("Task 3(a) first five eigenvalues of Z^T Z: %s; nonzero (> 1e-10 of the largest): %d of %d"
          % (np.round(lam[:5], 4), (lam > 1e-10 * lam[0]).sum(), len(lam)))
    print("   the same five from Z Z^T (d x d): %s" % np.round(np.linalg.eigvalsh(Z @ Z.T)[::-1][:5], 4))
    for K in (5, 15, 50):
        print("   variance kept by %2d eigenvectors: %.3f" % (K, lam[:K].sum() / lam.sum()))
    fig, axs = plt.subplots(1, 6, figsize=(9, 3.4))
    for ax, (img, title) in zip(axs, [(m, "mean")] + [(W[:, i], "w%d" % (i + 1)) for i in range(5)]):
        ax.imshow(img.reshape(48, 24), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(os.path.join(FIG_DIR, "task3a_eigenvectors.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    Ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 90, 107]
    pca_acc = [accuracy(X, y, tr, te, W[:, :K], m) for K in Ks]
    raw = accuracy(X, y, tr, te)
    print("Task 3(a) K  " + " ".join("%5d" % K for K in Ks) + "  no PCA")
    print("   accuracy " + " ".join("%.3f" % a for a in pca_acc) + "  %.3f" % raw)
    best = Ks[int(np.argmax(pca_acc))]
    print("   best K = %d, accuracy %.3f" % (best, max(pca_acc)))

    ##  3(b): LDA for K = 1..8 on the same plot.
    print("Task 3(b) eigenvalues of Z^T S_W Z (increasing): %s" % sci(ev))
    lda_acc = [accuracy(X, y, tr, te, WL[:, :K], mL) for K in range(1, 9)]
    print("   LDA K = 1..8: %s" % " ".join("%.3f" % a for a in lda_acc))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(Ks, pca_acc, "o-", label="PCA")
    ax.plot(range(1, 9), lda_acc, "s-", label="LDA (Yu and Yang)")
    ax.axhline(raw, color="gray", ls="--", label="no PCA (raw pixels)")
    ax.set_xscale("log")
    ax.set_xlabel("K")
    ax.set_ylabel("test accuracy (nearest neighbor)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(FIG_DIR, "task3ab_accuracy.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    ##  3(c): the confusion matrix at the best K, headings never seen, the paths of two buildings.
    pred = nn_classify((X[tr] - m) @ W[:, :best], y[tr], (X[te] - m) @ W[:, :best])
    conf = np.zeros((9, 9), int)
    np.add.at(conf, (y[te], pred), 1)
    print("Task 3(c) confusion matrix of PCA at K = %d (rows true, columns predicted, order of BUILDINGS):" % best)
    print(conf)
    off = conf - np.diag(np.diag(conf))
    for i, j in zip(*np.nonzero(off)):
        print("   %s taken for %s %d times" % (BUILDINGS[i], BUILDINGS[j], off[i, j]))
    tr2 = ~((h >= 90) & (h <= 165))
    m2, W2, _ = pca_gram(X[tr2], tr2.sum() - 1)
    pca2 = [accuracy(X, y, tr2, ~tr2, W2[:, :K], m2) for K in Ks if K < tr2.sum()]
    mL2, WL2, _ = lda_yuyang(X[tr2], y[tr2], 8)
    print("Task 3(c) unseen headings 90-165: best PCA %.3f (K = %d), LDA K = 8 %.3f"
          % (max(pca2), Ks[int(np.argmax(pca2))], accuracy(X, y, tr2, ~tr2, WL2, mL2)))
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    for b in ("marina_west", "wabash_330"):
        P = (X[y == BUILDINGS.index(b)] - m) @ W[:, :3]          
        P = np.vstack([P, P[:1]])                                
        ax.plot(*P.T, "o-", ms=3, label=b)
    ax.set_xlabel("w1")
    ax.set_ylabel("w2")
    ax.set_zlabel("w3")
    ax.legend()
    fig.savefig(os.path.join(FIG_DIR, "task3c_paths.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    ##  3(d): the amount of training, then the toy example.
    print("Task 3(d) views  PCA K=5  K=8    K=15   K=30   LDA K=8")
    for n_views, step in ((4, 90), (6, 60), (12, 30)):
        trn = h % step == 0
        mn, Wn, _ = pca_gram(X[trn], trn.sum() - 1)
        mLn, WLn, _ = lda_yuyang(X[trn], y[trn], 8)
        row = [accuracy(X, y, trn, te, Wn[:, :K], mn) if K < trn.sum() else np.nan for K in (5, 8, 15, 30)]
        print("         %2d      %s  %.3f" % (n_views, "  ".join("%.3f" % a for a in row),
                                            accuracy(X, y, trn, te, WLn, mLn)))
    Xt, yt = toy_two_class()
    mt, Wt, lt = pca_gram(Xt[::2], 1)
    ml, wl = lda_two_class(Xt[::2], yt[::2])
    print("Task 3(d) toy: PCA, one direction %.3f; LDA, one direction %.3f; PCA eigenvalues %s"
          % (accuracy(Xt, yt, np.arange(len(yt)) % 2 == 0, np.arange(len(yt)) % 2 == 1, Wt, mt),
             accuracy(Xt, yt, np.arange(len(yt)) % 2 == 0, np.arange(len(yt)) % 2 == 1, wl, ml),
             np.round(lt[:2], 1)))


def bonus():
    """Bonus: the autoencoder and the VAE, p = 3, 8, 16."""
    X, y, h = load_buildings()
    tr, te = h % 30 == 0, h % 30 != 0
    import torch
    nets = {}
    for variational in (False, True):
        for p in (3, 8, 16):
            net, Z, loss = train_autoencoder(X, tr, p, variational)
            nets[variational, p] = net
            acc = (nn_classify(Z[tr], y[tr], Z[te]) == y[te]).mean()
            print("Bonus %s p = %2d: loss %.4f, accuracy %.3f" % ("VAE" if variational else "AE ", p, loss, acc))
    m, W, _ = pca_gram(X[tr], tr.sum() - 1)
    print("Bonus PCA K = 3, 8, 16: %s" % ", ".join("%.3f" % accuracy(X, y, tr, te, W[:, :K], m) for K in (3, 8, 16)))

    ##  five test crops and their reconstructions for p = 16 (the VAE decodes its mean mu)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG_DIR, exist_ok=True)
    idx = np.nonzero(te)[0][::22][:5]
    imgs = torch.tensor(X[idx].reshape(-1, 1, 48, 24), dtype=torch.float32)
    imgs = imgs / imgs.amax(dim=(1, 2, 3), keepdim=True)
    rows = [("test crop", imgs.numpy())]
    with torch.no_grad():
        for variational in (False, True):
            net = nets[variational, 16]
            rows.append(("VAE p = 16" if variational else "AE p = 16", net.dec(net.encode(imgs)[0]).numpy()))
    rows.append(("PCA K = 16", ((X[idx] - m) @ W[:, :16] @ W[:, :16].T + m).reshape(-1, 1, 48, 24)
                 / X[idx].max(1)[:, None, None, None]))
    fig, axs = plt.subplots(len(rows), 5, figsize=(5, 2.3 * len(rows)))
    for r, (name, ims) in enumerate(rows):
        for c in range(5):
            axs[r, c].imshow(ims[c, 0], cmap="gray", vmin=0, vmax=1)
            axs[r, c].axis("off")
        axs[r, 0].set_title(name, fontsize=8, loc="left")
    fig.savefig(os.path.join(FIG_DIR, "bonus_reconstructions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


##  ============================================================================
##  Driver
##  ============================================================================

def main():
    global DATA_DIR
    if len(sys.argv) > 1:
        DATA_DIR = sys.argv[1]
    print("Setup")
    check_setup()
    task1()
    task2()
    task3()
    try:
        import torch  # noqa: F401
        bonus()
    except ImportError:
        print("Bonus skipped: PyTorch is not installed")


if __name__ == "__main__":
    main()
