"""Hydrogen-bond counts from frames of the published steered-MD movies (Sibener et al. 2018).

PyMOL draws each hydrogen bond as a yellow dashed line. Per frame:
(i) saturated-yellow pixels are segmented into 8-connected dashes of >= 8 px;
(ii) dashes are agglomerated into bonds by single linkage on their centroids, with an
angle-penalised distance, merging two groups only while they stay collinear;
(iii) a second pass joins collinear groups interrupted by occlusion;
(iv) the pulling coordinate printed on the frame ("x = 28.4 A") is read by OCR (tesseract).
"""

import os
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

PARAMS = [(d, t) for d in (25, 32, 40) for t in (2.5, 3.5, 5.0)]  # (dmax px, tol px) grid


def dashes(path, min_px=8):
    """Pixel coordinates (x, y) of each yellow dash in the frame."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    m = (a[..., 0] > 180) & (a[..., 1] > 180) & (a[..., 2] < 110)  # saturated yellow
    lab, n = ndi.label(m, np.ones((3, 3)))
    cs = [np.argwhere(lab == i)[:, ::-1] for i in range(1, n + 1)]
    return [c for c in cs if len(c) >= min_px]


def resid(P):
    """Largest perpendicular distance of the points to their fitted line."""
    if len(P) < 3:
        return 0.0
    Q = P - P.mean(0)
    v = np.linalg.eigh(np.cov(Q.T))[1][:, 1]
    return np.abs(Q @ np.array([-v[1], v[0]])).max()


def axis(c):
    """Unit vector of the main axis of a point cloud."""
    return np.linalg.eigh(np.cov((c - c.mean(0)).T))[1][:, 1]


def links(path, dmax=32, tol=3.5, D=None):
    """Group dashes into bonds; returns (list of index groups, dash centroids).

    Groups merge by increasing angle-penalised distance (only pairs closer than dmax px)
    and only if the merged centroids remain collinear (residual < tol px), which keeps
    parallel neighbouring bonds apart.
    """
    D = D if D is not None else dashes(path)
    cen = np.array([c.mean(0) for c in D])
    n = len(cen)
    ax = [axis(c) for c in D]

    def cost(i, j):  # distance penalised by misalignment with the better-aligned dash axis
        v = cen[j] - cen[i]
        r = np.hypot(*v)
        off = min(np.degrees(np.arccos(min(1, abs(v @ a) / r))) for a in (ax[i], ax[j]))
        return r * (1 + off / 20), r

    G = [[i] for i in range(n)]
    where = list(range(n))
    pairs = sorted((cost(p, q), p, q) for p in range(n) for q in range(p + 1, n))
    for _, i, j in pairs:
        if cost(i, j)[1] > dmax:
            continue
        a, b = where[i], where[j]
        if a != b and resid(cen[G[a] + G[b]]) < tol:
            G[a] += G[b]
            for k in G[b]:
                where[k] = a
            G[b] = []
    return merge_gaps([g for g in G if g], cen), cen


def merge_gaps(g, cen, gap=70, ang=15, tol=3.5):
    """Join groups separated by an occlusion (gap <= 70 px) if they stay collinear and the
    vector between them lies within +-ang degrees of each group's axis.
    shortcut: gap is in pixels of the 1920x1080 movies, rescale for other resolutions."""
    g = [list(k) for k in g]

    def gax(k):
        P = cen[k]
        return np.linalg.eigh(np.cov((P - P.mean(0)).T))[1][:, 1] if len(k) > 1 else None

    c = np.cos(np.radians(ang))
    changed = True
    while changed:
        changed = False
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                if min(np.hypot(*(cen[i] - cen[j])) for i in g[a] for j in g[b]) > gap:
                    continue
                if resid(cen[g[a] + g[b]]) > tol:
                    continue
                w = cen[g[b]].mean(0) - cen[g[a]].mean(0)
                w /= np.hypot(*w)
                if all(gax(k) is None or abs(gax(k) @ w) > c for k in (g[a], g[b])):
                    g[a] += g[b]
                    del g[b]
                    changed = True
                    break
            if changed:
                break
    return g


def label_x(path):
    """Pulling coordinate x (Angstrom) from the on-frame label, by OCR; NaN if it fails."""
    im = Image.open(path).crop((1440, 780, 1860, 900)).convert("L")
    im = im.resize((im.width * 3, im.height * 3), Image.LANCZOS).point(
        lambda p: 0 if p < 140 else 255
    )
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        im.save(f.name)
        t = subprocess.run(
            ["tesseract", f.name, "-", "--psm", "7", "-c",
             "tessedit_char_whitelist=x=0123456789. A"],
            capture_output=True, text=True,
        ).stdout
    m = re.search(r"=\s*([\d.]+)", t)  # the decimal point is sometimes lost; labels have 1 decimal
    return int(m.group(1).replace(".", "")) / 10 if m else float("nan")


def count_frame(path):
    """[x_A, count for each (dmax, tol) in PARAMS, file name] for one frame."""
    D = dashes(path)
    return [label_x(path)] + [len(links(path, d, t, D)[0]) for d, t in PARAMS] + [
        os.path.basename(path)
    ]


def clean(n_min):
    """Minimum-estimator counts with frame-to-frame steps clipped to +-1."""
    out = [int(n_min[0])]
    for v in n_min[1:]:
        out.append(out[-1] + int(np.clip(v - out[-1], -1, 1)))
    return np.array(out)
