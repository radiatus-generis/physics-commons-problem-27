#!/usr/bin/env python3
"""
Targeted high-precision Thomson problem optimizer for large N (p27 / thomson-large-n).

Three targeted strategies across all 10 instances
{532, 743, 752, 812, 912, 972, 1382, 2000, 2832, 4352}:
  1. Exact Caspar-Klug (h, k) icosahedral geodesic triangulations projected onto S^2
     and relaxed under I_h (120-element with mirror-plane orbits) and chiral I (60-element),
     plus exact 12-vertex / 20-face / 30-edge / 60-orbit defect placements and rosette/scar
     transformations for nearby T values.
  2. Point-group symmetry search (D5, D5d, D5h, T, Th, Td, C5, C3, plus D3/C3v/D3h for 743)
     with 40 randomized fundamental-domain seeds each using the fast C symmetry kernel, plus
     geometrically-real 5-7 disclination / Stone-Wales / rosette / charge-transfer perturbations
     around saved checkpoints and top symmetry states.
  3. Full 3N L-BFGS-B + extended-precision Riemannian L-BFGS polishing until ||grad||_2 < 1e-12,
     strictly verified with check_common exact E_hi before updating checkpoints_p27.json or
     submission/thomson.json.
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time
from collections import deque
from fractions import Fraction

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree

# ---------------------------------------------------------------------------
# Paths and checker import
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.join(ROOT_DIR, "task_pkg", "tasks", "thomson-large-n", "tests")
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
import check_common as cc  # noqa: E402

TARGET_NS = [532, 743, 752, 812, 912, 972, 1382, 2000, 2832, 4352]

RECORDS = {
    532:  (134735.07154548, 134737.8, 0.13),
    743:  (264837.45380335, 264842.8, 0.26),
    752:  (271360.98891959, 271366.4, 0.27),
    812:  (316890.45805410, 316896.8, 0.32),
    912:  (400657.61650270, 400665.6, 0.40),
    972:  (455651.08093509, 455660.2, 0.46),
    1382: (926576.09685898, 926594.6, 0.93),
    2000: (1950575.58888456, 1950614.6, 1.95),
    2832: (3926824.75006776, 3926903.3, 3.90),
    4352: (9311272.990970789, 9311459.2, 9.30),
}

# ---------------------------------------------------------------------------
# Compiled C library interface
# ---------------------------------------------------------------------------
_LIB_PATH = os.path.join(ROOT_DIR, "thomson_c.so")
_lib = ctypes.CDLL(_LIB_PATH)

_lib.thomson_energy_grad.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_lib.thomson_energy_grad.restype = ctypes.c_double

_lib.thomson_energy_grad_ld.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_lib.thomson_energy_grad_ld.restype = ctypes.c_double

_lib.thomson_sym_energy_grad.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_lib.thomson_sym_energy_grad.restype = ctypes.c_double


def c_energy_grad(pts: np.ndarray):
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    n = pts_c.shape[0]
    grad = np.empty_like(pts_c)
    e = _lib.thomson_energy_grad(
        n,
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return e, grad


def c_energy_grad_ld(pts: np.ndarray):
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    n = pts_c.shape[0]
    grad = np.empty_like(pts_c)
    e = _lib.thomson_energy_grad_ld(
        n,
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return e, grad


def c_sym_energy_grad(all_pts: np.ndarray, rep_idx: np.ndarray, rep_w: np.ndarray):
    pts_c = np.ascontiguousarray(all_pts, dtype=np.float64)
    idx_c = np.ascontiguousarray(rep_idx, dtype=np.int32)
    w_c = np.ascontiguousarray(rep_w, dtype=np.float64)
    n_reps = len(idx_c)
    grad = np.empty((n_reps, 3), dtype=np.float64)
    e = _lib.thomson_sym_energy_grad(
        pts_c.shape[0],
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_reps,
        idx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return e, grad


def normalize(pts: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(pts, axis=-1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return pts / norms


def sanitize_pts(pts: np.ndarray) -> np.ndarray:
    """Normalize onto S^2 and clamp tiny components < 1e-16 to 0.0 for safe JSON serialization."""
    p = normalize(np.asarray(pts, dtype=np.float64))
    p = np.where(np.abs(p) < 1e-16, 0.0, p)
    p = normalize(p)
    p = np.where(np.abs(p) < 1e-16, 0.0, p)
    return p


def exact_e_hi(pts: np.ndarray):
    """Compute exact checker interval [E_lo, E_hi], min_dist, using check_common."""
    p = sanitize_pts(pts)
    frac_pts = [
        (Fraction(repr(float(row[0]))), Fraction(repr(float(row[1]))), Fraction(repr(float(row[2]))))
        for row in p
    ]
    upts, delta = cc.unit_floats(frac_pts)
    S, B, tmax = cc.pair_sum(upts, delta)
    e_hi = Fraction(S) + Fraction(B)
    return e_hi, float(S), float(B), 1.0 / tmax


def approx_v(e: float, n: int) -> float:
    rec, base, g_t = RECORDS[n]
    mt = 1e-4
    gain = rec - e
    if gain > mt:
        frac = min(1.0, 0.25 + 0.75 * math.log(gain / mt) / math.log(g_t / mt))
        return 30.0 + 70.0 * frac
    if gain >= -mt:
        return 30.0
    gap = -gain
    base_gap = abs(base - rec)
    f = 1.0 - math.log(gap / mt) / math.log(base_gap / mt)
    return 30.0 * max(0.0, min(1.0, f))


def min_pair_dist(pts: np.ndarray) -> float:
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=2)
    return float(np.min(dists[:, 1]))


# ---------------------------------------------------------------------------
# Point Group Construction & Unified Orbit Engine
# ---------------------------------------------------------------------------
def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    c, s = math.cos(angle), math.sin(angle)
    K = np.array([
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def reflection_matrix(normal: np.ndarray) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return np.eye(3) - 2.0 * np.outer(n, n)


def generate_group(gens) -> np.ndarray:
    mats = [np.eye(3)]
    q = deque([np.eye(3)])
    while q:
        m = q.popleft()
        for g in gens:
            cand = g @ m
            if not any(np.allclose(cand, x, atol=1e-9) for x in mats):
                mats.append(cand)
                q.append(cand)
    return np.array(mats, dtype=np.float64)


def dedup_points(pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    tree = cKDTree(pts)
    used = np.zeros(len(pts), dtype=bool)
    keep = []
    for i in range(len(pts)):
        if used[i]:
            continue
        keep.append(i)
        nbrs = tree.query_ball_point(pts[i], tol)
        for j in nbrs:
            used[j] = True
    return pts[keep]


def left_cosets(G: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Return one representative per left coset g{I, sigma}, with I first."""
    used = np.zeros(len(G), dtype=bool)
    reps = []
    # Ensure identity is first
    for i in range(len(G)):
        if used[i]:
            continue
        g = G[i]
        reps.append(g)
        used[i] = True
        gs = g @ sigma
        for j in range(i + 1, len(G)):
            if not used[j] and np.allclose(G[j], gs, atol=1e-8):
                used[j] = True
                break
    return np.array(reps, dtype=np.float64)


class MirrorSpec:
    """1D great-circle orbit constrained to a mirror plane."""
    def __init__(self, name: str, normal: np.ndarray, u1: np.ndarray, u2: np.ndarray, cosets: np.ndarray):
        self.name = name
        self.normal = normal / np.linalg.norm(normal)
        self.u1 = u1 / np.linalg.norm(u1)
        self.u2 = u2 / np.linalg.norm(u2)
        self.cosets = cosets  # (s, 3, 3), cosets[0] == I
        self.size = len(cosets)

    def point(self, theta: float) -> np.ndarray:
        return math.cos(theta) * self.u1 + math.sin(theta) * self.u2

    def tangent(self, theta: float) -> np.ndarray:
        return -math.sin(theta) * self.u1 + math.cos(theta) * self.u2


class SymmetryGroup:
    def __init__(self, name: str, G: np.ndarray, fixed_orbits: dict, mirrors: list):
        self.name = name
        self.G = G  # (|G|, 3, 3), G[0] == I
        self.order = len(G)
        self.fixed_orbits = fixed_orbits  # {key: (s, 3) array}
        self.mirrors = mirrors  # list of MirrorSpec
        # Precompute all reflections conjugate to each mirror for orbit classification
        self.mirror_planes = []  # list of (mirror_idx, g_inv, normal_image)
        for m_idx, ms in enumerate(mirrors):
            seen_normals = []
            for g in G:
                n_img = g @ ms.normal
                if not any(abs(abs(np.dot(n_img, sn)) - 1.0) < 1e-8 for sn in seen_normals):
                    seen_normals.append(n_img)
                    self.mirror_planes.append((m_idx, g.T, n_img))


def build_all_groups() -> dict:
    groups = {}
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    v5 = np.array([0.0, 1.0, phi]) / math.sqrt(1.0 + phi * phi)
    v3 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    v2 = np.array([0.0, 0.0, 1.0])
    inv = -np.eye(3)

    # I (order 60)
    R5 = rodrigues(v5, 2.0 * math.pi / 5.0)
    R2 = np.diag([-1.0, -1.0, 1.0])
    G_I = generate_group([R5, R2])
    assert len(G_I) == 60
    orb_I = {
        "12": dedup_points(G_I @ v5),
        "20": dedup_points(G_I @ v3),
        "30": dedup_points(G_I @ v2),
    }
    assert len(orb_I["12"]) == 12 and len(orb_I["20"]) == 20 and len(orb_I["30"]) == 30
    groups["I"] = SymmetryGroup("I", G_I, orb_I, [])

    # Ih (order 120): I x {I, -I}; x=0 is mirror plane
    G_Ih = generate_group([R5, R2, inv])
    assert len(G_Ih) == 120
    sig_x = np.diag([-1.0, 1.0, 1.0])
    cos_Ih = left_cosets(G_Ih, sig_x)
    assert len(cos_Ih) == 60
    ms_Ih = MirrorSpec("mx", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), cos_Ih)
    groups["Ih"] = SymmetryGroup("Ih", G_Ih, orb_I, [ms_Ih])

    # T (order 12)
    R3_T = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    G_T = generate_group([R3_T, R2])
    assert len(G_T) == 12
    orb_T = {
        "4a": dedup_points(G_T @ v3),
        "4b": dedup_points(G_T @ (-v3)),
        "6":  dedup_points(G_T @ v2),
    }
    groups["T"] = SymmetryGroup("T", G_T, orb_T, [])

    # Th (order 24): T x {I, -I}; mirror plane x=0 (size 12)
    G_Th = generate_group([R3_T, R2, inv])
    assert len(G_Th) == 24
    cos_Th = left_cosets(G_Th, sig_x)
    assert len(cos_Th) == 12
    orb_Th = {
        "6": dedup_points(G_Th @ v2),
        "8": dedup_points(G_Th @ v3),
    }
    ms_Th = MirrorSpec("mx", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), cos_Th)
    groups["Th"] = SymmetryGroup("Th", G_Th, orb_Th, [ms_Th])

    # Td (order 24): T + swap(x, y); mirror plane x=y (normal (1,-1,0)/sqrt2, size 12)
    sig_xy = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    G_Td = generate_group([R3_T, R2, sig_xy])
    assert len(G_Td) == 24
    cos_Td = left_cosets(G_Td, sig_xy)
    assert len(cos_Td) == 12
    orb_Td = {
        "4a": dedup_points(G_Td @ v3),
        "4b": dedup_points(G_Td @ (-v3)),
        "6":  dedup_points(G_Td @ v2),
    }
    ms_Td = MirrorSpec(
        "mxy",
        np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
        np.array([0.0, 0.0, 1.0]),
        cos_Td,
    )
    groups["Td"] = SymmetryGroup("Td", G_Td, orb_Td, [ms_Td])

    # D5 (order 10)
    Rz5 = rodrigues(np.array([0.0, 0.0, 1.0]), 2.0 * math.pi / 5.0)
    Rx = np.diag([1.0, -1.0, -1.0])
    G_D5 = generate_group([Rz5, Rx])
    assert len(G_D5) == 10
    poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    orb_D5 = {
        "2": poles,
        "5a": dedup_points(G_D5 @ np.array([1.0, 0.0, 0.0])),
        "5b": dedup_points(G_D5 @ np.array([-1.0, 0.0, 0.0])),
    }
    groups["D5"] = SymmetryGroup("D5", G_D5, orb_D5, [])

    # D5d (order 20): D5 x {I, -I}; mirror plane x=0 (sigma_d, size 10), eq C2 size 10
    G_D5d = generate_group([Rz5, Rx, inv])
    assert len(G_D5d) == 20
    cos_D5d = left_cosets(G_D5d, sig_x)
    assert len(cos_D5d) == 10
    orb_D5d = {
        "2": poles,
        "10": dedup_points(G_D5d @ np.array([1.0, 0.0, 0.0])),
    }
    ms_D5d = MirrorSpec("md", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), cos_D5d)
    groups["D5d"] = SymmetryGroup("D5d", G_D5d, orb_D5d, [ms_D5d])

    # D5h (order 20): D5 + sigma_h (z=0); two mirror classes: z=0 (size 10), y=0 (size 10)
    sig_z = np.diag([1.0, 1.0, -1.0])
    sig_y = np.diag([1.0, -1.0, 1.0])
    G_D5h = generate_group([Rz5, Rx, sig_z])
    assert len(G_D5h) == 20
    cos_D5h_h = left_cosets(G_D5h, sig_z)
    cos_D5h_v = left_cosets(G_D5h, sig_y)
    assert len(cos_D5h_h) == 10 and len(cos_D5h_v) == 10
    orb_D5h = {
        "2": poles,
        "5a": dedup_points(G_D5h @ np.array([1.0, 0.0, 0.0])),
        "5b": dedup_points(G_D5h @ np.array([-1.0, 0.0, 0.0])),
    }
    ms_D5h_h = MirrorSpec("mh", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), cos_D5h_h)
    ms_D5h_v = MirrorSpec("mv", np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), cos_D5h_v)
    groups["D5h"] = SymmetryGroup("D5h", G_D5h, orb_D5h, [ms_D5h_h, ms_D5h_v])

    # D3 (order 6)
    Rz3 = rodrigues(np.array([0.0, 0.0, 1.0]), 2.0 * math.pi / 3.0)
    G_D3 = generate_group([Rz3, Rx])
    assert len(G_D3) == 6
    orb_D3 = {
        "2": poles,
        "3a": dedup_points(G_D3 @ np.array([1.0, 0.0, 0.0])),
        "3b": dedup_points(G_D3 @ np.array([-1.0, 0.0, 0.0])),
    }
    groups["D3"] = SymmetryGroup("D3", G_D3, orb_D3, [])

    # D3h (order 12)
    G_D3h = generate_group([Rz3, Rx, sig_z])
    assert len(G_D3h) == 12
    cos_D3h_h = left_cosets(G_D3h, sig_z)
    cos_D3h_v = left_cosets(G_D3h, sig_y)
    orb_D3h = {
        "2": poles,
        "3a": dedup_points(G_D3h @ np.array([1.0, 0.0, 0.0])),
        "3b": dedup_points(G_D3h @ np.array([-1.0, 0.0, 0.0])),
    }
    ms_D3h_h = MirrorSpec("mh", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), cos_D3h_h)
    ms_D3h_v = MirrorSpec("mv", np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), cos_D3h_v)
    groups["D3h"] = SymmetryGroup("D3h", G_D3h, orb_D3h, [ms_D3h_h, ms_D3h_v])

    # C3v (order 6): Rz3 + sig_y (y=0 mirror plane, size 3)
    G_C3v = generate_group([Rz3, sig_y])
    assert len(G_C3v) == 6
    cos_C3v = left_cosets(G_C3v, sig_y)
    assert len(cos_C3v) == 3
    orb_C3v = {
        "N": np.array([[0.0, 0.0, 1.0]]),
        "S": np.array([[0.0, 0.0, -1.0]]),
    }
    ms_C3v = MirrorSpec("mv", np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), cos_C3v)
    groups["C3v"] = SymmetryGroup("C3v", G_C3v, orb_C3v, [ms_C3v])

    # C5 (order 5)
    G_C5 = generate_group([Rz5])
    assert len(G_C5) == 5
    groups["C5"] = SymmetryGroup("C5", G_C5, {"N": np.array([[0.0, 0.0, 1.0]]), "S": np.array([[0.0, 0.0, -1.0]])}, [])

    # C3 (order 3)
    G_C3 = generate_group([Rz3])
    assert len(G_C3) == 3
    groups["C3"] = SymmetryGroup("C3", G_C3, {"N": np.array([[0.0, 0.0, 1.0]]), "S": np.array([[0.0, 0.0, -1.0]])}, [])

    return groups


GROUPS = build_all_groups()

_FD_DIR = np.array([0.31731, 0.58193, 0.74911])
_FD_DIR /= np.linalg.norm(_FD_DIR)


def to_fd(u: np.ndarray, G: np.ndarray) -> np.ndarray:
    imgs = G @ u
    return imgs[int(np.argmax(imgs @ _FD_DIR))]


def decompose_into_orbits(pts: np.ndarray, grp: SymmetryGroup, tol: float = 1e-4):
    """
    Decompose a G-invariant point set into:
      fixed_keys: list of fixed orbit keys
      mirror_thetas: list of lists of theta angles (one list per grp.mirrors)
      gen_vecs: (k_gen, 3) array of general orbit generators
    Returns (fixed_keys, mirror_thetas, gen_vecs) or None if not G-invariant.
    """
    pts = normalize(pts)
    n = len(pts)
    tree = cKDTree(pts)
    used = np.zeros(n, dtype=bool)

    # 1. Check fixed orbits
    fixed_keys = []
    for key, fpts in grp.fixed_orbits.items():
        dists, idxs = tree.query(fpts)
        if np.all(dists < tol) and not np.any(used[idxs]):
            fixed_keys.append(key)
            used[idxs] = True

    # 2. Remaining points -> mirror orbits or general orbits
    mirror_thetas = [[] for _ in grp.mirrors]
    gen_vecs = []

    for i in range(n):
        if used[i]:
            continue
        p = pts[i]
        # Check if p lies on any mirror plane
        matched_mirror = False
        for m_idx, g_inv, n_img in grp.mirror_planes:
            if abs(np.dot(p, n_img)) < tol:
                ms = grp.mirrors[m_idx]
                p_std = g_inv @ p
                theta = math.atan2(float(np.dot(p_std, ms.u2)), float(np.dot(p_std, ms.u1)))
                orb = ms.cosets @ ms.point(theta)
                dists, idxs = tree.query(orb)
                if np.all(dists < tol) and len(set(idxs.tolist())) == ms.size and not np.any(used[idxs]):
                    mirror_thetas[m_idx].append(theta)
                    used[idxs] = True
                    matched_mirror = True
                    break
        if matched_mirror:
            continue

        # General orbit
        orb = grp.G @ p
        dists, idxs = tree.query(orb)
        if np.all(dists < tol) and len(set(idxs.tolist())) == grp.order and not np.any(used[idxs]):
            gen_vecs.append(to_fd(p, grp.G))
            used[idxs] = True
        else:
            return None

    if not np.all(used):
        return None
    gen_arr = np.array(gen_vecs, dtype=np.float64) if gen_vecs else np.empty((0, 3), dtype=np.float64)
    return fixed_keys, mirror_thetas, gen_arr


def build_points_from_orbits(grp: SymmetryGroup, fixed_keys, mirror_thetas, gen_vecs, free_pts=None):
    """Expand orbit parameters into (all_pts, rep_idx, rep_w)."""
    parts = []
    rep_idx = []
    rep_w = []
    offset = 0

    # General orbits
    if len(gen_vecs) > 0:
        gen_hat = normalize(gen_vecs)
        orb = np.einsum("gij,mj->mgi", grp.G, gen_hat).reshape(-1, 3)
        parts.append(orb)
        for m in range(len(gen_hat)):
            rep_idx.append(offset + m * grp.order)
            rep_w.append(float(grp.order))
        offset += len(orb)

    # Mirror orbits
    for m_idx, thetas in enumerate(mirror_thetas):
        ms = grp.mirrors[m_idx]
        if len(thetas) > 0:
            c = np.cos(thetas)[:, None]
            s = np.sin(thetas)[:, None]
            p_m = c * ms.u1[None, :] + s * ms.u2[None, :]  # (k_m, 3)
            orb = np.einsum("gij,mj->mgi", ms.cosets, p_m).reshape(-1, 3)
            parts.append(orb)
            for j in range(len(thetas)):
                rep_idx.append(offset + j * ms.size)
                rep_w.append(float(ms.size))
            offset += len(orb)

    # Fixed orbits
    for key in fixed_keys:
        fpts = grp.fixed_orbits[key]
        parts.append(fpts)
        rep_idx.append(offset)
        rep_w.append(float(len(fpts)))
        offset += len(fpts)

    # Free points (if any)
    if free_pts is not None and len(free_pts) > 0:
        parts.append(normalize(free_pts))
        offset += len(free_pts)

    all_pts = np.vstack(parts) if parts else np.empty((0, 3), dtype=np.float64)
    return all_pts, np.array(rep_idx, dtype=np.int32), np.array(rep_w, dtype=np.float64)


def optimize_orbit_state(
    grp: SymmetryGroup,
    fixed_keys: list,
    mirror_thetas_init: list,
    gen_vecs_init: np.ndarray,
    free_pts_init: np.ndarray = None,
    maxiter: int = 400,
    gtol: float = 1e-8,
):
    """
    Optimize a symmetry-constrained configuration using L-BFGS-B.
    Uses fast c_sym_energy_grad when free_pts_init is None/empty!
    """
    k_gen = len(gen_vecs_init)
    k_mirs = [len(th) for th in mirror_thetas_init]
    n_free = 0 if free_pts_init is None else len(free_pts_init)

    # Pack vector: [gen_vecs (3*k_gen), mirror_thetas (sum k_mirs), free_pts (3*n_free)]
    chunks = []
    if k_gen > 0:
        chunks.append(normalize(gen_vecs_init).ravel())
    for th in mirror_thetas_init:
        if len(th) > 0:
            chunks.append(np.asarray(th, dtype=np.float64))
    if n_free > 0:
        chunks.append(normalize(free_pts_init).ravel())

    if not chunks:
        all_pts, _, _ = build_points_from_orbits(grp, fixed_keys, mirror_thetas_init, gen_vecs_init, free_pts_init)
        e, _ = c_energy_grad(all_pts)
        return e, all_pts

    x0 = np.concatenate(chunks)
    n_fixed_orbs = len(fixed_keys)
    fixed_pts_list = [grp.fixed_orbits[k] for k in fixed_keys]
    fixed_pts_concat = np.vstack(fixed_pts_list) if fixed_pts_list else np.empty((0, 3), dtype=np.float64)
    n_fixed_pts = len(fixed_pts_concat)

    # Prebuild rep_idx and rep_w for pure symmetry case
    if n_free == 0:
        rep_idx_list = []
        rep_w_list = []
        off = 0
        for m in range(k_gen):
            rep_idx_list.append(off + m * grp.order)
            rep_w_list.append(float(grp.order))
        off += k_gen * grp.order
        for m_idx, km in enumerate(k_mirs):
            ms = grp.mirrors[m_idx]
            for j in range(km):
                rep_idx_list.append(off + j * ms.size)
                rep_w_list.append(float(ms.size))
            off += km * ms.size
        for fpts in fixed_pts_list:
            rep_idx_list.append(off)
            rep_w_list.append(float(len(fpts)))
            off += len(fpts)
        rep_idx = np.array(rep_idx_list, dtype=np.int32)
        rep_w = np.array(rep_w_list, dtype=np.float64)

        def obj_grad(vec):
            pos = 0
            parts = []
            norms_gen = None
            if k_gen > 0:
                g_raw = vec[pos:pos + 3 * k_gen].reshape(k_gen, 3)
                pos += 3 * k_gen
                norms_gen = np.linalg.norm(g_raw, axis=1, keepdims=True)
                norms_gen = np.where(norms_gen > 1e-15, norms_gen, 1.0)
                g_hat = g_raw / norms_gen
                orb_g = np.einsum("gij,mj->mgi", grp.G, g_hat).reshape(-1, 3)
                parts.append(orb_g)

            thetas_cur = []
            for m_idx, km in enumerate(k_mirs):
                ms = grp.mirrors[m_idx]
                if km > 0:
                    th = vec[pos:pos + km]
                    pos += km
                    thetas_cur.append(th)
                    p_m = np.cos(th)[:, None] * ms.u1[None, :] + np.sin(th)[:, None] * ms.u2[None, :]
                    orb_m = np.einsum("gij,mj->mgi", ms.cosets, p_m).reshape(-1, 3)
                    parts.append(orb_m)
                else:
                    thetas_cur.append(np.empty(0, dtype=np.float64))

            if n_fixed_pts > 0:
                parts.append(fixed_pts_concat)

            all_pts = np.vstack(parts)
            e, rep_g = c_sym_energy_grad(all_pts, rep_idx, rep_w)

            # Unpack gradients
            grad_out = np.empty_like(vec)
            gpos = 0
            rpos = 0
            if k_gen > 0:
                # rep_g[:k_gen] is already tangent-projected s * grad_{g_hat} E; scale by 1/||g_raw||
                grad_out[gpos:gpos + 3 * k_gen] = (rep_g[rpos:rpos + k_gen] / norms_gen).ravel()
                gpos += 3 * k_gen
                rpos += k_gen
            for m_idx, km in enumerate(k_mirs):
                if km > 0:
                    ms = grp.mirrors[m_idx]
                    th = thetas_cur[m_idx]
                    tang = -np.sin(th)[:, None] * ms.u1[None, :] + np.cos(th)[:, None] * ms.u2[None, :]
                    grad_out[gpos:gpos + km] = np.sum(rep_g[rpos:rpos + km] * tang, axis=1)
                    gpos += km
                    rpos += km
            return e, grad_out
    else:
        # Hybrid symmetry + free points: use full c_energy_grad
        G_T = np.transpose(grp.G, (0, 2, 1))
        ms_cos_T = [np.transpose(ms.cosets, (0, 2, 1)) for ms in grp.mirrors]

        def obj_grad(vec):
            pos = 0
            parts = []
            norms_gen = None
            g_hat = None
            if k_gen > 0:
                g_raw = vec[pos:pos + 3 * k_gen].reshape(k_gen, 3)
                pos += 3 * k_gen
                norms_gen = np.linalg.norm(g_raw, axis=1, keepdims=True)
                norms_gen = np.where(norms_gen > 1e-15, norms_gen, 1.0)
                g_hat = g_raw / norms_gen
                parts.append(np.einsum("gij,mj->mgi", grp.G, g_hat).reshape(-1, 3))

            thetas_cur = []
            for m_idx, km in enumerate(k_mirs):
                ms = grp.mirrors[m_idx]
                if km > 0:
                    th = vec[pos:pos + km]
                    pos += km
                    thetas_cur.append(th)
                    p_m = np.cos(th)[:, None] * ms.u1[None, :] + np.sin(th)[:, None] * ms.u2[None, :]
                    parts.append(np.einsum("gij,mj->mgi", ms.cosets, p_m).reshape(-1, 3))
                else:
                    thetas_cur.append(np.empty(0, dtype=np.float64))

            if n_fixed_pts > 0:
                parts.append(fixed_pts_concat)

            f_raw = vec[pos:].reshape(n_free, 3)
            norms_f = np.linalg.norm(f_raw, axis=1, keepdims=True)
            norms_f = np.where(norms_f > 1e-15, norms_f, 1.0)
            f_hat = f_raw / norms_f
            parts.append(f_hat)

            all_pts = np.vstack(parts)
            e, g_full = c_energy_grad(all_pts)

            grad_out = np.empty_like(vec)
            gpos = 0
            fpos = 0
            if k_gen > 0:
                n_g = k_gen * grp.order
                g_orb = g_full[fpos:fpos + n_g].reshape(k_gen, grp.order, 3)
                fpos += n_g
                g_pb = np.einsum("gij,mgj->mi", G_T, g_orb)
                dot = np.sum(g_hat * g_pb, axis=1, keepdims=True)
                grad_out[gpos:gpos + 3 * k_gen] = ((g_pb - dot * g_hat) / norms_gen).ravel()
                gpos += 3 * k_gen
            for m_idx, km in enumerate(k_mirs):
                if km > 0:
                    ms = grp.mirrors[m_idx]
                    n_m = km * ms.size
                    g_orb = g_full[fpos:fpos + n_m].reshape(km, ms.size, 3)
                    fpos += n_m
                    g_pb = np.einsum("gij,mgj->mi", ms_cos_T[m_idx], g_orb)
                    th = thetas_cur[m_idx]
                    tang = -np.sin(th)[:, None] * ms.u1[None, :] + np.cos(th)[:, None] * ms.u2[None, :]
                    grad_out[gpos:gpos + km] = np.sum(g_pb * tang, axis=1)
                    gpos += km
            fpos += n_fixed_pts
            g_free = g_full[fpos:]
            dot_f = np.sum(f_hat * g_free, axis=1, keepdims=True)
            grad_out[gpos:] = ((g_free - dot_f * f_hat) / norms_f).ravel()
            return e, grad_out

    res = minimize(
        obj_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 0.0, "gtol": gtol, "maxcor": 20},
    )

    # Reconstruct final normalized points
    vec = res.x
    pos = 0
    gen_opt = np.empty((0, 3), dtype=np.float64)
    if k_gen > 0:
        gen_opt = normalize(vec[pos:pos + 3 * k_gen].reshape(k_gen, 3))
        pos += 3 * k_gen
    mir_opt = []
    for km in k_mirs:
        if km > 0:
            mir_opt.append(vec[pos:pos + km].tolist())
            pos += km
        else:
            mir_opt.append([])
    free_opt = None
    if n_free > 0:
        free_opt = normalize(vec[pos:].reshape(n_free, 3))

    pts_final, _, _ = build_points_from_orbits(grp, fixed_keys, mir_opt, gen_opt, free_opt)
    pts_final = normalize(pts_final)
    # Check for collapsed points
    if min_pair_dist(pts_final) < 1e-4:
        return float("inf"), pts_final
    e_final, _ = c_energy_grad(pts_final)
    if not math.isfinite(e_final):
        return float("inf"), pts_final
    return float(e_final), pts_final


def sample_random_orbits(grp: SymmetryGroup, fixed_keys, k_mirs, k_gen, n_free, rng: np.random.Generator):
    """Sample well-separated mirror-plane angles and general fundamental-domain generators."""
    all_pts = np.vstack([grp.fixed_orbits[k] for k in fixed_keys]) if fixed_keys else np.empty((0, 3), dtype=np.float64)

    mir_thetas = []
    for m_idx, km in enumerate(k_mirs):
        ms = grp.mirrors[m_idx]
        ths = []
        if km > 0:
            # Spread mirror angles evenly around [0, 2*pi) with jitter to avoid 1D arc trapping
            base_phase = float(rng.uniform(0.0, 2.0 * math.pi))
            for idx_m in range(km):
                best_th = (base_phase + 2.0 * math.pi * idx_m / max(1, km)) % (2.0 * math.pi)
                best_d2 = -1.0
                for _ in range(20):
                    th = (base_phase + 2.0 * math.pi * (idx_m + float(rng.uniform(-0.35, 0.35))) / max(1, km)) % (2.0 * math.pi)
                    p = ms.point(th)
                    orb = ms.cosets @ p
                    if ms.size > 1:
                        self_d2 = np.min(np.sum((orb[1:] - p) ** 2, axis=1))
                        if self_d2 < 1e-4:
                            continue
                    if len(all_pts) == 0:
                        best_th = th
                        break
                    d2 = float(np.min(np.sum((all_pts - p) ** 2, axis=1)))
                    if d2 > best_d2:
                        best_d2 = d2
                        best_th = th
                ths.append(best_th)
                orb = ms.cosets @ ms.point(best_th)
                all_pts = np.vstack([all_pts, orb]) if len(all_pts) > 0 else orb
        mir_thetas.append(ths)

    gens = []
    for _ in range(k_gen):
        best_u = None
        best_d2 = -1.0
        for _ in range(25):
            u = rng.normal(size=3)
            nrm = np.linalg.norm(u)
            if nrm < 1e-8:
                continue
            u = to_fd(u / nrm, grp.G)
            orb = grp.G @ u
            if grp.order > 1:
                self_d2 = float(np.min(np.sum((orb[1:] - u) ** 2, axis=1)))
                if self_d2 < 1e-4:
                    continue
            if len(all_pts) == 0:
                best_u = u
                break
            d2 = float(np.min(np.sum((all_pts - u) ** 2, axis=1)))
            if d2 > best_d2:
                best_d2 = d2
                best_u = u
        if best_u is None:
            u = rng.normal(size=3)
            best_u = to_fd(u / np.linalg.norm(u), grp.G)
        gens.append(best_u)
        orb = grp.G @ best_u
        all_pts = np.vstack([all_pts, orb]) if len(all_pts) > 0 else orb

    gen_arr = np.array(gens, dtype=np.float64) if gens else np.empty((0, 3), dtype=np.float64)

    free_arr = None
    if n_free > 0:
        frees = []
        for _ in range(n_free):
            best_u = None
            best_d2 = -1.0
            for _ in range(30):
                u = rng.normal(size=3)
                u /= np.linalg.norm(u)
                d2 = float(np.min(np.sum((all_pts - u) ** 2, axis=1))) if len(all_pts) > 0 else 1.0
                if d2 > best_d2:
                    best_d2 = d2
                    best_u = u
            frees.append(best_u)
            all_pts = np.vstack([all_pts, best_u[None, :]]) if len(all_pts) > 0 else best_u[None, :]
        free_arr = np.array(frees, dtype=np.float64)

    return mir_thetas, gen_arr, free_arr


# ---------------------------------------------------------------------------
# Strategy 1: Exact Caspar-Klug (h, k) Triangulations + Defect Placements
# ---------------------------------------------------------------------------
def icosahedron_vertices_faces():
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            verts.append([0.0, s1, s2 * phi])
            verts.append([s1, s2 * phi, 0.0])
            verts.append([s2 * phi, 0.0, s1])
    verts = normalize(np.array(verts, dtype=np.float64))
    hull = ConvexHull(verts)
    faces = []
    for tri in hull.simplices:
        a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        if np.dot(np.cross(b - a, c - a), a + b + c) < 0:
            faces.append((int(tri[0]), int(tri[2]), int(tri[1])))
        else:
            faces.append((int(tri[0]), int(tri[1]), int(tri[2])))
    return verts, faces


def caspar_klug(h: int, k: int) -> np.ndarray:
    """Construct exact Caspar-Klug (h, k) icosahedral geodesic triangulation on S^2."""
    T = h * h + h * k + k * k
    bary = []
    bound = h + k + 2
    for m in range(-bound, bound + 1):
        for n in range(-bound, bound + 1):
            A = (h + k) * m + k * n
            B = -k * m + h * n
            if A >= 0 and B >= 0 and A + B <= T:
                alpha = A / T
                beta = B / T
                gamma = 1.0 - alpha - beta
                bary.append((gamma, alpha, beta))
    verts, faces = icosahedron_vertices_faces()
    raw = []
    for i, j, l in faces:
        va, vb, vc = verts[i], verts[j], verts[l]
        for g, a, b in bary:
            p = g * va + a * vb + b * vc
            raw.append(p / np.linalg.norm(p))
    pts = dedup_points(np.array(raw, dtype=np.float64), tol=1e-6)
    assert len(pts) == 10 * T + 2, f"CK({h},{k}) expected {10*T+2}, got {len(pts)}"
    return pts


def add_or_remove_fixed_orbit(pts: np.ndarray, orbit_pts: np.ndarray, add: bool, tol: float = 1e-4) -> np.ndarray:
    tree = cKDTree(pts)
    dists, idxs = tree.query(orbit_pts)
    present = np.all(dists < tol)
    if add:
        if present:
            return None
        return np.vstack([pts, orbit_pts])
    else:
        if not present:
            return None
        mask = np.ones(len(pts), dtype=bool)
        mask[idxs] = False
        return pts[mask]


def apply_rosette_twist(pts: np.ndarray, shell_rank: int = 0, angle_deg: float = 36.0, radial_scale: float = 1.0):
    """
    Rotate the `shell_rank`-th nearest ring of 5 neighbors around each of the 12 icosahedral
    5-fold vertices by `angle_deg` (36 deg turns bare 5-fold into a pentagonal button / rosette,
    preserving I and even I_h symmetry for mirror-aligned rings!).
    """
    v12 = GROUPS["I"].fixed_orbits["12"]
    pts_new = pts.copy()
    # Classify all points by distance to nearest 5-fold vertex
    dots = pts @ v12.T  # (N, 12)
    nearest_v = np.argmax(dots, axis=1)
    max_dot = dots[np.arange(len(pts)), nearest_v]
    ang = np.arccos(np.clip(max_dot, -1.0, 1.0))

    # Find distinct ring angles > 1e-3
    ang_nz = ang[ang > 1e-3]
    if len(ang_nz) == 0:
        return None
    # Sort and cluster ring angles
    s_ang = np.sort(ang_nz)
    rings = [s_ang[0]]
    for a in s_ang[1:]:
        if a - rings[-1] > 1e-3:
            rings.append(a)
    if shell_rank >= len(rings):
        return None
    target_ang = rings[shell_rank]
    sel = np.abs(ang - target_ang) < 1e-3
    rad = math.radians(angle_deg)
    for idx in np.where(sel)[0]:
        axis = v12[nearest_v[idx]]
        R = rodrigues(axis, rad)
        p_rot = R @ pts_new[idx]
        if radial_scale != 1.0:
            # Scale angular distance from axis
            proj = np.dot(p_rot, axis) * axis
            perp = p_rot - proj
            p_rot = proj + radial_scale * perp
            p_rot /= np.linalg.norm(p_rot)
        pts_new[idx] = p_rot
    return normalize(pts_new)


def apply_th_scars(pts: np.ndarray, twist_rad: float = 0.35, stretch: float = 0.15):
    """
    Create Th-symmetric 5-7-5 grain boundary scars simultaneously at all 12 icosahedral vertices!
    Each icosahedral vertex lies on one of the 3 coordinate mirror planes of Th (x=0, y=0, z=0).
    We displace the vertex and its 1st ring in a Th-equivariant way to trigger T1 5-7-5 scar
    formation upon relaxation.
    """
    v12 = GROUPS["I"].fixed_orbits["12"]
    # Pick representative vertex v0 = (0, 1, phi)/norm on mirror plane x=0
    v0 = None
    for v in v12:
        if abs(v[0]) < 1e-6 and v[1] > 0 and v[2] > 0:
            v0 = v
            break
    # Find nearest neighbors of v0
    d2 = np.sum((pts - v0) ** 2, axis=1)
    order = np.argsort(d2)
    # Typical spacing
    if d2[order[0]] < 1e-6:
        # v0 itself is in pts
        ring = order[1:6]
        nn_dist = math.sqrt(float(d2[order[1]]))
    else:
        ring = order[0:5]
        nn_dist = math.sqrt(float(d2[order[0]]))

    # Direction perpendicular to mirror plane x=0 is e_x = (1,0,0)
    # Tangent in mirror plane x=0 perpendicular to v0:
    t_in = np.cross(np.array([1.0, 0.0, 0.0]), v0)
    t_in /= np.linalg.norm(t_in)
    t_out = np.array([1.0, 0.0, 0.0])

    # Build perturbation on all 12 vertices via Th group action
    G_Th = GROUPS["Th"].G
    # Find 12 coset reps of Th mapping v0 to all 12 vertices
    v_imgs = []
    g_reps = []
    for g in G_Th:
        vi = g @ v0
        if not any(np.allclose(vi, x, atol=1e-6) for x in v_imgs):
            v_imgs.append(vi)
            g_reps.append(g)

    pts_new = pts.copy()
    tree = cKDTree(pts)
    for g, vi in zip(g_reps, v_imgs):
        ti = g @ t_in
        to = g @ t_out
        # Find ring around vi
        dists, nbrs = tree.query(vi, k=16)
        # Displace central vertex along mirror plane and shear 1st ring to flip an edge
        for k_i, idx in enumerate(nbrs):
            p = pts[idx]
            rel = p - vi
            rel_t = rel - np.dot(rel, vi) * vi
            rn = np.linalg.norm(rel_t)
            if rn < 1e-5:
                # Central vertex: shift along mirror plane by stretch * nn_dist
                pts_new[idx] = normalize(p + stretch * nn_dist * ti)
            elif rn < 1.35 * nn_dist:
                # 1st ring: squeeze along t_out and stretch along t_in (or vice versa)
                c_in = np.dot(rel_t, ti)
                c_out = np.dot(rel_t, to)
                # Shear/pinch to trigger 5-7-5 scar
                dp = (twist_rad * c_in) * ti - (twist_rad * c_out) * to
                pts_new[idx] = normalize(p + dp)
    return normalize(pts_new)


def generate_ck_candidates(n: int, rng: np.random.Generator) -> list:
    """
    Generate Strategy 1 candidates: exact Caspar-Klug (h, k) triangulations and
    exact 12/20/30/60 defect-modified CK structures, relaxed in I_h / I / subgroups.
    Returns list of (energy, label, pts).
    """
    candidates = []
    grp_Ih = GROUPS["Ih"]
    grp_I = GROUPS["I"]
    orb12 = grp_I.fixed_orbits["12"]
    orb20 = grp_I.fixed_orbits["20"]
    orb30 = grp_I.fixed_orbits["30"]
    maxiter = 500 if n <= 2000 else 350

    def try_relax_seed(pts_seed, label, prefer_ih=True):
        if pts_seed is None or len(pts_seed) != n:
            return
        pts_seed = normalize(pts_seed)
        if min_pair_dist(pts_seed) < 1e-5:
            return
        # Try Ih first if requested and compatible
        if prefer_ih:
            dec = decompose_into_orbits(pts_seed, grp_Ih, tol=1e-4)
            if dec is not None:
                fkeys, mths, gvecs = dec
                e, p_opt = optimize_orbit_state(grp_Ih, fkeys, mths, gvecs, maxiter=maxiter, gtol=1e-9)
                if math.isfinite(e):
                    candidates.append((e, f"{label}[Ih]", p_opt))
                    print(f"    [CK N={n}] {label}[Ih]: E={e:.8f} (gap={e-RECORDS[n][0]:+.6f})", flush=True)
                    # Also try relaxing in chiral I with tiny twist to catch chiral instability
                    dec_i = decompose_into_orbits(p_opt, grp_I, tol=1e-4)
                    if dec_i is not None:
                        fk_i, mt_i, gv_i = dec_i
                        if len(gv_i) > 0:
                            gv_pert = normalize(gv_i + rng.normal(scale=1e-3, size=gv_i.shape))
                            e_i, p_i = optimize_orbit_state(grp_I, fk_i, mt_i, gv_pert, maxiter=maxiter, gtol=1e-9)
                            if math.isfinite(e_i) and e_i < e - 1e-7:
                                candidates.append((e_i, f"{label}[Ih->I]", p_i))
                                print(f"    [CK N={n}] {label}[Ih->I]: E={e_i:.8f} (gap={e_i-RECORDS[n][0]:+.6f})", flush=True)
                    return

        # Try chiral I
        dec = decompose_into_orbits(pts_seed, grp_I, tol=1e-4)
        if dec is not None:
            fkeys, mths, gvecs = dec
            e, p_opt = optimize_orbit_state(grp_I, fkeys, mths, gvecs, maxiter=maxiter, gtol=1e-9)
            if math.isfinite(e):
                candidates.append((e, f"{label}[I]", p_opt))
                print(f"    [CK N={n}] {label}[I]: E={e:.8f} (gap={e-RECORDS[n][0]:+.6f})", flush=True)
                return

        # Try D5d, D5, Th, Td, T, C3v, C3
        for gname in ("D5d", "D5", "Th", "Td", "T", "C3v", "C3"):
            dec = decompose_into_orbits(pts_seed, GROUPS[gname], tol=1e-4)
            if dec is not None:
                fkeys, mths, gvecs = dec
                e, p_opt = optimize_orbit_state(GROUPS[gname], fkeys, mths, gvecs, maxiter=maxiter, gtol=1e-8)
                if math.isfinite(e):
                    candidates.append((e, f"{label}[{gname}]", p_opt))
                    print(f"    [CK N={n}] {label}[{gname}]: E={e:.8f} (gap={e-RECORDS[n][0]:+.6f})", flush=True)
                    return

        # Fallback: direct 3N L-BFGS-B relaxation
        e, p_opt = fast_relax_3n(pts_seed, maxiter=300)
        if math.isfinite(e):
            candidates.append((e, f"{label}[3N]", p_opt))
            print(f"    [CK N={n}] {label}[3N]: E={e:.8f} (gap={e-RECORDS[n][0]:+.6f})", flush=True)

    def try_remove_60_orbits(pts_base, base_label, max_trials=10):
        """Remove one 60-orbit (preferring mirror orbits in Ih, or nearest to 12/20/30 axes)."""
        # First try Ih mirror-plane 60-orbits if pts_base is Ih
        dec_ih = decompose_into_orbits(pts_base, grp_Ih, tol=1e-4)
        if dec_ih is not None:
            fkeys, mths, gvecs = dec_ih
            ths = mths[0]
            # Sort mirror orbits by proximity to 12-fold, 20-fold, 30-fold axes
            ms = grp_Ih.mirrors[0]
            for idx in range(min(len(ths), max_trials)):
                new_ths = [ths[:idx] + ths[idx + 1:]]
                p_sub, _, _ = build_points_from_orbits(grp_Ih, fkeys, new_ths, gvecs)
                try_relax_seed(p_sub, f"{base_label}-mir60#{idx}", prefer_ih=True)
            return
        # Otherwise chiral I: remove one 60-orbit (prioritize those closest to 12, 20, 30 axes)
        dec_i = decompose_into_orbits(pts_base, grp_I, tol=1e-4)
        if dec_i is not None:
            fkeys, mths, gvecs = dec_i
            if len(gvecs) == 0:
                return
            # Score each generator by min distance to 12, 20, 30 axes
            d12 = np.min(np.linalg.norm(gvecs[:, None, :] - orb12[None, :, :], axis=2), axis=1)
            d20 = np.min(np.linalg.norm(gvecs[:, None, :] - orb20[None, :, :], axis=2), axis=1)
            d30 = np.min(np.linalg.norm(gvecs[:, None, :] - orb30[None, :, :], axis=2), axis=1)
            picks = list(dict.fromkeys(
                np.argsort(d12)[:3].tolist() + np.argsort(d20)[:3].tolist() + np.argsort(d30)[:3].tolist()
            ))[:max_trials]
            for idx in picks:
                new_g = np.delete(gvecs, idx, axis=0)
                p_sub, _, _ = build_points_from_orbits(grp_I, fkeys, [], new_g)
                try_relax_seed(p_sub, f"{base_label}-orb60#{idx}", prefer_ih=False)

    def try_add_60_orbits(pts_base, base_label, n_add=1):
        """Add n_add 60-orbits near 12-vertex, 20-face, 30-edge, or largest holes."""
        dec_ih = decompose_into_orbits(pts_base, grp_Ih, tol=1e-4)
        if dec_ih is not None:
            fkeys, mths, gvecs = dec_ih
            ms = grp_Ih.mirrors[0]
            # Candidate angles on x=0 mirror plane near 2-fold (z), 5-fold (0,1,phi), 3-fold (0,1/phi,phi)
            phi = (1.0 + math.sqrt(5.0)) / 2.0
            a2 = math.pi / 2.0
            a5 = math.atan2(phi, 1.0)
            a3 = math.atan2(phi, 1.0 / phi)
            cand_thetas = [
                a5 + 0.04, a5 - 0.04, a2 - 0.04, a3 + 0.04, a3 - 0.04,
                0.5 * (a5 + a2), 0.5 * (a5 + a3), 0.5 * (a2 + a3),
            ]
            if n_add == 1:
                for idx, th in enumerate(cand_thetas):
                    p_new = ms.point(th)
                    if np.min(np.linalg.norm(pts_base - p_new, axis=1)) < 1e-3:
                        continue
                    new_ths = [mths[0] + [th]]
                    p_aug, _, _ = build_points_from_orbits(grp_Ih, fkeys, new_ths, gvecs)
                    try_relax_seed(p_aug, f"{base_label}+mir60#{idx}", prefer_ih=True)
            elif n_add == 2:
                # Add one general 120-orbit OR two mirror 60-orbits
                for idx, (t1, t2) in enumerate([(a5 - 0.04, a2 - 0.04), (a5 + 0.04, a3 - 0.04), (a2 - 0.03, a3 + 0.03)]):
                    new_ths = [mths[0] + [t1, t2]]
                    p_aug, _, _ = build_points_from_orbits(grp_Ih, fkeys, new_ths, gvecs)
                    if min_pair_dist(p_aug) > 1e-4:
                        try_relax_seed(p_aug, f"{base_label}+2mir60#{idx}", prefer_ih=True)
                # Also add 1 general 120-orbit in Schwarz triangle interior
                u_int = normalize(np.array([0.15, 0.45, 0.88]))
                g_aug = np.vstack([gvecs, u_int[None, :]]) if len(gvecs) > 0 else u_int[None, :]
                p_aug, _, _ = build_points_from_orbits(grp_Ih, fkeys, mths, g_aug)
                if min_pair_dist(p_aug) > 1e-4:
                    try_relax_seed(p_aug, f"{base_label}+gen120", prefer_ih=True)
            return

        dec_i = decompose_into_orbits(pts_base, grp_I, tol=1e-4)
        if dec_i is not None and n_add == 1:
            fkeys, mths, gvecs = dec_i
            # Place 1 new 60-orbit at largest Voronoi hole or near 12/20/30 axes
            hull = ConvexHull(pts_base)
            # Find biggest triangle circumcenter
            tri_pts = pts_base[hull.simplices]
            centers = normalize(np.mean(tri_pts, axis=1))
            tree = cKDTree(pts_base)
            dists, _ = tree.query(centers)
            top_holes = centers[np.argsort(-dists)[:4]]
            for idx, u in enumerate(top_holes):
                u_fd = to_fd(u, grp_I.G)
                orb = grp_I.G @ u_fd
                if min_pair_dist(orb) < 1e-3:
                    continue
                g_aug = np.vstack([gvecs, u_fd[None, :]]) if len(gvecs) > 0 else u_fd[None, :]
                p_aug, _, _ = build_points_from_orbits(grp_I, fkeys, [], g_aug)
                try_relax_seed(p_aug, f"{base_label}+orb60#{idx}", prefer_ih=False)

    def try_adjust_points_free(pts_base, target_n, base_label):
        """Add points at largest Delaunay holes or remove highest-energy/closest points."""
        cur = pts_base.copy()
        diff = target_n - len(cur)
        if diff > 0:
            # Iteratively insert at largest circumcenter
            for _ in range(diff):
                hull = ConvexHull(cur)
                centers = normalize(np.mean(cur[hull.simplices], axis=1))
                tree = cKDTree(cur)
                d, _ = tree.query(centers)
                cur = np.vstack([cur, centers[int(np.argmax(d))][None, :]])
            try_relax_seed(cur, f"{base_label}+{diff}holes", prefer_ih=False)
        elif diff < 0:
            # Iteratively remove point with highest local Coulomb energy
            for _ in range(-diff):
                # Pairwise inverse distance sum
                dmat = np.linalg.norm(cur[:, None, :] - cur[None, :, :], axis=2)
                np.fill_diagonal(dmat, np.inf)
                loc_e = np.sum(1.0 / dmat, axis=1)
                cur = np.delete(cur, int(np.argmax(loc_e)), axis=0)
            try_relax_seed(cur, f"{base_label}{diff}hiE", prefer_ih=False)

    def try_d5_belt_adjust(pts_base, target_n, base_label):
        """Align a 5-fold vertex to +z (preserving D5/D5d) and insert/remove equatorial rings of 10."""
        v5 = grp_I.fixed_orbits["12"][0]
        # Rotate v5 -> (0, 0, 1)
        axis = np.cross(v5, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(axis) > 1e-9:
            ang = math.acos(np.clip(float(v5[2]), -1.0, 1.0))
            R = rodrigues(axis, ang)
        else:
            R = np.eye(3)
        p_al = normalize((R @ pts_base.T).T)
        diff = target_n - len(p_al)
        if diff % 10 != 0:
            return
        n_rings = abs(diff) // 10
        if diff > 0:
            # Add n_rings equatorial 10-orbits of D5
            pts_list = [p_al]
            for r in range(n_rings):
                z_off = (r - 0.5 * (n_rings - 1)) * 0.06
                rho = math.sqrt(max(0.01, 1.0 - z_off * z_off))
                ang0 = 0.17 + 0.31 * r
                u = np.array([rho * math.cos(ang0), rho * math.sin(ang0), z_off])
                pts_list.append(GROUPS["D5"].G @ u)
            try_relax_seed(np.vstack(pts_list), f"{base_label}+D5belt({diff})", prefer_ih=False)
        else:
            # Remove n_rings D5 orbits closest to equator
            dec = decompose_into_orbits(p_al, GROUPS["D5"], tol=1e-4)
            if dec is not None:
                fk, mt, gv = dec
                if len(gv) >= n_rings:
                    order = np.argsort(np.abs(gv[:, 2]))
                    gv_new = np.delete(gv, order[:n_rings], axis=0)
                    p_sub, _, _ = build_points_from_orbits(GROUPS["D5"], fk, mt, gv_new)
                    try_relax_seed(p_sub, f"{base_label}-D5belt({-diff})", prefer_ih=False)

    # ---- Per-N Caspar-Klug & Defect Constructions ----
    if n == 532:
        for h, k in [(5, 3), (7, 0), (6, 2), (7, 1), (4, 4)]:
            ck = caspar_klug(h, k)
            try_d5_belt_adjust(ck, 532, f"CK({h},{k})")
            try_adjust_points_free(ck, 532, f"CK({h},{k})")

    elif n == 743:
        # CK(5,5)=752 minus 9 around a 3-fold axis (C3v) or highest-E
        ck55 = caspar_klug(5, 5)
        try_adjust_points_free(ck55, 743, "CK(5,5)")
        # Align a 3-fold face center to +z -> exact C3v symmetry -> remove 9 points
        v3 = grp_I.fixed_orbits["20"][0]
        axis = np.cross(v3, np.array([0.0, 0.0, 1.0]))
        R = rodrigues(axis, math.acos(np.clip(float(v3[2]), -1.0, 1.0)))
        p_al = normalize((R @ ck55.T).T)
        # Try aligning a C3v mirror plane to y=0
        # Simply remove 3 nearest 3-fold rings (or 1 6-ring + 1 3-ring) around north pole
        z_order = np.argsort(-p_al[:, 2])
        # Exclude north pole (idx 0), remove next 9 points (which form a 3-ring + 6-ring or 3x3-ring)
        for start_idx in (0, 1, 4):
            mask = np.ones(len(p_al), dtype=bool)
            mask[z_order[start_idx:start_idx + 9]] = False
            try_relax_seed(p_al[mask], f"CK(5,5)-9pole#{start_idx}", prefer_ih=False)
        # Also CK(8,1)=732 + 11 holes
        try_adjust_points_free(caspar_klug(8, 1), 743, "CK(8,1)")

    elif n == 752:
        # Exact achiral CK(5,5) -> Ih!
        ck55 = caspar_klug(5, 5)
        try_relax_seed(ck55, "CK(5,5)", prefer_ih=True)
        for sr in (0, 1):
            try_relax_seed(apply_rosette_twist(ck55, shell_rank=sr, angle_deg=36.0), f"CK(5,5)ros{sr}", prefer_ih=True)
        # CK(8,1)=732 + 20 face centers = 752 [I]
        p_81 = add_or_remove_fixed_orbit(caspar_klug(8, 1), orb20, add=True)
        try_relax_seed(p_81, "CK(8,1)+20", prefer_ih=False)
        # CK(9,0)=812 - 60 [Ih]
        try_remove_60_orbits(caspar_klug(9, 0), "CK(9,0)", max_trials=6)

    elif n == 812:
        # Exact achiral CK(9,0) -> Ih!
        ck90 = caspar_klug(9, 0)
        try_relax_seed(ck90, "CK(9,0)", prefer_ih=True)
        for sr in (0, 1):
            try_relax_seed(apply_rosette_twist(ck90, shell_rank=sr, angle_deg=36.0), f"CK(9,0)ros{sr}", prefer_ih=True)
        # CK(5,5)=752 + 60 [Ih]
        try_add_60_orbits(caspar_klug(5, 5), "CK(5,5)", n_add=1)
        # CK(7,3)=792 + 20 face centers = 812 [I]
        try_relax_seed(add_or_remove_fixed_orbit(caspar_klug(7, 3), orb20, add=True), "CK(7,3)+20", prefer_ih=False)
        # CK(8,2)=842 - 30 edge midpoints = 812 [I]
        try_relax_seed(add_or_remove_fixed_orbit(caspar_klug(8, 2), orb30, add=False), "CK(8,2)-30", prefer_ih=False)

    elif n == 912:
        # TWO exact chiral CK lattices: (9,1) and (6,5)!
        for h, k in [(9, 1), (6, 5)]:
            ck = caspar_klug(h, k)
            try_relax_seed(ck, f"CK({h},{k})", prefer_ih=False)
            for sr in (0, 1):
                try_relax_seed(apply_rosette_twist(ck, shell_rank=sr, angle_deg=36.0), f"CK({h},{k})ros{sr}", prefer_ih=False)
        # CK(7,4)=932 - 20 face centers = 912 [I]
        try_relax_seed(add_or_remove_fixed_orbit(caspar_klug(7, 4), orb20, add=False), "CK(7,4)-20", prefer_ih=False)
        # CK(8,3)=972 - 60 = 912 [I]
        try_remove_60_orbits(caspar_klug(8, 3), "CK(8,3)", max_trials=6)

    elif n == 972:
        # Exact chiral CK(8,3)!
        ck83 = caspar_klug(8, 3)
        try_relax_seed(ck83, "CK(8,3)", prefer_ih=False)
        for sr in (0, 1):
            try_relax_seed(apply_rosette_twist(ck83, shell_rank=sr, angle_deg=36.0), f"CK(8,3)ros{sr}", prefer_ih=False)
        # CK(10,0)=1002 - 30 edge midpoints = 972 [Ih!]
        try_relax_seed(add_or_remove_fixed_orbit(caspar_klug(10, 0), orb30, add=False), "CK(10,0)-30", prefer_ih=True)
        # CK(9,1)=912 + 60, CK(6,5)=912 + 60
        try_add_60_orbits(caspar_klug(9, 1), "CK(9,1)", n_add=1)
        try_add_60_orbits(caspar_klug(6, 5), "CK(6,5)", n_add=1)
        # CK(9,2)=1032 - 60
        try_remove_60_orbits(caspar_klug(9, 2), "CK(9,2)", max_trials=5)

    elif n == 1382:
        # CK(12,0)=1442 - 60 [Ih]
        try_remove_60_orbits(caspar_klug(12, 0), "CK(12,0)", max_trials=12)
        # CK(9,4)=1332 + 20 + 30 = 1382 [I]
        for h, k in [(9, 4), (11, 1)]:
            p = add_or_remove_fixed_orbit(caspar_klug(h, k), orb20, add=True)
            p = add_or_remove_fixed_orbit(p, orb30, add=True) if p is not None else None
            try_relax_seed(p, f"CK({h},{k})+20+30", prefer_ih=False)
        # CK(8,5)=1292 + 30 + 60 = 1382 [I]
        p85 = add_or_remove_fixed_orbit(caspar_klug(8, 5), orb30, add=True)
        if p85 is not None:
            try_add_60_orbits(p85, "CK(8,5)+30", n_add=1)
        # CK(7,7)=1472 - 30 - 60 = 1382 [Ih]
        p77 = add_or_remove_fixed_orbit(caspar_klug(7, 7), orb30, add=False)
        if p77 is not None:
            try_remove_60_orbits(p77, "CK(7,7)-30", max_trials=8)
        # CK(10,3)=1392 - 10 [D5]
        try_d5_belt_adjust(caspar_klug(10, 3), 1382, "CK(10,3)")

    elif n == 2000:
        # CK(11,5)=2012 - 12 vertices = 2000 [I]!
        ck11_5 = caspar_klug(11, 5)
        p_2000 = add_or_remove_fixed_orbit(ck11_5, orb12, add=False)
        try_relax_seed(p_2000, "CK(11,5)-12", prefer_ih=False)
        if p_2000 is not None:
            for sr in (0, 1):
                try_relax_seed(apply_rosette_twist(p_2000, shell_rank=sr, angle_deg=36.0), f"CK(11,5)-12ros{sr}", prefer_ih=False)
        # CK(14,0)=1962 - 12 - 30 + 20 + 60 = 2000 [Ih]!
        p14 = add_or_remove_fixed_orbit(caspar_klug(14, 0), orb12, add=False)
        p14 = add_or_remove_fixed_orbit(p14, orb30, add=False) if p14 is not None else None
        p14 = add_or_remove_fixed_orbit(p14, orb20, add=True) if p14 is not None else None
        if p14 is not None:
            try_add_60_orbits(p14, "CK(14,0)-12-30+20", n_add=1)
        # CK(10,6)=1962 - 12 - 30 + 20 + 60 = 2000 [I]!
        p106 = add_or_remove_fixed_orbit(caspar_klug(10, 6), orb12, add=False)
        p106 = add_or_remove_fixed_orbit(p106, orb30, add=False) if p106 is not None else None
        p106 = add_or_remove_fixed_orbit(p106, orb20, add=True) if p106 is not None else None
        if p106 is not None:
            try_add_60_orbits(p106, "CK(10,6)-12-30+20", n_add=1)
        # CK(8,8)=1922 - 12 - 30 + 120 = 2000 [Ih]!
        p88 = add_or_remove_fixed_orbit(caspar_klug(8, 8), orb12, add=False)
        p88 = add_or_remove_fixed_orbit(p88, orb30, add=False) if p88 is not None else None
        if p88 is not None:
            try_add_60_orbits(p88, "CK(8,8)-12-30", n_add=2)
        # CK(12,4)=2082 - 12 - 30 + 20 - 60 = 2000 [I]!
        p124 = add_or_remove_fixed_orbit(caspar_klug(12, 4), orb12, add=False)
        p124 = add_or_remove_fixed_orbit(p124, orb30, add=False) if p124 is not None else None
        p124 = add_or_remove_fixed_orbit(p124, orb20, add=True) if p124 is not None else None
        if p124 is not None:
            try_remove_60_orbits(p124, "CK(12,4)-12-30+20", max_trials=6)
        # CK(13,2)=1992 + 8 (Th 3-fold axes) = 2000 [T]!
        p132 = add_or_remove_fixed_orbit(caspar_klug(13, 2), GROUPS["Th"].fixed_orbits["8"], add=True)
        try_relax_seed(p132, "CK(13,2)+8", prefer_ih=False)

    elif n == 2832:
        # Exact chiral CK(13,6)!
        ck136 = caspar_klug(13, 6)
        try_relax_seed(ck136, "CK(13,6)", prefer_ih=False)
        for sr in (0, 1):
            try_relax_seed(apply_rosette_twist(ck136, shell_rank=sr, angle_deg=36.0), f"CK(13,6)ros{sr}", prefer_ih=False)
        # CK(17,0)=2892 - 60 [Ih]!
        try_remove_60_orbits(caspar_klug(17, 0), "CK(17,0)", max_trials=12)
        # CK(12,7)=2772 + 60 [I]!
        try_add_60_orbits(caspar_klug(12, 7), "CK(12,7)", n_add=1)
        # CK(15,3)=2792 - 20 + 60 = 2832 [I]!
        p153 = add_or_remove_fixed_orbit(caspar_klug(15, 3), orb20, add=False)
        if p153 is not None:
            try_add_60_orbits(p153, "CK(15,3)-20", n_add=1)

    elif n == 4352:
        # CK(12,12)=4322 - 30 + 60 = 4352 [Ih]! (Splits 30 edge midpoints into mirror 60-orbit!)
        ck1212 = caspar_klug(12, 12)
        p1212_m30 = add_or_remove_fixed_orbit(ck1212, orb30, add=False)
        if p1212_m30 is not None:
            try_add_60_orbits(p1212_m30, "CK(12,12)-30", n_add=1)
        # CK(21,0)=4412 - 60 = 4352 [Ih]!
        try_remove_60_orbits(caspar_klug(21, 0), "CK(21,0)", max_trials=12)
        # CK(15,9)=4412 - 60 = 4352 [I]!
        try_remove_60_orbits(caspar_klug(15, 9), "CK(15,9)", max_trials=8)
        # CK(13,11)=4332 + 20 face centers = 4352 [I]!
        try_relax_seed(add_or_remove_fixed_orbit(caspar_klug(13, 11), orb20, add=True), "CK(13,11)+20", prefer_ih=False)
        # CK(18,5)=4392 + 20 - 60 = 4352 [I]!
        p185 = add_or_remove_fixed_orbit(caspar_klug(18, 5), orb20, add=True)
        if p185 is not None:
            try_remove_60_orbits(p185, "CK(18,5)+20", max_trials=6)
        # CK(17,6)=4272 + 20 + 60, CK(19,3)=4272 + 20 + 60
        for h, k in [(17, 6), (19, 3)]:
            p = add_or_remove_fixed_orbit(caspar_klug(h, k), orb20, add=True)
            if p is not None:
                try_add_60_orbits(p, f"CK({h},{k})+20", n_add=1)

    # Also try Th-symmetric 5-7-5 scar creation AND rosette twists on the best CK candidates!
    candidates.sort(key=lambda t: t[0])
    top_for_scars = candidates[:3]
    for e0, lbl0, p0 in top_for_scars:
        # Try rosette twist on already-relaxed CK state
        for sr in (0, 1):
            p_ros = apply_rosette_twist(p0, shell_rank=sr, angle_deg=36.0)
            if p_ros is not None:
                try_relax_seed(p_ros, f"{lbl0}+ros{sr}", prefer_ih=("Ih" in lbl0))
        # Try Th-symmetric 5-7-5 scars (especially powerful for N >= 752!)
        if n >= 752:
            for twist, stretch in [(0.35, 0.18), (-0.35, 0.18), (0.50, 0.25), (-0.50, -0.20)]:
                p_sc = apply_th_scars(p0, twist_rad=twist, stretch=stretch)
                dec_th = decompose_into_orbits(p_sc, GROUPS["Th"], tol=2e-3)
                if dec_th is not None:
                    fk, mt, gv = dec_th
                    e_sc, p_opt = optimize_orbit_state(GROUPS["Th"], fk, mt, gv, maxiter=maxiter, gtol=1e-8)
                    if math.isfinite(e_sc):
                        candidates.append((e_sc, f"{lbl0}+ThScar({twist:+.2f})", p_opt))
                        if e_sc < e0:
                            print(f"    [SCAR IMPROVE N={n}] {lbl0}+ThScar: {e0:.6f} -> {e_sc:.6f} (gap={e_sc-RECORDS[n][0]:+.6f})", flush=True)
                else:
                    # Relax directly in 3N if chiral (not Th-invariant)
                    e_sc, p_opt = fast_relax_3n(p_sc, maxiter=250)
                    if math.isfinite(e_sc) and e_sc < e0 + 1.0:
                        candidates.append((e_sc, f"{lbl0}+3NScar({twist:+.2f})", p_opt))
                        if e_sc < e0:
                            print(f"    [SCAR IMPROVE N={n}] {lbl0}+3NScar: {e0:.6f} -> {e_sc:.6f} (gap={e_sc-RECORDS[n][0]:+.6f})", flush=True)

    candidates.sort(key=lambda t: t[0])
    return candidates


# ---------------------------------------------------------------------------
# Strategy 2a: Randomized Fundamental-Domain Symmetry Sweeps (40 seeds/group)
# ---------------------------------------------------------------------------
def enumerate_group_decompositions(n: int, gname: str):
    """
    Return a list of valid (fixed_keys, k_mirs, k_gen, n_free) tuples for group gname and size n,
    sampling physically realistic mirror-orbit counts.
    """
    grp = GROUPS[gname]
    fixed_items = list(grp.fixed_orbits.items())
    # All subsets of fixed orbits
    fixed_combos = [[]]
    for key, fpts in fixed_items:
        fixed_combos = fixed_combos + [c + [key] for c in fixed_combos]

    decomps = []
    # Expected points on mirror planes ~ sqrt(N)
    est_mir_pts = math.sqrt(math.pi * n)

    for fkeys in fixed_combos:
        n_fix = sum(len(grp.fixed_orbits[k]) for k in fkeys)
        rem = n - n_fix
        if rem < 0:
            continue
        if len(grp.mirrors) == 0:
            if rem % grp.order == 0:
                decomps.append((fkeys, [], rem // grp.order, 0))
        elif len(grp.mirrors) == 1:
            ms = grp.mirrors[0]
            if rem % ms.size != 0:
                continue
            # rem = km * ms.size + kg * grp.order (with grp.order = 2 * ms.size)
            units = rem // ms.size  # km + 2*kg = units
            parity = units % 2
            # Prefer small km (0 or 1) to avoid 1D mirror-arc trapping, plus a couple moderate values
            ideal_km = max(parity, min(units, int(round(0.35 * est_mir_pts / ms.size))))
            if ideal_km % 2 != parity:
                ideal_km = max(parity, ideal_km - 1)
            cand_kms = sorted(set(
                km for km in [parity, parity + 2, ideal_km]
                if 0 <= km <= units and km % 2 == parity
            ))
            for km in cand_kms:
                kg = (units - km) // 2
                decomps.append((fkeys, [km], kg, 0))
        elif len(grp.mirrors) == 2:
            ms0, ms1 = grp.mirrors[0], grp.mirrors[1]
            assert ms0.size == ms1.size and grp.order == 2 * ms0.size
            if rem % ms0.size != 0:
                continue
            units = rem // ms0.size  # km0 + km1 + 2*kg = units
            parity = units % 2
            # Prefer small mirror counts to avoid 1D trapping
            if parity == 0:
                pairs = [(0, 0), (1, 1), (2, 0), (0, 2)]
            else:
                pairs = [(1, 0), (0, 1), (2, 1), (1, 2)]
            for km0, km1 in pairs:
                if km0 + km1 <= units and (units - km0 - km1) % 2 == 0:
                    kg = (units - km0 - km1) // 2
                    decomps.append((fkeys, [km0, km1], kg, 0))

    # For odd prime 743 on D5/C5, allow minimal n_free if no exact decomp exists
    if not decomps and gname in ("D5", "C5", "D5d", "D5h"):
        for fkeys in fixed_combos:
            n_fix = sum(len(grp.fixed_orbits[k]) for k in fkeys)
            rem = n - n_fix
            if rem < 0:
                continue
            n_free = rem % grp.order
            if 1 <= n_free <= 3:
                decomps.append((fkeys, [0] * len(grp.mirrors), rem // grp.order, n_free))
                break

    return decomps


def run_symmetry_sweeps(n: int, rng: np.random.Generator, n_seeds: int = 40) -> list:
    """
    Run randomized fundamental-domain sweeps with `n_seeds` seeds per symmetry group.
    """
    if n in (532, 752, 2000, 2832):
        group_list = ["Ih", "I", "D5", "D5d", "D5h", "T", "Th", "Td", "C5", "C3"]
    elif n == 743:
        group_list = ["D5", "D5d", "D5h", "T", "Th", "Td", "C5", "C3", "D3", "C3v", "D3h"]
    elif n in (812, 912, 972, 1382):
        group_list = ["Ih", "I", "D5", "D5d", "D5h", "T", "Th", "Td", "D3"]
    else:
        # 4352
        group_list = ["Ih", "I", "D5", "D5d", "D5h", "T", "Th", "Td"]

    results = []
    for gname in group_list:
        decomps = enumerate_group_decompositions(n, gname)
        if not decomps:
            continue
        grp = GROUPS[gname]
        # Scale maxiter cleanly so all 10 N complete with 40 seeds/group within reasonable time
        if n <= 1000:
            maxiter = 250 if grp.order >= 5 else 180
        elif n <= 1500:
            maxiter = 220 if grp.order >= 10 else 150
        elif n <= 2100:
            maxiter = 200 if grp.order >= 10 else 100
        elif n <= 3000:
            maxiter = 170 if grp.order >= 10 else 75
        else:
            maxiter = 150 if grp.order >= 20 else 110

        t0 = time.time()
        best_g_e = float("inf")
        best_g_item = None
        g_cands = []

        for s in range(n_seeds):
            fkeys, k_mirs, k_gen, n_free = decomps[s % len(decomps)]
            mths, gvecs, frees = sample_random_orbits(grp, fkeys, k_mirs, k_gen, n_free, rng)
            e, pts = optimize_orbit_state(grp, fkeys, mths, gvecs, frees, maxiter=maxiter, gtol=1e-7)
            if math.isfinite(e):
                lbl = f"{gname}(f={'+'.join(fkeys) or '0'},m={k_mirs},g={k_gen})"
                g_cands.append((e, lbl, pts))
                if e < best_g_e:
                    best_g_e = e
                    best_g_item = (e, lbl, pts)

        g_cands.sort(key=lambda t: t[0])
        # Keep top 2 distinct per group
        kept = 0
        for item in g_cands:
            if kept == 0 or abs(item[0] - results[-1][0]) > 1e-4:
                results.append(item)
                kept += 1
                if kept >= 2:
                    break
        dt = time.time() - t0
        if best_g_item is not None:
            print(
                f"    [SYM N={n} {gname:3s} x{n_seeds:2d}] best E={best_g_e:.8f} "
                f"(gap={best_g_e-RECORDS[n][0]:+.6f}) in {dt:.1f}s",
                flush=True,
            )

    results.sort(key=lambda t: t[0])
    return results


# ---------------------------------------------------------------------------
# Strategy 2b: Local 5-7 Disclination / Defect-Pair Basin-Hopping Perturbations
# ---------------------------------------------------------------------------
def fast_relax_3n(pts: np.ndarray, maxiter: int = 200, gtol: float = 1e-7):
    n = pts.shape[0]
    def obj_grad(vec):
        e, g = c_energy_grad(vec.reshape(n, 3))
        return e, g.ravel()
    res = minimize(
        obj_grad,
        normalize(pts).ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 0.0, "gtol": gtol, "maxcor": 15},
    )
    p_opt = normalize(res.x.reshape(n, 3))
    if min_pair_dist(p_opt) < 1e-4:
        return float("inf"), p_opt
    e_opt, _ = c_energy_grad(p_opt)
    return float(e_opt), p_opt


def spherical_delaunay_info(pts: np.ndarray):
    """Compute exact spherical Delaunay adjacency, degrees, and 5/7 defect lists via ConvexHull."""
    hull = ConvexHull(pts)
    n = len(pts)
    adj = [set() for _ in range(n)]
    edge_tris = {}
    for tri in hull.simplices:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_tris.setdefault(key, []).append(opp)
    deg = np.array([len(s) for s in adj], dtype=np.int32)
    defects5 = np.where(deg <= 5)[0]
    defects7 = np.where(deg >= 7)[0]
    pairs_57 = []
    for u in defects5:
        for v in adj[u]:
            if deg[v] >= 7:
                pairs_57.append((int(u), int(v)))
    return hull.simplices, adj, edge_tris, deg, defects5, defects7, pairs_57


def local_energies(pts: np.ndarray) -> np.ndarray:
    """Fast per-particle Coulomb potential sum."""
    n = len(pts)
    # Chunked to avoid huge memory at N=4352
    loc = np.zeros(n, dtype=np.float64)
    chunk = 512
    for i in range(0, n, chunk):
        j_end = min(n, i + chunk)
        diff = pts[i:j_end, None, :] - pts[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        for r in range(j_end - i):
            d2[r, i + r] = np.inf
        loc[i:j_end] = np.sum(1.0 / np.sqrt(d2), axis=1)
    return loc


def perturb_defect_pair(pts: np.ndarray, move_type: int, rng: np.random.Generator) -> np.ndarray:
    """
    Geometrically targeted 5-7 disclination / topological defect moves on S^2:
      0: Targeted bare-5-to-575-scar T1 diamond swap (converts bare 5-fold vertices like D5 poles into 5-7-5 scars!)
      1: Local 5-7 defect-pair patch kick (tangential twist + shear of 1-ring)
      2: Single 5-fold defect pentagonal rosette rotation (36 deg)
      3: High-energy charge transfer (remove crowded/high-E point, insert at largest triangle)
      4: Multi-defect (2-4 simultaneous) T1 edge-flip / scar glide
    """
    p = pts.copy()
    n = len(p)
    simplices, adj, edge_tris, deg, def5, def7, pairs_57 = spherical_delaunay_info(p)
    avg_d = math.sqrt(4.0 * math.pi / n)

    if move_type == 0:
        # Specifically target bare 5-fold disclinations (no 7-fold neighbor) to nucleate 5-7-5 scars!
        bare5 = [int(v) for v in def5 if all(deg[nb] < 7 for nb in adj[v])]
        targets = bare5 if bare5 else ([int(v) for v in def5] if len(def5) > 0 else [int(rng.integers(n))])
        # Try flipping 1 or 2 bare-5 vertices at once (e.g. both poles of D5!)
        n_pick = min(len(targets), 2 if (len(bare5) == 2 and rng.random() < 0.6) else 1)
        chosen = rng.choice(targets, size=n_pick, replace=False)
        for v in chosen:
            # Find a 1st-ring edge (u, w) opposite v (forming diamond (u, w, v, q))
            nbrs = list(adj[v])
            ring_edges = []
            for i_a in range(len(nbrs)):
                for i_b in range(i_a + 1, len(nbrs)):
                    u, w = nbrs[i_a], nbrs[i_b]
                    key = (u, w) if u < w else (w, u)
                    if key in edge_tris and len(edge_tris[key]) == 2 and v in edge_tris[key]:
                        q = edge_tris[key][0] if edge_tris[key][1] == v else edge_tris[key][1]
                        ring_edges.append((u, w, q))
            if ring_edges:
                u, w, q = ring_edges[int(rng.integers(len(ring_edges)))]
                # True T1 diagonal swap: swap edge (u, w) -> (v, q) strongly past the saddle!
                mid = normalize(p[u] + p[w] + p[v] + p[q])
                duw = p[w] - p[u]
                dvq = p[q] - p[v]
                # Make (v, q) shorter (~0.75 * avg_d) and (u, w) longer (~1.45 * avg_d)
                duw_hat = duw - np.dot(duw, mid) * mid
                duw_hat /= max(1e-12, np.linalg.norm(duw_hat))
                dvq_hat = dvq - np.dot(dvq, mid) * mid
                dvq_hat /= max(1e-12, np.linalg.norm(dvq_hat))
                p[v] = normalize(mid - 0.36 * avg_d * dvq_hat)
                p[q] = normalize(mid + 0.36 * avg_d * dvq_hat)
                p[u] = normalize(mid - 0.78 * avg_d * duw_hat)
                p[w] = normalize(mid + 0.78 * avg_d * duw_hat)
        return normalize(p)

    elif move_type == 4:
        # Multi-defect T1 edge-flip on edges adjacent to 5-7 pairs or defects
        n_flips = int(rng.integers(2, 5))
        cand_edges = []
        for (u, v), opps in edge_tris.items():
            if len(opps) == 2 and (deg[u] != 6 or deg[v] != 6 or deg[opps[0]] != 6 or deg[opps[1]] != 6):
                cand_edges.append((u, v, opps[0], opps[1]))
        if not cand_edges:
            cand_edges = [(u, v, opps[0], opps[1]) for (u, v), opps in edge_tris.items() if len(opps) == 2]
        for _ in range(n_flips):
            u, v, a, b = cand_edges[int(rng.integers(len(cand_edges)))]
            mid = normalize(p[u] + p[v] + p[a] + p[b])
            duv = p[v] - p[u]
            duv -= np.dot(duv, mid) * mid
            duv /= max(1e-12, np.linalg.norm(duv))
            dab = p[b] - p[a]
            dab -= np.dot(dab, mid) * mid
            dab /= max(1e-12, np.linalg.norm(dab))
            p[a] = normalize(mid - 0.38 * avg_d * dab)
            p[b] = normalize(mid + 0.38 * avg_d * dab)
            p[u] = normalize(mid - 0.76 * avg_d * duv)
            p[v] = normalize(mid + 0.76 * avg_d * duv)
        return normalize(p)

    elif move_type == 1:
        # Local 5-7 defect-pair patch perturbation (1-ring + 2-ring)
        if pairs_57:
            u, v = pairs_57[int(rng.integers(len(pairs_57)))]
            patch = set([u, v]) | adj[u] | adj[v]
        elif len(def5) > 0:
            u = int(def5[int(rng.integers(len(def5)))])
            patch = set([u]) | adj[u]
        else:
            u = int(rng.integers(n))
            patch = set([u]) | adj[u]
        center = normalize(np.mean(p[list(patch)], axis=0))
        rot_ang = float(rng.uniform(-0.55, 0.55))
        R = rodrigues(center, rot_ang)
        scale = float(rng.uniform(0.15, 0.38)) * avg_d
        for idx in patch:
            q = R @ p[idx]
            kick = rng.normal(scale=scale, size=3)
            kick -= np.dot(kick, q) * q
            p[idx] = normalize(q + kick)
        return normalize(p)

    elif move_type == 2:
        # Local pentagonal rosette rotation around a 5-fold vertex (or two opposite 5-fold vertices)
        if len(def5) == 0:
            return normalize(p + rng.normal(scale=0.15 * avg_d, size=p.shape))
        v = int(def5[int(rng.integers(len(def5)))])
        axis = p[v]
        R = rodrigues(axis, math.pi / 5.0 * (1.0 if rng.random() < 0.5 else -1.0))
        for nbr in adj[v]:
            p[nbr] = normalize(R @ p[nbr])
        # Optional tiny kick to center
        kick = rng.normal(scale=0.08 * avg_d, size=3)
        kick -= np.dot(kick, axis) * axis
        p[v] = normalize(axis + kick)
        return normalize(p)

    else:
        # Move 3: High-energy charge transfer (remove from crowded/high-E site, insert at largest hole)
        loc_e = local_energies(p)
        # Pick one of top-15 highest local-energy points
        top_hi = np.argsort(-loc_e)[:min(15, n)]
        rem_idx = int(top_hi[int(rng.integers(len(top_hi)))])
        # Find one of top-10 largest Delaunay triangle circumcenters
        tri_pts = p[simplices]
        e01 = np.linalg.norm(tri_pts[:, 1] - tri_pts[:, 0], axis=1)
        e12 = np.linalg.norm(tri_pts[:, 2] - tri_pts[:, 1], axis=1)
        e20 = np.linalg.norm(tri_pts[:, 0] - tri_pts[:, 2], axis=1)
        s = 0.5 * (e01 + e12 + e20)
        area2 = np.maximum(0.0, s * (s - e01) * (s - e12) * (s - e20))
        top_tris = np.argsort(-area2)[:min(10, len(simplices))]
        t_pick = int(top_tris[int(rng.integers(len(top_tris)))])
        new_pos = normalize(np.mean(tri_pts[t_pick], axis=0))
        p[rem_idx] = new_pos
        return normalize(p)


def run_defect_perturbations(n: int, seed_states: list, rng: np.random.Generator, n_trials: int = 24) -> list:
    """
    Run targeted 5-7 disclination / basin-hopping perturbations around saved checkpoints
    and top newly discovered states.
    seed_states: list of (e, label, pts)
    """
    results = []
    maxiter = 220 if n <= 1000 else (180 if n <= 2000 else 130)

    for s_idx, (e_base, lbl_base, pts_base) in enumerate(seed_states):
        cur_e = e_base
        cur_p = pts_base.copy()
        n_improved = 0
        trials_here = n_trials if s_idx == 0 else max(8, n_trials // 2)

        for t in range(trials_here):
            move_type = t % 5
            p_pert = perturb_defect_pair(cur_p, move_type, rng)
            e_new, p_new = fast_relax_3n(p_pert, maxiter=maxiter, gtol=1e-7)
            if math.isfinite(e_new) and e_new < cur_e - 1e-6:
                cur_e = e_new
                cur_p = p_new
                n_improved += 1
                results.append((cur_e, f"{lbl_base}+def(m{move_type})", cur_p.copy()))
                print(
                    f"    [DEFECT N={n} from {lbl_base} t={t+1}/{trials_here} m={move_type}] "
                    f"IMPROVED -> E={cur_e:.8f} (gap={cur_e-RECORDS[n][0]:+.6f})",
                    flush=True,
                )

        if n_improved == 0:
            print(
                f"    [DEFECT N={n} from {lbl_base} x{trials_here}] no improvement over E={e_base:.8f}",
                flush=True,
            )

    results.sort(key=lambda t: t[0])
    return results


# ---------------------------------------------------------------------------
# Strategy 3: Ultra-Tight Full 3N Polishing (||grad||_2 < 1e-12)
# ---------------------------------------------------------------------------
def riemannian_lbfgs_polish(pts: np.ndarray, gtol: float = 1e-12, maxiter: int = 300, m_hist: int = 25, use_ld: bool = True):
    """
    Riemannian L-BFGS polisher on (S^2)^N using gradient-norm / directional-derivative
    line search so it cleanly drives ||grad||_2 < 1e-12 even past float64 energy ULP floor.
    """
    eval_fn = c_energy_grad_ld if use_ld else c_energy_grad
    x = normalize(pts.copy())
    e, g = eval_fn(x)
    gnorm = float(np.linalg.norm(g))
    if gnorm < gtol:
        return e, x, gnorm

    s_list = []
    y_list = []
    rho_list = []

    for it in range(maxiter):
        q = g.ravel().copy()
        alphas = []
        for s_k, y_k, rho_k in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho_k * float(np.dot(s_k, q))
            alphas.append(a)
            q -= a * y_k

        if y_list:
            gamma = float(np.dot(s_list[-1], y_list[-1])) / max(1e-30, float(np.dot(y_list[-1], y_list[-1])))
        else:
            gamma = min(1e-3, 1.0 / max(1.0, gnorm))
        r = gamma * q

        for (s_k, y_k, rho_k), a in zip(zip(s_list, y_list, rho_list), reversed(alphas)):
            b = rho_k * float(np.dot(y_k, r))
            r += s_k * (a - b)

        d = -r.reshape(x.shape)
        d -= np.sum(d * x, axis=1, keepdims=True) * x
        gd = float(np.sum(g * d))
        if gd >= 0.0:
            s_list.clear(); y_list.clear(); rho_list.clear()
            d = -g
            gd = -gnorm * gnorm

        max_disp = float(np.max(np.linalg.norm(d, axis=1)))
        step = 1.0 if max_disp <= 0.05 else 0.05 / max_disp

        accepted = False
        best_trial = None
        for _ in range(16):
            x_new = normalize(x + step * d)
            e_new, g_new = eval_fn(x_new)
            gn_new = float(np.linalg.norm(g_new))
            d_new = d - np.sum(d * x_new, axis=1, keepdims=True) * x_new
            gd_new = float(np.sum(g_new * d_new))
            if (e_new <= e + 1e-7) and (gn_new < gnorm or abs(gd_new) < 0.9 * abs(gd)):
                accepted = True
                break
            if best_trial is None or gn_new < best_trial[0]:
                best_trial = (gn_new, e_new, x_new, g_new)
            step *= 0.5

        if not accepted:
            if best_trial is not None and best_trial[0] < gnorm and best_trial[1] <= e + 1e-6:
                gn_new, e_new, x_new, g_new = best_trial
            else:
                if s_list:
                    s_list.clear(); y_list.clear(); rho_list.clear()
                    continue
                break

        s_vec = (x_new - x).ravel()
        y_vec = (g_new - g).ravel()
        sy = float(np.dot(s_vec, y_vec))
        if sy > 1e-32:
            s_list.append(s_vec)
            y_list.append(y_vec)
            rho_list.append(1.0 / sy)
            if len(s_list) > m_hist:
                s_list.pop(0); y_list.pop(0); rho_list.pop(0)

        x, e, g, gnorm = x_new, e_new, g_new, gn_new
        if gnorm < gtol:
            break

    return float(e), x, gnorm


def polish_3n_ultra(pts: np.ndarray, rng: np.random.Generator, break_sym: bool = False, maxiter_lbfgs: int = 800):
    """
    Full 3N L-BFGS-B polish followed by fast float64 Riemannian L-BFGS and
    extended-precision Riemannian L-BFGS to drive ||grad||_2 < 1e-12.
    """
    n = pts.shape[0]
    start = normalize(pts)
    if break_sym:
        start = normalize(start + rng.normal(scale=1e-5, size=start.shape))

    def obj_grad(vec):
        e, g = c_energy_grad(vec.reshape(n, 3))
        return e, g.ravel()

    res = minimize(
        obj_grad,
        start.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter_lbfgs, "ftol": 0.0, "gtol": 1e-12, "maxcor": 25},
    )
    p1 = normalize(res.x.reshape(n, 3))

    # Fast float64 Riemannian L-BFGS down to ~1e-9
    _, p2, _ = riemannian_lbfgs_polish(p1, gtol=1e-9, maxiter=250 if n <= 2000 else 120, m_hist=25, use_ld=False)
    # Extended-precision final polish to drive ||grad||_2 < 1e-12
    ld_iters = 350 if n <= 2000 else 150
    e_ld, p_opt, gnorm = riemannian_lbfgs_polish(p2, gtol=8e-13, maxiter=ld_iters, m_hist=25, use_ld=True)
    p_opt = sanitize_pts(p_opt)
    e_ld, g_final = c_energy_grad_ld(p_opt)
    gnorm_l2 = float(np.linalg.norm(g_final))
    gnorm_inf = float(np.max(np.abs(g_final)))
    return float(e_ld), p_opt, gnorm_l2, gnorm_inf


# ---------------------------------------------------------------------------
# Checkpoint & Submission Safe Management
# ---------------------------------------------------------------------------
def load_checkpoints(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_checkpoints_atomic(path: str, data: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def write_submission(checkpoints: dict, sub_path: str):
    """Write submission/thomson.json strictly <= 8 MiB with >= 17 sig digits."""
    sub = {}
    for n in TARGET_NS:
        key = str(n)
        if key in checkpoints:
            pts = sanitize_pts(np.asarray(checkpoints[key]["points"], dtype=np.float64))
            sub[key] = pts.tolist()
    tmp = sub_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sub, f, separators=(",", ":"))
    size = os.path.getsize(tmp)
    assert size <= 8 * (2 ** 20), f"Submission too large: {size} bytes"
    os.replace(tmp, sub_path)
    return size


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def solve_instance(n: int, ck_entry: dict, rng: np.random.Generator, n_sym_seeds: int = 40, n_def_trials: int = 24):
    t_start = time.time()
    rec, base, _ = RECORDS[n]
    print(f"\n==================== N={n} (record={rec:.8f}) ====================", flush=True)

    # Current saved checkpoint exact E_hi
    old_pts = None
    old_e_hi = None
    old_e_flt = float("inf")
    if ck_entry is not None:
        old_pts = np.asarray(ck_entry["points"], dtype=np.float64)
        old_e_hi, old_e_flt, _, _ = exact_e_hi(old_pts)
        print(
            f"  [OLD] E_hi={float(old_e_hi):.10f} (gap={float(old_e_hi)-rec:+.6f}, "
            f"v={approx_v(float(old_e_hi), n):.2f}, label={ck_entry.get('label', '')})",
            flush=True,
        )

    pool = []
    if old_pts is not None:
        pool.append((old_e_flt, f"saved({ck_entry.get('label', '')})", old_pts))

    # --- Strategy 1: Exact Caspar-Klug + I_h / I + Defect Placements ---
    print(f"  -- Strategy 1: Caspar-Klug & I_h/I defect constructions --", flush=True)
    ck_cands = generate_ck_candidates(n, rng)
    pool.extend(ck_cands)

    # --- Strategy 2a: Symmetry Group Sweeps (40 seeds/group) ---
    print(f"  -- Strategy 2a: Symmetry group sweeps ({n_sym_seeds} seeds/group) --", flush=True)
    sym_cands = run_symmetry_sweeps(n, rng, n_seeds=n_sym_seeds)
    pool.extend(sym_cands)

    # Deduplicate pool by energy before defect perturbations
    pool.sort(key=lambda t: t[0])
    distinct = []
    for item in pool:
        if not distinct or abs(item[0] - distinct[-1][0]) > 1e-4:
            distinct.append(item)

    # --- Strategy 2b: Local 5-7 Disclination Perturbations ---
    print(f"  -- Strategy 2b: Local 5-7 disclination perturbations --", flush=True)
    seed_for_def = []
    # Always include the saved checkpoint AND the best new candidate(s)
    if distinct:
        seed_for_def.append(distinct[0])
    if len(distinct) > 1:
        seed_for_def.append(distinct[1])
    if old_pts is not None and not any(s[1].startswith("saved(") for s in seed_for_def):
        seed_for_def.append((old_e_flt, f"saved({ck_entry.get('label', '')})", old_pts))

    def_cands = run_defect_perturbations(n, seed_for_def, rng, n_trials=n_def_trials)
    pool.extend(def_cands)

    # Deduplicate top candidates for Strategy 3 polishing
    pool.sort(key=lambda t: t[0])
    top_polish = []
    for item in pool:
        if not top_polish or all(abs(item[0] - x[0]) > 1e-4 for x in top_polish):
            top_polish.append(item)
            if len(top_polish) >= 4:
                break

    # --- Strategy 3: Ultra-Tight Full 3N Polishing (||grad||_2 < 1e-12) ---
    print(f"  -- Strategy 3: Full 3N polishing (top {len(top_polish)} candidates, target ||g||<1e-12) --", flush=True)
    best_e_hi = old_e_hi
    best_pts = old_pts
    best_label = ck_entry.get("label", "") if ck_entry is not None else ""
    best_gnorm = float("inf")
    improved = False

    maxiter_pol = 1000 if n <= 2000 else 600
    for idx, (e_cand, lbl_cand, pts_cand) in enumerate(top_polish):
        # Polish both directly AND (for top 2) with tiny symmetry-breaking kick
        modes = [False, True] if idx < 2 else [False]
        for brk in modes:
            tag = f"{lbl_cand}{'+brk' if brk else ''}"
            e_p, p_p, gn2, gninf = polish_3n_ultra(pts_cand, rng, break_sym=brk, maxiter_lbfgs=maxiter_pol)
            cand_e_hi, cand_s, cand_b, cand_md = exact_e_hi(p_p)
            print(
                f"    [POLISH #{idx+1} {tag}] E_hi={float(cand_e_hi):.10f} "
                f"(gap={float(cand_e_hi)-rec:+.6f}, v={approx_v(float(cand_e_hi), n):.2f}, "
                f"||g||2={gn2:.2e}, ||g||inf={gninf:.2e}, min_d={cand_md:.5f})",
                flush=True,
            )
            if cand_md > 1e-4 and (best_e_hi is None or cand_e_hi < best_e_hi):
                best_e_hi = cand_e_hi
                best_pts = p_p
                best_label = tag
                best_gnorm = gn2
                improved = True

    dt = time.time() - t_start
    print(
        f"=== N={n} FINISHED in {dt:.1f}s | improved={improved} | "
        f"E_hi={float(best_e_hi):.10f} | gap={float(best_e_hi)-rec:+.6f} | "
        f"v={approx_v(float(best_e_hi), n):.2f} | label={best_label} ===",
        flush=True,
    )
    return improved, best_e_hi, best_pts, best_label


def main():
    parser = argparse.ArgumentParser(description="Upgrade p27 Thomson solutions.")
    parser.add_argument("--ns", type=int, nargs="*", default=TARGET_NS, help="Subset of N values to run")
    parser.add_argument("--sym-seeds", type=int, default=40, help="Randomized seeds per symmetry group")
    parser.add_argument("--def-trials", type=int, default=24, help="Defect perturbation trials per best state")
    parser.add_argument("--seed", type=int, default=20261209, help="Master RNG seed")
    args = parser.parse_args()

    ckpt_path = os.path.join(ROOT_DIR, "checkpoints_p27.json")
    sub_path = os.path.join(ROOT_DIR, "submission", "thomson.json")

    checkpoints = load_checkpoints(ckpt_path)
    rng = np.random.default_rng(args.seed)

    any_improved = False
    for n in args.ns:
        key = str(n)
        ck_entry = checkpoints.get(key)
        improved, new_e_hi, new_pts, new_label = solve_instance(
            n, ck_entry, rng, n_sym_seeds=args.sym_seeds, n_def_trials=args.def_trials
        )
        if improved:
            checkpoints[key] = {
                "energy": float(new_e_hi),
                "label": new_label,
                "points": new_pts.tolist(),
            }
            save_checkpoints_atomic(ckpt_path, checkpoints)
            size = write_submission(checkpoints, sub_path)
            any_improved = True
            print(f"  [SAVED] Updated checkpoints_p27.json & submission/thomson.json ({size/1024:.1f} KiB) for N={n}", flush=True)
        else:
            print(f"  [KEPT]  Retained previous checkpoint for N={n} (no strict E_hi reduction)", flush=True)

    if any_improved:
        print("\nAll requested instances processed; submission/thomson.json updated with strict improvements.", flush=True)
    else:
        print("\nAll requested instances processed; no strict E_hi improvements found (files untouched).", flush=True)


if __name__ == "__main__":
    main()
