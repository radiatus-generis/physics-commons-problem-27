#!/usr/bin/env python3
"""Symmetry-orbit + 3N L-BFGS-B solver for Thomson problem (p27 / thomson-large-n)."""

import ctypes
import json
import os
import sys
import time
from collections import deque
import numpy as np
from scipy.optimize import minimize

# Load compiled C library
_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thomson_c.so")
_lib = ctypes.CDLL(_LIB_PATH)
_lib.thomson_energy_grad.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_lib.thomson_energy_grad.restype = ctypes.c_double

TARGET_NS = [532, 743, 752, 812, 912, 972, 1382, 2000, 2832, 4352]

# Built-in records from task_pkg/tasks/thomson-large-n/tests/check.py for live reporting
RECORDS = {
    532:  (134735.07154548, 134737.8),
    743:  (264837.45380335, 264842.8),
    752:  (271360.98891959, 271366.4),
    812:  (316890.45805410, 316896.8),
    912:  (400657.61650270, 400665.6),
    972:  (455651.08093509, 455660.2),
    1382: (926576.09685898, 926594.6),
    2000: (1950575.58888456, 1950614.6),
    2832: (3926824.75006776, 3926903.3),
    4352: (9311272.990970789, 9311459.2),
}


def c_energy_grad(pts: np.ndarray):
    """Evaluate Thomson energy and tangent-projected gradient via thomson_c.so."""
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    n = pts_c.shape[0]
    grad = np.empty_like(pts_c)
    e = _lib.thomson_energy_grad(
        n,
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return e, grad


def normalize(pts: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(pts, axis=-1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return pts / norms


def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    u = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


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


def dedup_orbit(pts: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    uniq = []
    for p in pts:
        if not any(np.allclose(p, u, atol=tol) for u in uniq):
            uniq.append(p)
    return np.array(uniq, dtype=np.float64)


def make_group_I():
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    v5 = np.array([0.0, 1.0, phi])
    R5 = rodrigues(v5, 2.0 * np.pi / 5.0)
    R2 = np.diag([-1.0, -1.0, 1.0])
    G = generate_group([R5, R2])
    assert len(G) == 60
    orb12 = dedup_orbit(G @ (v5 / np.linalg.norm(v5)))
    v3 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    orb20 = dedup_orbit(G @ v3)
    v2 = np.array([0.0, 0.0, 1.0])
    orb30 = dedup_orbit(G @ v2)
    assert len(orb12) == 12 and len(orb20) == 20 and len(orb30) == 30
    return G, {"12": orb12, "20": orb20, "30": orb30}


def make_group_Dn(n_fold: int):
    Rz = rodrigues(np.array([0.0, 0.0, 1.0]), 2.0 * np.pi / n_fold)
    Rx = np.diag([1.0, -1.0, -1.0])
    G = generate_group([Rz, Rx])
    assert len(G) == 2 * n_fold
    poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    eq_a = dedup_orbit(G @ np.array([1.0, 0.0, 0.0]))
    eq_b = dedup_orbit(G @ np.array([-1.0, 0.0, 0.0]))
    return G, {"poles": poles, "eq_a": eq_a, "eq_b": eq_b}


def make_group_T():
    R3 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    R2 = np.diag([-1.0, -1.0, 1.0])
    G = generate_group([R3, R2])
    assert len(G) == 12
    orb4a = dedup_orbit(G @ (np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)))
    orb4b = dedup_orbit(G @ (np.array([-1.0, -1.0, -1.0]) / np.sqrt(3.0)))
    orb6 = dedup_orbit(G @ np.array([0.0, 0.0, 1.0]))
    assert len(orb4a) == 4 and len(orb4b) == 4 and len(orb6) == 6
    return G, {"4a": orb4a, "4b": orb4b, "6": orb6}


G_I, ORB_I = make_group_I()
G_D5, ORB_D5 = make_group_Dn(5)
G_D3, ORB_D3 = make_group_Dn(3)
G_T, ORB_T = make_group_T()

# Generic direction for Voronoi fundamental domain
_FD_DIR = np.array([0.3173, 0.5819, 0.7491])
_FD_DIR /= np.linalg.norm(_FD_DIR)


def to_fundamental_domain(u: np.ndarray, G: np.ndarray) -> np.ndarray:
    imgs = G @ u
    dots = imgs @ _FD_DIR
    return imgs[int(np.argmax(dots))]


def sample_fd_generators(k: int, G: np.ndarray, fixed_pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample k generator points in fundamental domain of G, well-separated from each other & fixed_pts."""
    chosen = []
    all_pts = fixed_pts.copy() if len(fixed_pts) > 0 else np.empty((0, 3), dtype=np.float64)
    for _ in range(k):
        best_u = None
        best_d2 = -1.0
        for _ in range(25):
            u = rng.normal(size=3)
            nrm = np.linalg.norm(u)
            if nrm < 1e-8:
                continue
            u = to_fundamental_domain(u / nrm, G)
            if len(all_pts) == 0:
                best_u = u
                break
            d2 = np.min(np.sum((all_pts - u) ** 2, axis=1))
            if d2 > best_d2:
                best_d2 = d2
                best_u = u
        chosen.append(best_u)
        orb = G @ best_u
        all_pts = np.vstack([all_pts, orb]) if len(all_pts) > 0 else orb
    return np.array(chosen, dtype=np.float64)


def optimize_symmetry(
    G: np.ndarray,
    k_gen: int,
    fixed_pts: np.ndarray,
    n_free: int,
    rng: np.random.Generator,
    maxiter: int,
):
    """Optimize k_gen symmetry generators (+ n_free extra points) with L-BFGS-B."""
    gen0 = sample_fd_generators(k_gen, G, fixed_pts, rng)
    if n_free > 0:
        free0 = rng.normal(size=(n_free, 3))
        free0 = normalize(free0)
        x0 = np.vstack([gen0, free0]).ravel()
    else:
        x0 = gen0.ravel()

    G_T_mats = np.transpose(G, (0, 2, 1))  # (|G|, 3, 3)
    order = len(G)
    n_fixed = len(fixed_pts)
    n_gen_pts = k_gen * order
    n_total = n_gen_pts + n_fixed + n_free

    def obj_grad(vec):
        p = vec.reshape(k_gen + n_free, 3)
        norms = np.linalg.norm(p, axis=1, keepdims=True)
        norms_safe = np.where(norms > 1e-15, norms, 1.0)
        p_hat = p / norms_safe

        gen_hat = p_hat[:k_gen]  # (k_gen, 3)
        # Orbit points: (k_gen, |G|, 3) -> (k_gen * |G|, 3)
        orb_pts = np.einsum("gij,mj->mgi", G, gen_hat).reshape(n_gen_pts, 3)

        parts = [orb_pts]
        if n_fixed > 0:
            parts.append(fixed_pts)
        if n_free > 0:
            parts.append(p_hat[k_gen:])
        full_pts = np.vstack(parts)

        e, grad_full = c_energy_grad(full_pts)

        # Pull back gradient to generators
        grad_orb = grad_full[:n_gen_pts].reshape(k_gen, order, 3)
        grad_gen_hat = np.einsum("gij,mgj->mi", G_T_mats, grad_orb)

        grad_p = np.empty_like(p)
        # Project & scale by 1/||p||
        dot_gen = np.sum(gen_hat * grad_gen_hat, axis=1, keepdims=True)
        grad_p[:k_gen] = (grad_gen_hat - dot_gen * gen_hat) / norms_safe[:k_gen]

        if n_free > 0:
            grad_free_hat = grad_full[n_gen_pts + n_fixed:]
            free_hat = p_hat[k_gen:]
            dot_free = np.sum(free_hat * grad_free_hat, axis=1, keepdims=True)
            grad_p[k_gen:] = (grad_free_hat - dot_free * free_hat) / norms_safe[k_gen:]

        return e, grad_p.ravel()

    res = minimize(
        obj_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-7},
    )

    p_opt = normalize(res.x.reshape(k_gen + n_free, 3))
    orb_pts = np.einsum("gij,mj->mgi", G, p_opt[:k_gen]).reshape(n_gen_pts, 3)
    parts = [orb_pts]
    if n_fixed > 0:
        parts.append(fixed_pts)
    if n_free > 0:
        parts.append(p_opt[k_gen:])
    full_pts = normalize(np.vstack(parts))
    assert full_pts.shape == (n_total, 3)
    e_final, _ = c_energy_grad(full_pts)
    return e_final, full_pts


def polish_3n(pts: np.ndarray, rng: np.random.Generator, maxiter: int, noise_scale: float = 1e-4):
    """Add symmetry-breaking noise and polish all 3N coordinates with L-BFGS-B."""
    n = pts.shape[0]
    noisy = normalize(pts + rng.normal(scale=noise_scale, size=pts.shape))

    def obj_grad(vec):
        e, g = c_energy_grad(vec.reshape(n, 3))
        return e, g.ravel()

    res = minimize(
        obj_grad,
        noisy.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-8},
    )
    pts_opt = normalize(res.x.reshape(n, 3))
    e_final, _ = c_energy_grad(pts_opt)
    return e_final, pts_opt


def get_symmetry_configs(n: int):
    """Return list of (label, G, k_gen, fixed_pts, n_free, n_seeds) for target N."""
    if n == 532:
        # Test D_5 (53*10 + 2), T (44*12 + 4), and I-seeded (8*60 + 12 + 30 + 10 free)
        return [
            ("D5", G_D5, 53, ORB_D5["poles"], 0, 10),
            ("T",  G_T,  44, ORB_T["4a"],     0, 10),
            ("I+free", G_I, 8, np.vstack([ORB_I["12"], ORB_I["30"]]), 10, 5),
        ]
    elif n == 743:
        # Test D_5 (74*10 + 2 poles + 1 free) and D_3 (123*6 + 3 eq + 2 poles)
        return [
            ("D5+1", G_D5, 74, ORB_D5["poles"], 1, 15),
            ("D3",   G_D3, 123, np.vstack([ORB_D3["eq_a"], ORB_D3["poles"]]), 0, 10),
        ]
    else:
        # Exact chiral icosahedral I decomposition
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    rem = n - (12 * a + 20 * b + 30 * c)
                    if rem >= 0 and rem % 60 == 0:
                        k = rem // 60
                        fixed = []
                        if a:
                            fixed.append(ORB_I["12"])
                        if b:
                            fixed.append(ORB_I["20"])
                        if c:
                            fixed.append(ORB_I["30"])
                        fixed_pts = np.vstack(fixed) if fixed else np.empty((0, 3), dtype=np.float64)
                        return [(f"I(k={k},12={a},20={b},30={c})", G_I, k, fixed_pts, 0, 25)]
    raise ValueError(f"No symmetry config for N={n}")


def approx_v(e: float, n: int) -> float:
    rec, base = RECORDS[n]
    mt = 1e-4
    gain = rec - e
    if gain > mt:
        return 30.0  # beat/match territory
    if gain >= -mt:
        return 30.0
    gap = -gain
    base_gap = abs(base - rec)
    f = 1.0 - np.log(gap / mt) / np.log(base_gap / mt)
    return 30.0 * max(0.0, min(1.0, f))


def main():
    ckpt_path = "checkpoints_p27.json"
    checkpoints = {}
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r") as f:
                checkpoints = json.load(f)
        except Exception:
            checkpoints = {}

    # Allow optional CLI filter of N values
    ns_to_run = TARGET_NS
    if len(sys.argv) > 1:
        ns_to_run = [int(x) for x in sys.argv[1:]]

    rng = np.random.default_rng(20261208)

    for n in ns_to_run:
        t0 = time.time()
        configs = get_symmetry_configs(n)
        sym_maxiter = 400 if n <= 2000 else 250
        pol_maxiter = 500 if n <= 2000 else 300

        sym_results = []
        for label, G, k_gen, fixed_pts, n_free, n_seeds in configs:
            for s in range(n_seeds):
                e_s, pts_s = optimize_symmetry(G, k_gen, fixed_pts, n_free, rng, sym_maxiter)
                sym_results.append((e_s, label, pts_s))
                print(
                    f"  [N={n} {label} seed {s+1}/{n_seeds}] E={e_s:.8f} (gap={e_s - RECORDS[n][0]:+.6f})",
                    flush=True,
                )

        sym_results.sort(key=lambda t: t[0])
        top3 = sym_results[:3]

        best_e = float("inf")
        best_pts = None
        best_label = ""
        for idx, (e_s, label, pts_s) in enumerate(top3):
            e_p, pts_p = polish_3n(pts_s, rng, pol_maxiter, noise_scale=1e-4)
            print(
                f"  [N={n} polish #{idx+1} from {label}] E_sym={e_s:.8f} -> E_pol={e_p:.8f} "
                f"(gap={e_p - RECORDS[n][0]:+.6f}, v~{approx_v(e_p, n):.2f})",
                flush=True,
            )
            if e_p < best_e:
                best_e = e_p
                best_pts = pts_p
                best_label = label

        # Keep existing checkpoint if it is strictly better
        key = str(n)
        if key in checkpoints and checkpoints[key]["energy"] <= best_e:
            print(f"[N={n}] Keeping previous checkpoint E={checkpoints[key]['energy']:.8f}", flush=True)
        else:
            checkpoints[key] = {
                "energy": float(best_e),
                "label": best_label,
                "points": best_pts.tolist(),
            }
            with open(ckpt_path, "w") as f:
                json.dump(checkpoints, f)

        dt = time.time() - t0
        e_saved = checkpoints[key]["energy"]
        print(
            f"=== N={n} DONE in {dt:.1f}s | best E={e_saved:.8f} | gap={e_saved - RECORDS[n][0]:+.6f} | v~{approx_v(e_saved, n):.2f} ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
