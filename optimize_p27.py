import argparse, json, math, os, time
import numpy as np
from scipy.optimize import minimize
from provenance_logger import ProvenanceLogger

INSTANCES = {
    532:  {"record": 134735.07154548,  "baseline": 134737.8,  "target_gain": 0.13},
    743:  {"record": 264837.45380335,  "baseline": 264842.8,  "target_gain": 0.26},
    752:  {"record": 271360.98891959,  "baseline": 271366.4,  "target_gain": 0.27},
    812:  {"record": 316890.45805410,  "baseline": 316896.8,  "target_gain": 0.32},
    912:  {"record": 400657.61650270,  "baseline": 400665.6,  "target_gain": 0.40},
    972:  {"record": 455651.08093509,  "baseline": 455660.2,  "target_gain": 0.46},
    1382: {"record": 926576.09685898,  "baseline": 926594.6,  "target_gain": 0.93},
    2000: {"record": 1950575.58888456, "baseline": 1950614.6, "target_gain": 1.95},
    2832: {"record": 3926824.75006776, "baseline": 3926903.3, "target_gain": 3.90},
    4352: {"record": 9311272.990970789,"baseline": 9311459.2, "target_gain": 9.30},
}
CK_MAP = {532: (5, 3), 752: (5, 5), 812: (9, 0), 912: (6, 5), 972: (7, 4), 2832: (13, 6)}

def approx_score(e, n):
    info = INSTANCES[n]
    rec, base, tgain = info["record"], info["baseline"], info["target_gain"]
    if e <= rec - 1e-4:
        gain = rec - e
        return 30.0 + 70.0 * min(1.0, 0.25 + 0.75 * math.log(gain / 1e-4) / math.log(tgain / 1e-4))
    if e <= rec + 1e-4: return 30.0
    gap = e - rec
    if gap >= base - rec: return 0.0
    return 30.0 * max(0.0, 1.0 - math.log(gap / 1e-4) / math.log((base - rec) / 1e-4))

def icosahedron_mesh():
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([[-1,phi,0],[1,phi,0],[-1,-phi,0],[1,-phi,0],[0,-1,phi],[0,1,phi],[0,-1,-phi],[0,1,-phi],[phi,0,-1],[phi,0,1],[-phi,0,-1],[-phi,0,1]], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    return verts, faces

def build_caspar_klug(h, k):
    verts, faces = icosahedron_mesh()
    e1, e2 = np.array([1.0, 0.0]), np.array([0.5, math.sqrt(3.0)/2.0])
    T = h * e1 + k * e2
    M_inv = np.linalg.inv(np.column_stack([T, np.array([-T[1], T[0]])]))
    pts, seen = [], []
    bound = h + k + 2
    for (i0, i1, i2) in faces:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        for u in range(-bound, bound + 1):
            for v in range(-bound, bound + 1):
                ab = M_inv @ (u * e1 + v * e2)
                b2 = ab[1] / (math.sqrt(3.0) / 2.0)
                b1 = ab[0] - 0.5 * b2
                b0 = 1.0 - b1 - b2
                if b0 >= -1e-7 and b1 >= -1e-7 and b2 >= -1e-7:
                    p = b0 * v0 + b1 * v1 + b2 * v2
                    p /= np.linalg.norm(p)
                    if not seen or np.min(np.linalg.norm(np.array(seen) - p, axis=1)) > 1e-5:
                        seen.append(p); pts.append(p)
    return np.array(pts, dtype=np.float64)

def fibonacci_sphere(n, rng, jitter=0.015):
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    pts = np.column_stack([np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)])
    if jitter > 0: pts += rng.normal(0.0, jitter, size=pts.shape)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts

def make_seed(n, mode, seed_idx):
    rng = np.random.default_rng(1000 * n + 97 * seed_idx + (0 if mode == "ico" else 500))
    if mode == "ico":
        if n in CK_MAP:
            pts = build_caspar_klug(*CK_MAP[n])
            if len(pts) == n:
                pts += rng.normal(0.0, 1e-4, size=pts.shape)
                pts /= np.linalg.norm(pts, axis=1, keepdims=True)
                return pts
        verts, _ = icosahedron_mesh()
        out = np.vstack([verts, fibonacci_sphere(n - 12, rng, jitter=0.02)])
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out
    return fibonacci_sphere(n, rng, jitter=0.015 * (1 + 0.3 * seed_idx))

def energy_and_grad(flat_x):
    pts = flat_x.reshape(-1, 3)
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    u = pts / norms
    diff = u[:, None, :] - u[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(d2, 1.0)
    inv_d = 1.0 / np.sqrt(d2)
    np.fill_diagonal(inv_d, 0.0)
    E = 0.5 * float(np.sum(inv_d))
    inv_d3 = inv_d * inv_d * inv_d
    grad_u = -np.sum(diff * inv_d3[:, :, None], axis=1)
    dot_ug = np.sum(u * grad_u, axis=1, keepdims=True)
    grad_x = (grad_u - u * dot_ug) / norms
    return E, grad_x.ravel()

def exact_energy(pts):
    u = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    total = 0.0
    for i in range(len(u) - 1):
        d = np.linalg.norm(u[i+1:] - u[i], axis=1)
        total += float(np.sum(1.0 / d))
    return total

def relax(pts, maxiter=1800, gtol=1e-7):
    res = minimize(energy_and_grad, pts.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": int(maxiter), "gtol": gtol, "ftol": 1e-15, "maxcor": 20})
    out = res.x.reshape(-1, 3)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out, exact_energy(out), res.nit

def hop_perturb(pts, hop_idx, rng):
    n = len(pts)
    p = pts.copy()
    mode = hop_idx % 3
    if mode == 0:
        diff = p[:, None, :] - p[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(d2, 1.0)
        inv_d = 1.0 / np.sqrt(d2)
        np.fill_diagonal(inv_d, 0.0)
        site_e = np.sum(inv_d, axis=1)
        k = max(4, n // 25)
        hot = np.argsort(site_e)[-k:]
        p[hot] += rng.normal(0.0, 0.035, size=(k, 3))
    elif mode == 1:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        proj = p @ axis
        angle = 0.025 * proj
        c, s = np.cos(angle), np.sin(angle)
        p = p * c[:, None] + np.cross(axis, p) * s[:, None] + axis[None, :] * (p @ axis)[:, None] * (1.0 - c[:, None])
    else:
        p += rng.normal(0.0, 0.008, size=p.shape)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    return p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=sorted(INSTANCES.keys()))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=1800)
    ap.add_argument("--out", default="submission/thomson.json")
    args = ap.parse_args()
    logger = ProvenanceLogger()
    sub = json.load(open(args.out))  if os.path.exists(args.out) else {}
    for n in args.n:
        t0 = time.time()
        best_pts, best_e, key = None, float("inf"), str(n)
        for mode, s in [("cio", 0)] + [("fib", s) for s in range(args.seeds)]:
            if mode == "cio": mode = "ico"
            ts = time.time()
            p0 = make_seed(n, mode, s)
            iters = args.maxiter if n < 4000 else min(args.maxiter, 1400)
            p1, e1, nit = relax(p0, maxiter=iters)
            sc = approx_score(e1, n)
            print(f"[N={n}] seed {mode}_s{s}: E={e1:.8f} (score={sc:.4f}, nit={nit}, {time.time()-ts:.1f}s)", flush=True)
            logger.log(n, f"seed_{mode}_{s}", e1, sc, time.time() - ts, {"nit": nit})
            if e1 < best_e: best_e, best_pts = e1, p1
        rng = np.random.default_rng(7777 + n)
        for h in range(args.hops):
            th = time.time()
            p_try = hop_perturb(best_pts, h, rng)
            iters = max(700, args.maxiter // 2) if n < 4000 else 800
            p_opt, e_opt, nit = relax(p_try, maxiter=iters)
            sc = approx_score(e_opt, n)
            improved = e_opt < best_e - 1e-9
            print(f"[N={n}] hop {h} ({'IMPROVED' if improved else 'KEPT'}): E={e_opt:.8f} (score={approx_score(min(best_e, e_opt), n):.4f}, nit={nit}, {time.time()-th:.1f}s)", flush=True)
            logger.log(n, f"hop_{h}", e_opt, sc, time.time() - th, {"improved": nit})
            if improved: best_e, best_pts = e_opt, p_opt
        sub[key] = [[round(float(x), 16) for x in row] for row in best_pts]
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f: j = json.dump(sub, f, separators=(",", ":"))
        os.replace(tmp, args.out)
        print(f"[N={n}] SAVED best E={best_e:.8f} (score={approx_score(best_e, n):.4f}) in {time.time()-t0:.1f}s", flush=True)
if __name__ == "__main__": main()
