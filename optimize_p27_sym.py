import json, math, os, time
import numpy as np
from scipy.optimize import minimize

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

CK_MAP = {
    532: (5, 3),
    752: (5, 5),
    812: (9, 0),
    912: (6, 5),
    972: (7, 4),
    1382: (8, 5),
    2832: (13, 6),
    4352: (16, 7),
}

def approx_score(e, n):
    info = INSTANCES[n]
    rec, base, tgain = info["record"], info["baseline"], info["target_gain"]
    if e <= rec - 1e-4:
        gain = rec - e
        return 30.0 + 70.0 * min(1.0, 0.25 + 0.75 * math.log(gain / 1e-4) / math.log(tgain / 1e-4))
    if e <= rec + 1e-4:
        return 30.0
    gap = e - rec
    if gap >= base - rec:
        return 0.0
    return 30.0 * max(0.0, 1.0 - math.log(gap / 1e-4) / math.log((base - rec) / 1e-4))

def rot_axis_angle(axis, theta):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(theta), math.sin(theta)
    C = 1.0 - c
    return np.array([
        [c + x*x*C,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C],
    ], dtype=np.float64)

def icosahedral_group():
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),
        (1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
        (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),
        (4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)
    ]
    mats = [np.eye(3)]
    for v in verts:
        for k in range(1, 5):
            mats.append(rot_axis_angle(v, 2.0 * math.pi * k / 5.0))
    for i0, i1, i2 in faces:
        fc = verts[i0] + verts[i1] + verts[i2]
        for k in (1, 2):
            mats.append(rot_axis_angle(fc, 2.0 * math.pi * k / 3.0))
    edges = set()
    for i0, i1, i2 in faces:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            edges.add((min(a, b), max(a, b)))
    for a, b in edges:
        mats.append(rot_axis_angle(verts[a] + verts[b], math.pi))
    uniq = []
    for m in mats:
        if not any(np.max(np.abs(m - u)) < 1e-6 for u in uniq):
            uniq.append(m)
    assert len(uniq) == 60, f"Expected 60 rotations, got {len(uniq)}"
    return np.array(uniq, dtype=np.float64), verts, faces

def build_caspar_klug(h, k):
    _, verts, faces = icosahedral_group()
    e1, e2 = np.array([1.0, 0.0]), np.array([0.5, math.sqrt(3.0) / 2.0])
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
                        seen.append(p)
                        pts.append(p)
    return np.array(pts, dtype=np.float64)

def make_initial_seed(n):
    _, verts, _ = icosahedral_group()
    if n in CK_MAP:
        pts = build_caspar_klug(*CK_MAP[n])
        assert len(pts) == n
        return pts, True
    if n == 2000:
        pts = build_caspar_klug(11, 4)  # 2012 points
        d_vert = np.min(np.linalg.norm(pts[:, None, :] - verts[None, :, :], axis=-1), axis=1)
        keep = np.argsort(d_vert)[12:]  # drop exact 12 5-fold vertices -> 2000 with I symmetry
        return pts[keep], True
    if n == 743:
        pts = build_caspar_klug(5, 5)  # 752 points
        axis = (verts[0] + verts[11] + verts[5])
        axis /= np.linalg.norm(axis)
        # Drop 3 orbits of size 3 (9 points) near one 3-fold cap -> D3 symmetry
        G, _, _ = icosahedral_group()
        c3 = [m for m in G if np.allclose(m @ axis, axis, atol=1e-6) and not np.allclose(m, np.eye(3), atol=1e-6)]
        used = np.zeros(len(pts), dtype=bool)
        orbits = []
        for i in range(len(pts)):
            if used[i]:
                continue
            orb = [i]
            used[i] = True
            for m in c3:
                q = m @ pts[i]
                j = int(np.argmin(np.linalg.norm(pts - q, axis=1)))
                if not used[j] and np.linalg.norm(pts[j] - q) < 1e-4:
                    used[j] = True
                    orb.append(j)
            orbits.append((float(pts[i] @ axis), orb))
        orbits.sort(key=lambda x: -x[0])
        drop = []
        for _, orb in orbits:
            if len(orb) == 3 and len(drop) < 9:
                drop.extend(orb)
        keep = np.setdiff1d(np.arange(len(pts)), np.array(drop))
        return pts[keep], False
    raise ValueError(f"Unsupported N={n}")

def extract_icosahedral_orbits(pts):
    G, _, _ = icosahedral_group()
    n = len(pts)
    used = np.zeros(n, dtype=bool)
    orbits = []
    for i in range(n):
        if used[i]:
            continue
        gen = pts[i]
        orb_pts = []
        stab_mats = []
        for m in G:
            q = m @ gen
            dists = np.linalg.norm(pts - q, axis=1)
            j = int(np.argmin(dists))
            if dists[j] > 1e-4:
                return None
            if not used[j]:
                used[j] = True
                orb_pts.append((j, m))
            if np.linalg.norm(q - gen) < 1e-6:
                stab_mats.append(m)
        # Projector onto stabilizer invariant subspace (fixed for 12/20/30 orbits, full R^3 for 60-orbit)
        proj = sum(stab_mats) / len(stab_mats)
        orbits.append((gen.copy(), orb_pts, proj))
    return orbits

def optimize_icosahedral(pts, maxiter=2500):
    orbits = extract_icosahedral_orbits(pts)
    if orbits is None:
        return pts, 0
    free_idx = [k for k, (_, orb_pts, _) in enumerate(orbits) if len(orb_pts) == 60]
    if not free_idx:
        return pts, 0

    def unpack(x):
        out = np.zeros_like(pts)
        ptr = 0
        for k, (gen, orb_pts, proj) in enumerate(orbits):
            if len(orb_pts) == 60:
                g = x[ptr:ptr+3]
                ptr += 3
                g = g / np.linalg.norm(g)
            else:
                g = gen
            for j, m in orb_pts:
                out[j] = m @ g
        return out

    def obj(x):
        u = unpack(x)
        diff = u[:, None, :] - u[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(d2, 1.0)
        inv_d = 1.0 / np.sqrt(d2)
        np.fill_diagonal(inv_d, 0.0)
        E = 0.5 * float(np.sum(inv_d))
        inv_d3 = inv_d * inv_d * inv_d
        grad_u = -np.sum(diff * inv_d3[:, :, None], axis=1)
        grad_x = np.zeros_like(x)
        ptr = 0
        for k, (gen, orb_pts, _) in enumerate(orbits):
            if len(orb_pts) == 60:
                raw_g = x[ptr:ptr+3]
                nrm = np.linalg.norm(raw_g)
                g = raw_g / nrm
                gg = np.zeros(3)
                for j, m in orb_pts:
                    gg += m.T @ grad_u[j]
                gg_tan = (gg - g * np.dot(g, gg)) / nrm
                grad_x[ptr:ptr+3] = gg_tan
                ptr += 3
        return E, grad_x

    x0 = np.concatenate([orbits[k][0] for k in free_idx])
    res = minimize(obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "gtol": 1e-13, "ftol": 0.0, "maxcor": 40})
    out = unpack(res.x)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out, res.nit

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

def relax_full(pts, maxiter=3000, gtol=1e-12):
    res = minimize(energy_and_grad, pts.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "gtol": gtol, "ftol": 0.0, "maxcor": 40})
    out = res.x.reshape(-1, 3)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out, exact_energy(out), res.nit

def main():
    out_path = "submission/thomson.json"
    sub = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for n in sorted(INSTANCES.keys()):
        t0 = time.time()
        key = str(n)
        best_pts = np.array(sub[key], dtype=np.float64) if key in sub else None
        best_e = exact_energy(best_pts) if best_pts is not None else float("inf")

        p0, has_ico = make_initial_seed(n)
        if has_ico:
            p_sym, nit_sym = optimize_icosahedral(p0, maxiter=2500)
            e_sym = exact_energy(p_sym)
            print(f"[N={n}] ico_orbits: E={e_sym:.10f} (score={approx_score(e_sym, n):.4f}, nit={nit_sym}, {time.time()-t0:.1f}s)", flush=True)
            if e_sym < best_e:
                best_e, best_pts = e_sym, p_sym
            # Tight full-3N polish + tiny symmetry-breaking scar check
            p_pol, e_pol, nit_pol = relax_full(p_sym, maxiter=2500, gtol=1e-12)
            print(f"[N={n}] full_polish: E={e_pol:.10f} (score={approx_score(e_pol, n):.4f}, nit={nit_pol}, {time.time()-t0:.1f}s)", flush=True)
            if e_pol < best_e:
                best_e, best_pts = e_pol, p_pol
            rng = np.random.default_rng(2026 + n)
            p_brk = p_sym + rng.normal(0.0, 1e-5, size=p_sym.shape)
            p_brk /= np.linalg.norm(p_brk, axis=1, keepdims=True)
            p_brk, e_brk, nit_brk = relax_full(p_brk, maxiter=2500, gtol=1e-12)
            print(f"[N={n}] scar_check: E={e_brk:.10f} (score={approx_score(e_brk, n):.4f}, nit={nit_brk}, {time.time()-t0:.1f}s)", flush=True)
            if e_brk < best_e:
                best_e, best_pts = e_brk, p_brk
        else:
            p_pol, e_pol, nit_pol = relax_full(p0, maxiter=3500, gtol=1e-12)
            print(f"[N={n}] d3_seed_polish: E={e_pol:.10f} (score={approx_score(e_pol, n):.4f}, nit={nit_pol}, {time.time()-t0:.1f}s)", flush=True)
            if e_pol < best_e:
                best_e, best_pts = e_pol, p_pol

        # Also tightly polish existing saved best if present
        if key in sub:
            p_old, e_old, nit_old = relax_full(np.array(sub[key], dtype=np.float64), maxiter=2500, gtol=1e-12)
            if e_old < best_e:
                best_e, best_pts = e_old, p_old
                print(f"[N={n}] old_tight_polish improved: E={e_old:.10f} (score={approx_score(e_old, n):.4f}, nit={nit_old})", flush=True)

        sub[key] = [[round(float(x), 16) for x in row] for row in best_pts]
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(sub, f, separators=(",", ":"))
        os.replace(tmp, out_path)
        print(f"[N={n}] SAVED E={best_e:.10f} (record={INSTANCES[n]['record']:.8f}, gap={best_e-INSTANCES[n]['record']:+.6e}, score={approx_score(best_e, n):.4f}) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
