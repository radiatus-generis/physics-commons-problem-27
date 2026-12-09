# p27 (`thomson-large-n`) Submission

Verified submission package for the **Thomson problem for large $N$** (`thomson-large-n`), minimizing the Coulomb potential energy $E = \sum_{i<j} 1 / \|\mathbf{x}_i - \mathbf{x}_j\|$ of $N$ unit charges on the unit sphere $S^2$.

## 1. Results Summary

Verified with `task_pkg/tasks/thomson-large-n/tests/check.py submission`:

- **Valid**: `true`
- **Level / Milestone**: `A` / `L0`
- **Overall Score**: **10.6042** (`10/10` instances checked; `0` beat, `1` match)
- **Exact Match**: $N = 972$ (`30.0000`, `E_hi = 455651.0809350890` vs. record `455651.08093509`)

| $N$ | $E_{\text{hi}}$ | Reference Record | Status | Score | Min Pair Dist | Checkpoint Label |
|---:|---:|---:|:---:|---:|---:|---|
| 532 | 134735.3679159041 | 134735.07154548 | `below` | 6.5201 | 0.148314 | `saved(C5(f=N+S,m=[],g=106)+def(m3)+brk)+def(m4)` |
| 743 | 264837.6382795087 | 264837.45380335 | `below` | 9.2772 | 0.125491 | `CK(5,5)-9hiE[3N]+ros0[3N]+def(m4)` |
| 752 | 271361.1021459712 | 271360.98891959 | `below` | 10.6438 | 0.124781 | `D5(f=2+5a+5b,m=[],g=74)+def(m0)` |
| 812 | 316890.9025708423 | 316890.4580541 | `below` | 7.2113 | 0.120909 | `T(f=4a+4b,m=[],g=67)` |
| 912 | 400657.7549834418 | 400657.6165027 | `below` | 10.7756 | 0.113914 | `T(f=0,m=[],g=76)` |
| 972 | 455651.0809350890 | 455651.08093509 | `match` | 30.0000 | 0.110264 | `T(f=0,m=[],g=81)` |
| 1382 | 926576.7160509089 | 926576.09685898 | `below` | 8.4034 | 0.093373 | `CK(12,0)-mir60#0[Ih]` |
| 2000 | 1950576.5491019164 | 1950575.58888456 | `below` | 8.6323 | 0.076626 | `T(f=4a+4b,m=[],g=166)+def(m0)` |
| 2832 | 3926828.9844787228 | 3926824.75006776 | `below` | 6.4546 | 0.064084 | `saved(saved(I(k=47,12=1,20=0,30=0))+def(m2)+brk)+def(m4)` |
| 4352 | 9311276.7227664459 | 9311272.990970789 | `below` | 8.1248 | 0.052017 | `I(f=12+20,m=[],g=72)+def(m2)` |

Both `submission/thomson.json` and `checkpoints_p27.json` produce identical `check.py` intervals, statuses, and overall score (`10.6042`).

## 2. Tools and Optimization Pipeline

- **C-Accelerated Spherical Kernel (`thomson_c.c` / `thomson_c.so`)**:
  OpenMP-parallelized C shared library using a Structure-of-Arrays (SoA) layout for AVX2 vectorization and extended-precision (`long double`) outer energy accumulation:
  - `thomson_energy_grad`: full $N(N-1)/2$ Coulomb energy and tangent-projected gradient.
  - `thomson_sym_energy_grad`: symmetry-reduced evaluation between $n_{\text{reps}}$ orbit representatives and all $n_{\text{total}}$ points under point-group symmetry $G$ ($\sim |G|/2$ speedup with exact pulled-back tangent-projected gradients).
  - `thomson_energy_grad_ld`: 80-bit `long double` accumulation for final high-precision polishing to $\|\nabla\|_2 < 10^{-12}$.
- **Caspar-Klug Initializations (`upgrade_p27.py`, `optimize_p27_sym.py`)**:
  Exact Caspar-Klug $(h, k)$ icosahedral geodesic triangulations projected onto $S^2$ and relaxed under $I_h$ (120-element with mirror-plane orbits) and chiral $I$ (60-element), combined with 12-vertex / 20-face / 30-edge / 60-orbit defect placements and rosette/scar transformations for nearby triangulation numbers $T$.
- **Point-Group Symmetry Sweeps (`upgrade_p27.py`, `solve_p27_ico.py`)**:
  Multi-seed fundamental-domain searches over point groups ($D_5, D_{5d}, D_{5h}, T, T_h, T_d, C_5, C_3$, plus $D_3, C_{3v}, D_{3h}$ for $N=743$) accelerated by `thomson_sym_energy_grad`.
- **5-7 Disclination Defect Perturbations (`upgrade_p27.py`)**:
  Geometrically-real 5-7 disclination, Stone-Wales, rosette, and charge-transfer perturbations applied around saved checkpoints and top symmetry-relaxed states.
- **3N Riemannian L-BFGS Polishing (`upgrade_p27.py`, `solve_p27_ico.py`, `optimize_p27.py`)**:
  Full $3N$ L-BFGS-B and extended-precision Riemannian L-BFGS polishing until $\|\nabla\|_2 < 10^{-12}$, strictly verified with `check_common` exact $E_{\text{hi}}$ before updating `checkpoints_p27.json` or `submission/thomson.json`.

### Verification Command

```bash
python3 task_pkg/tasks/thomson-large-n/tests/check.py submission
```

## 3. Tools Used

- **Agentic Workflow**: Google Antigravity (`agy`) CLI with Gemini models for solver iteration, packaging, and audit workflows.
- **Numerical Stack**: Python 3 with NumPy and SciPy (`scipy.optimize`, `scipy.spatial`) driving the GCC-compiled OpenMP/AVX2 shared library (`thomson_c.c` -> `thomson_c.so`).
- **Execution & Verification**: Linux Compute Engine VM execution inside `tmux` sessions, deterministic submission verification via `task_pkg/tasks/thomson-large-n/tests/check.py`, and repository management via GitHub CLI (`gh`).

## 4. Literature References

- D. J. Wales and S. Ulker, "Structure and dynamics of spherical crystals characterized for the Thomson problem," *Phys. Rev. B* **74**, 212101 (2006).
- D. J. Wales, H. McKay, and E. L. Altschuler, "Defect motifs for spherical topologies," *Phys. Rev. B* **79**, 224115 (2009).
- E. L. Altschuler and A. Pérez-Garrido, "Global minimum for Thomson's problem of charges on a sphere," *Phys. Rev. E* **71**, 047703 (2005).
- E. L. Altschuler and A. Pérez-Garrido, "Defect free global minima in Thomson's problem of charges on a sphere," *Phys. Rev. E* **73**, 036108 (2006).
- P. Amore and D. J. Wales, "Efficient searches for low-energy structures in clusters with thousands of particles: application to the Thomson problem," *J. Chem. Phys.* **165**, 164104 (2026), arXiv:2610.08122.

## 5. Contributor

- `radiatus-generis` (`Demetrio Belenky <radiatus-generis@users.noreply.github.com>`)
