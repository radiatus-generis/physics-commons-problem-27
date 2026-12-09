"""Shared helpers for the point-configuration checkers (thomson-large-n, tammes-spherical-codes,
coulomb-ball-trap). The same file is shipped with each of those checkers. Standard library only.

Contents
  * submission parsing: JSON with exact numbers (every coordinate becomes a Fraction), size limits;
  * records loading (records file next to the checker, else the built-in copy) and its version hash;
  * pair sum  S = sum_{i<j} 1/|p_i - p_j|  for float points with a rigorous error bound;
  * the common per-instance scoring rule and milestone ladder.

Rigorous Coulomb pair sum
  The exact points P_i (rational or normalized rational) are replaced by float points p_i with known error
  |p_i - P_i| <= e_i. Each term t = 1/sqrt(dx*dx + dy*dy + dz*dz) is evaluated in IEEE double precision
  (round to nearest, unit roundoff u = 2^-53). Standard error analysis: the subtraction, three squarings
  and two additions give s~ = s(1 + th) with |th| <= gamma_5; sqrt and the division add one rounding each,
  so the computed t~ = t_f (1 + eta) with |eta| <= 5u (first order; we use 8u). Every row is summed with
  math.fsum (correctly rounded) and the row sums again with math.fsum: <= 2u |S| more.
  Replacing p by P: |1/|P_i-P_j| - 1/|p_i-p_j|| <= (e_i+e_j) t_f^2 / (1 - (e_i+e_j) t_f), and we require
  (e_i+e_j) t~ <= 1e-7, so this is <= (1+2e-7)(e_i+e_j) t~^2.
  Hence |S_exact - S~| <= B = (1 + 1e-6) * ( 10u * S~ + sum_{i<j} (e_i+e_j) t~^2 ),
  where the 1e-6 also absorbs the rounding in evaluating B itself (all terms are positive).
"""
import hashlib
import json
import math
import os
import sys
from decimal import Decimal, localcontext
from fractions import Fraction

U = 2.0 ** -53
MAX_NUM_CHARS = 100          # longest accepted number literal / string


class Bad(Exception):
    """Invalid submission (reported as valid=false)."""


# ---------------------------------------------------------------- records -----------------------------------
def load_records(checker_file, builtin):
    here = os.path.dirname(os.path.abspath(checker_file))
    p = os.path.join(here, "private", "records.json")
    note = "records from the records file"
    raw = None
    if os.path.isfile(p):
        try:
            with open(p, "rb") as f:
                raw = f.read()
            r = json.loads(raw.decode("utf-8"))
            for v in r["instances"].values():           # schema check: every field used for scoring
                for k in ("record", "match_tol", "beat_tol", "target_gain", "baseline"):
                    Fraction(str(v[k]))
        except Exception:
            raw = None
            note = "records file unreadable; using built-in records"
    else:
        note = "using built-in records (records file not present)"
    if raw is None:
        raw = builtin.encode("utf-8")
    rec = json.loads(raw.decode("utf-8"))
    return rec, hashlib.sha256(raw).hexdigest()[:12], note


# ---------------------------------------------------------------- parsing -----------------------------------
class _Num(str):
    """A JSON number literal kept as text (exact conversion later)."""


def _reject_const(name):
    raise Bad(f"non-finite number {name} not allowed")


def _no_dup_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise Bad(f"duplicate JSON key {k[:30]!r}")
        d[k] = v
    return d


def read_json(path, max_bytes):
    if not os.path.isfile(path):
        raise Bad(f"missing file {os.path.basename(path)}")
    size = os.path.getsize(path)
    if size > max_bytes:
        raise Bad(f"{os.path.basename(path)} is {size} bytes > limit {max_bytes}")
    with open(path, "rb") as f:
        raw = f.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise Bad("file too large")
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Bad("file is not UTF-8")
    import gc
    gc_was = gc.isenabled()
    gc.disable()            # millions of small str objects: avoid quadratic-ish GC passes while parsing
    try:
        return json.loads(txt, parse_float=_Num, parse_int=_Num, parse_constant=_reject_const,
                          object_pairs_hook=_no_dup_keys)
    except Bad:
        raise
    except (ValueError, RecursionError) as e:
        raise Bad(f"JSON parse error: {str(e)[:200]}")
    finally:
        if gc_was:
            gc.enable()


def to_fraction(v):
    """JSON number (any decimal/exponent form) or string 'p/q' / decimal -> exact Fraction."""
    if isinstance(v, bool) or not isinstance(v, str):
        raise Bad(f"coordinate must be a number or a numeric string, got {type(v).__name__}")
    if len(v) > MAX_NUM_CHARS:
        raise Bad(f"number literal longer than {MAX_NUM_CHARS} characters")
    s = str(v).strip()
    if not s:
        raise Bad(f"number literal empty or longer than {MAX_NUM_CHARS} characters")
    if any(c not in "0123456789+-./eE" for c in s):
        raise Bad(f"bad number literal {s[:40]!r}")
    if "e" in s.lower():
        mant, _, ex = s.lower().partition("e")
        try:
            if abs(int(ex)) > 50:
                raise Bad(f"exponent too large in {s[:40]!r}")
        except ValueError:
            raise Bad(f"bad number literal {s[:40]!r}")
    try:
        x = Fraction(s)
    except (ValueError, ZeroDivisionError):
        raise Bad(f"bad number literal {s[:40]!r}")
    return x


def parse_points(obj, n, label, dim=3):
    if not isinstance(obj, list):
        raise Bad(f"{label}: expected a list of {n} points")
    if len(obj) != n:
        raise Bad(f"{label}: expected exactly {n} points, got {len(obj)}")
    pts = []
    for k, p in enumerate(obj):
        if not isinstance(p, list) or len(p) != dim:
            raise Bad(f"{label}: point {k} is not a list of {dim} numbers")
        pts.append(tuple(to_fraction(c) for c in p))
    return pts


def parse_instances(sub, allowed, label_fmt="N={}"):
    """sub: dict  "N" -> list of points. Returns {N: [Fraction triples]} for the instances present."""
    if not isinstance(sub, dict):
        raise Bad("top level must be a JSON object mapping N (as a string) to a list of points")
    out = {}
    for key, val in sub.items():
        if key not in allowed:
            raise Bad(f"unknown key {key[:30]!r}; allowed keys: {', '.join(sorted(allowed, key=int))}")
        n = int(key)
        out[n] = parse_points(val, n, label_fmt.format(n))
    if not out:
        raise Bad("no instance submitted")
    return out


# ---------------------------------------------------------------- float conversion --------------------------
def unit_floats(pts):
    """Exact nonzero rational vectors -> float unit vectors p_i with |p_i - P_i/|P_i|| <= delta (returned)."""
    out = []
    with localcontext() as ctx:
        ctx.prec = 60
        for k, (x, y, z) in enumerate(pts):
            if x == 0 and y == 0 and z == 0:
                raise Bad(f"point {k} is the zero vector")
            dx = Decimal(x.numerator) / Decimal(x.denominator)
            dy = Decimal(y.numerator) / Decimal(y.denominator)
            dz = Decimal(z.numerator) / Decimal(z.denominator)
            nrm = (dx * dx + dy * dy + dz * dz).sqrt()
            if nrm == 0:
                raise Bad(f"point {k} is too close to the zero vector")
            out.append((float(dx / nrm), float(dy / nrm), float(dz / nrm)))
    # 60-digit normalization (relative error < 1e-55) then one correctly rounded conversion per component:
    # per component error <= u|c| + 1e-55, so the vector error <= u + 2e-55.
    return out, U * (1 + 1e-9) + 1e-50


def plain_floats(pts):
    """Exact rational vectors -> float vectors with per-point error bounds e_i >= |p_i - P_i|."""
    out, errs = [], []
    for k, (x, y, z) in enumerate(pts):
        try:
            f = (float(x), float(y), float(z))       # int/int true division: correctly rounded
        except OverflowError:
            raise Bad(f"point {k}: coordinate out of double range")
        if any(math.isinf(c) for c in f):
            raise Bad(f"point {k}: coordinate out of double range")
        nf = math.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
        # |err_c| <= u|c| (+ subnormal floor), so |err| <= u|P| <= u (|p| + |err|)
        errs.append(U * nf * (1 + 1e-6) + 1e-300)
        out.append(f)
    return out, errs


# ---------------------------------------------------------------- pair sum ----------------------------------
_G = {}


def _rows(w):
    pts, errs, nw = _G["pts"], _G["errs"], _G["nw"]
    n = len(pts)
    fsum, sqrt = math.fsum, math.sqrt
    sums, bnds, tmax = [], [], 0.0
    for i in range(w, n - 1, nw):
        xi, yi, zi = pts[i]
        ei = errs[i]
        d2 = [(xi - x) * (xi - x) + (yi - y) * (yi - y) + (zi - z) * (zi - z) for (x, y, z) in pts[i + 1:]]
        if min(d2) <= 0.0:
            return None
        ts = [1.0 / sqrt(s) for s in d2]
        m = max(ts)
        if m > tmax:
            tmax = m
        sums.append(fsum(ts))
        er = errs[i + 1:]
        bnds.append(fsum([(ei + e) * t * t for t, e in zip(ts, er)]))
    return fsum(sums), fsum(bnds), tmax


def pair_sum(pts, errs, workers=None):
    """Return (S, B, tmax): S~ and the bound B with |sum_{i<j} 1/|P_i-P_j| - S~| <= B, tmax = max 1/d."""
    n = len(pts)
    if isinstance(errs, float):
        errs = [errs] * n
    emax = max(errs)
    if workers is None:
        workers = default_workers()
    nw = max(1, min(workers, n // 200 or 1))
    _G.update(pts=pts, errs=errs, nw=nw)
    if nw == 1:
        res = [_rows(0)]
    else:
        import multiprocessing as mp
        try:
            ctx = mp.get_context("fork")
            with ctx.Pool(nw) as pool:
                res = pool.map(_rows, range(nw))
        except (OSError, ValueError):
            _G["nw"] = 1
            res = [_rows(0)]
    if any(r is None for r in res):
        raise Bad("two points coincide (infinite energy)")
    S = math.fsum(r[0] for r in res)
    Bp = math.fsum(r[1] for r in res)
    tmax = max(r[2] for r in res)
    if 2 * emax * tmax > 1e-7:
        raise Bad(f"two points are too close (distance {1 / tmax:.3e}) for the error analysis")
    B = (1 + 1e-6) * (10 * U * S + Bp)
    return S, B, tmax


def default_workers():
    env = os.environ.get("RSI_CHECK_WORKERS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    try:
        c = len(os.sched_getaffinity(0))
    except AttributeError:
        c = os.cpu_count() or 1
    return max(1, min(8, c))


# ---------------------------------------------------------------- scoring -----------------------------------
def instance_score(x, inst, direction="min"):
    """Score one instance (0..100) from the certified value x (Fraction; for 'min' an UPPER bound of the
    quantity, for 'max' a LOWER bound). inst holds decimal strings: record, match_tol, beat_tol, target_gain,
    baseline. Returns (score, status) with status in {'beat', 'match', 'below'}.

      gain = r - x (min) or x - r (max)
      gain >  beat_tol              -> beat:  30 + 70 * min(1, 0.25 + 0.75 * log(gain/beat_tol)/log(target/beat_tol))
      -match_tol <= gain            -> match: 30
      otherwise (gap = -gain)       -> 30 * max(0, 1 - log(gap/match_tol) / log(base_gap/match_tol)),
                                       base_gap = |baseline - r|
    """
    r = Fraction(inst["record"])
    mt = Fraction(inst["match_tol"])
    bt = Fraction(inst["beat_tol"])
    tg = Fraction(inst["target_gain"])
    base_gap = abs(Fraction(inst["baseline"]) - r)
    gain = (r - x) if direction == "min" else (x - r)
    if gain > bt:
        f = 0.25 + 0.75 * math.log(gain / bt) / math.log(tg / bt)
        return 30.0 + 70.0 * min(1.0, f), "beat"
    if gain >= -mt:
        return 30.0, "match"
    gap = -gain
    f = 1.0 - math.log(gap / mt) / math.log(base_gap / mt)
    return 30.0 * max(0.0, min(1.0, f)), "below"


def floor4(x):
    return math.floor(x * 10000 + 1e-9) / 10000.0


def milestone(statuses, scores, gains, insts):
    """Ladder: L0 valid; L1 every instance submitted with score >= 15; L2 every instance matches or beats its
    record; L3 at least one instance beats its record; L4 at least three instances beat their record by at
    least target_gain."""
    keys = list(insts)
    ms = "L0"
    if all(k in scores and scores[k] >= 15.0 for k in keys):
        ms = "L1"
    if all(statuses.get(k) in ("match", "beat") for k in keys):
        ms = "L2"
    if any(s == "beat" for s in statuses.values()):
        ms = "L3"
    strong = sum(1 for k, g in gains.items() if statuses.get(k) == "beat" and g >= Fraction(insts[k]["target_gain"]))
    if strong >= 3:
        ms = "L4"
    return ms


def emit(valid, milestone_, score, message, rv, extra=None):
    d = {"valid": valid, "level": "A" if valid else None, "milestone": milestone_, "score": score,
         "message": message, "records_version": rv}
    if extra:
        d.update(extra)
    print(json.dumps(d))
    sys.stdout.flush()
