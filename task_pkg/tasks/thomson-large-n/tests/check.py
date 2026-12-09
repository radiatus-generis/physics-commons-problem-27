#!/usr/bin/env python3
"""Checker for thomson-large-n.  Usage: python3 check.py [submission_dir]   (default: submission)

Reads <submission_dir>/thomson.json:
    {"532": [[x, y, z], ... 532 points], "2000": [...], ...}
Keys are the instance sizes N (strings) listed in the records table; any subset may be submitted.
Coordinates are JSON numbers (any decimal or exponent form) or strings "p/q" / decimal, each at most 100
characters. Every point must be a nonzero vector; the checker places the charge at P/|P| on the unit sphere.

Energy: E = sum_{i<j} 1/|x_i - x_j| of the normalized points. Normalization is done in 60-digit decimal
arithmetic, the result rounded to double precision, and the pair sum is evaluated in double precision with
correctly rounded summation and a rigorous a priori error bound (see check_common.py). The checker reports an
interval [E_lo, E_hi] that contains the exact energy of the normalized points; scoring uses E_hi.

Output: progress lines, then one JSON line
  {"valid", "level", "milestone", "score", "message", "records_version", "instances": {N: {...}}}
"""
import os
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_common as cc  # noqa: E402

MAX_BYTES = 8 * 2 ** 20

BUILTIN_RECORDS = """{
  "task": "thomson-large-n",
  "updated": "2026-11-03",
  "quantity": "Coulomb energy sum_{i<j} 1/|x_i-x_j| of N unit charges on the unit sphere; smaller is better",
  "scoring": "per instance: match (E_hi <= record + match_tol) 30; beat (E_hi < record - beat_tol) 30 + 70*min(1, 0.25 + 0.75*log(gain/beat_tol)/log(target_gain/beat_tol)); below: 30*max(0, 1 - log(gap/match_tol)/log((baseline-record)/match_tol)); total = mean over the instances; target_gain ~ 1e-6*record, baseline = record*(1+2e-5) rounded to 0.1",
  "instances": {
    "532": {"record": "134735.07154548", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "0.13", "baseline": "134737.8", "status": "active", "source": "Amore and Wales 2026 (arXiv:2610.08122, Table 2); Riesz s=1 table snapshot 2026-09-20 lists 134735.0715455", "publication_date": "2026-10-06", "history": [{"value": "134735.82804448", "source": "Roshal, Myasnikova, Rochal 2015 (as quoted in arXiv:2610.08122)"}]},
    "743": {"record": "264837.45380335", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "0.26", "baseline": "264842.8", "status": "active-claim", "source": "unrefereed public claim (2026-10-22), energy recomputed by the task builder; refereed best: Amore and Wales 2026, 264837.58585036", "publication_date": "2026-10-22", "history": [{"value": "264837.70097130", "source": "Roshal et al. 2015"}, {"value": "264837.58585036", "source": "Amore and Wales 2026"}, {"value": "264837.52870412", "source": "unrefereed public claim 2026-10-14"}]},
    "752": {"record": "271360.98891959", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "0.27", "baseline": "271366.4", "status": "stale", "source": "Wales, McKay, Altschuler 2009 (271360.9889195); reproduced by Amore and Wales 2026 (271360.98891959)", "publication_date": "2009-06", "history": []},
    "812": {"record": "316890.4580541", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "0.32", "baseline": "316896.8", "status": "stale", "source": "Wales and Ulker 2006 (Phys. Rev. B 74, 212101); reproduced by Amore and Wales 2026 (316890.45805414)", "publication_date": "2006-12", "history": []},
    "912": {"record": "400657.6165027", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "0.40", "baseline": "400665.6", "status": "stale", "source": "Wales and Ulker 2006; reproduced by Amore and Wales 2026 (400657.61650272)", "publication_date": "2006-12", "history": []},
    "972": {"record": "455651.08093509", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "0.46", "baseline": "455660.2", "status": "stale", "source": "Wales and Ulker 2006 (455651.0809351); reproduced by Amore and Wales 2026 (455651.08093509)", "publication_date": "2006-12", "history": []},
    "1382": {"record": "926576.09685898", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "0.93", "baseline": "926594.6", "status": "active-claim", "source": "unrefereed public claim (2026-10-14), energy recomputed by the task builder; refereed best: Amore and Wales 2026, 926576.10303295", "publication_date": "2026-10-14", "history": [{"value": "926576.11756060", "source": "Wales, McKay, Altschuler 2009"}, {"value": "926576.10303295", "source": "Amore and Wales 2026"}]},
    "2000": {"record": "1950575.58888456", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "1.95", "baseline": "1950614.6", "status": "active", "source": "Amore and Wales 2026 (arXiv:2610.08122, Table 4)", "publication_date": "2026-10-06", "history": [{"value": "1950575.63893870", "source": "Wales, McKay, Altschuler 2009"}]},
    "2832": {"record": "3926824.75006776", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "3.9", "baseline": "3926903.3", "status": "active", "source": "Amore and Wales 2026 (arXiv:2610.08122, Table 4)", "publication_date": "2026-10-06", "history": [{"value": "3926826.08864710", "source": "Wales, McKay, Altschuler 2009"}]},
    "4352": {"record": "9311272.990970789", "match_tol": "1e-4", "beat_tol": "1e-4", "target_gain": "9.3", "baseline": "9311459.2", "status": "active", "source": "Amore and Wales 2026 (arXiv:2610.08122, Tables 4-5)", "publication_date": "2026-10-06", "history": [{"value": "9311276.27551950", "source": "Wales, McKay, Altschuler 2009"}, {"value": "9311275.08620466", "source": "Wales 2023, unpublished (as quoted in arXiv:2610.08122)"}]}
  }
}
"""


def main():
    sub_dir = sys.argv[1] if len(sys.argv) > 1 else "submission"
    t0 = time.time()
    rec, rv, note = cc.load_records(__file__, BUILTIN_RECORDS)
    insts = rec["instances"]
    try:
        sub = cc.read_json(os.path.join(sub_dir, "thomson.json"), MAX_BYTES)
        pts_by_n = cc.parse_instances(sub, set(insts))
    except cc.Bad as e:
        cc.emit(False, None, None, f"invalid: {e}; {note}", rv)
        return
    results, scores, statuses, gains = {}, {}, {}, {}
    try:
        for n in sorted(pts_by_n):
            key = str(n)
            t1 = time.time()
            try:
                upts, delta = cc.unit_floats(pts_by_n[n])
                S, B, tmax = cc.pair_sum(upts, delta)
            except cc.Bad as e:
                raise cc.Bad(f"N={n}: {e}")
            e_hi = Fraction(S) + Fraction(B)
            e_lo = Fraction(S) - Fraction(B)
            sc, st = cc.instance_score(e_hi, insts[key], "min")
            gain = Fraction(insts[key]["record"]) - e_hi
            scores[key], statuses[key], gains[key] = sc, st, gain
            results[key] = {"energy": f"{S:.10f}", "energy_hi": f"{float(e_hi):.10f}", "err_bound": f"{B:.3e}",
                            "record": insts[key]["record"], "gain_vs_record": f"{float(gain):.6e}",
                            "status": st, "score": cc.floor4(sc), "min_dist": f"{1 / tmax:.6f}"}
            print(f"N={n}: E in [{float(e_lo):.10f}, {float(e_hi):.10f}] (bound {B:.2e}), record "
                  f"{insts[key]['record']}, {st}, instance score {sc:.4f}  ({time.time() - t1:.1f}s)", flush=True)
    except cc.Bad as e:
        cc.emit(False, None, None, f"invalid: {e}; {note}", rv)
        return
    total = cc.floor4(sum(scores.values()) / len(insts))
    ms = cc.milestone(statuses, scores, gains, insts)
    missing = [k for k in sorted(insts, key=int) if k not in scores]
    nb = sum(1 for s in statuses.values() if s == "beat")
    nm = sum(1 for s in statuses.values() if s == "match")
    msg = (f"{len(scores)}/{len(insts)} instances checked ({nb} beat, {nm} match); "
           f"missing: {', '.join(missing) if missing else 'none'}; {note}; {time.time() - t0:.1f}s")
    cc.emit(True, ms, total, msg, rv, {"instances": results})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never crash without a JSON line
        print(f'{{"valid": false, "level": null, "milestone": null, "score": null, "message": "checker error: {type(e).__name__}", "records_version": ""}}')
