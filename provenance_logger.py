import json, os
from datetime import datetime, timezone

class ProvenanceLogger:
    def __init__(self, path="provenance.json", problem="p27", task_id="thomson-large-n"):
        self.path = path
        self.data = {"problem": problem, "task_id": task_id, "started_utc": datetime.now(timezone.utc).isoformat(), "method": "Caspar-Klug Eisenstein-lattice geodesic spheres + icosahedral orbits + Fibonacci jitter + L-BFGS-B + 3-mode basin-hopping", "events": []}
    def log(self, n, stage, energy, score, elapsed_s, meta=None):
        self.data["events"].append({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "N": int(n), "stage": stage, "energy": float(energy), "score": float(score), "elapsed_s": round(float(elapsed_s), 2), "meta": meta or {}})
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f: json.dump(self.data, f, indent=2)
        os.replace(tmp, self.path)
