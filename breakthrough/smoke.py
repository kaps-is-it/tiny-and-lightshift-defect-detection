"""Smoke-test every breakthrough module for ~55s: report early crashes only."""
from __future__ import annotations

import subprocess
import sys
import time

MODULES = ["post1", "feat5", "feat6", "sixview", "feat7", "bures", "localsub_member",
           "tta1", "msfeat", "backbone1", "d3cache", "d3_score", "recon1", "partdec",
           "ens2", "transfer", "export1", "faiss1", "finetune", "supervised", "export_sup"]
TIMEOUT = 55


def main() -> None:
    for mod in MODULES:
        t0 = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "-m", f"breakthrough.{mod}"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            out, _ = proc.communicate(timeout=TIMEOUT)
            status = "FINISHED" if proc.returncode == 0 else f"EXIT{proc.returncode}"
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            status = "STARTED-OK(killed)" if "Traceback" not in (out or "") else "CRASH-EARLY"
        if proc.returncode not in (0, None) and status.startswith("EXIT"):
            status = "CRASH-EARLY" if "Traceback" in (out or "") else status
        tail = (out or "").strip().splitlines()[-3:]
        print(f"{mod:18s} {status:18s} {time.perf_counter()-t0:5.0f}s | {' / '.join(tail)[:180]}", flush=True)
    print("SMOKE DONE", flush=True)


if __name__ == "__main__":
    main()
