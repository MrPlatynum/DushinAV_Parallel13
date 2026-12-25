#!/usr/bin/env python3
"""
Проверка ЛР13 (python scripts/check.py, около минуты): каждая стадия на 1–7 процессах, «линейка» и «сетка»,
должна дать побитно тот же последний слой, что последовательная схема ЛР10 с векторизованным шагом.
Сетка небольшая и неровная (N = 37), чтобы блоки были разного размера.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from heat2d import KERNELS, Problem, set_boundary, u_init  # noqa: E402
from heat13 import STAGES  # noqa: E402

N, M, TAU = 37, 60, 1e-3
PROCS = (1, 2, 3, 4, 6, 7)


def reference():
    problem = Problem(N_x=N, N_y=N, M=M, T=TAU * M)
    x, y, t = problem.x, problem.y, problem.t
    u = u_init(x[:, None], y[None, :])
    set_boundary(u, x, y, t[0])
    new = u.copy()
    for m in range(M):
        KERNELS["numpy"](u, new, problem.h_x, problem.h_y, problem.tau, problem.eps)
        set_boundary(new, x, y, t[m + 1])
        u, new = new, u
    return hashlib.sha1(np.ascontiguousarray(u).tobytes()).hexdigest()[:16]


def run(p, stage, dims):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    cmd = [mpiexec, "-n", str(p), sys.executable, str(ROOT / "src" / "heat13.py"),
           "--stage", stage, "--dims", str(dims), "--N", str(N), "--M", str(M),
           "--tau", str(TAU), "--json"]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        return None, out.stderr.strip().splitlines()[-1:]
    return json.loads(out.stdout.strip().splitlines()[-1]), None


def main():
    expected = reference()
    print(f"reference (sequential, numpy kernel): hash {expected}")
    failures = 0
    for dims in (1, 2):
        for p in PROCS:
            for stage in STAGES:
                row, error = run(p, stage, dims)
                ok = row is not None and row["hash"] == expected
                failures += not ok
                detail = (
                    f"hash {row['hash']} dims {row['dims']}"
                    if row
                    else f"error {error}"
                )
                topology = "1d" if dims == 1 else "2d"
                print(
                    f"{'OK  ' if ok else 'FAIL'} p={p} {topology} {stage:10s} {detail}",
                    flush=True,
                )
    print("ALL OK" if failures == 0 else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
