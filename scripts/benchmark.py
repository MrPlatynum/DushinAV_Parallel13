#!/usr/bin/env python3
"""
Замеры ЛР13; сырые результаты — report/raw/<эксперимент>.json, графики и таблицы строит analyze.py.

python scripts/benchmark.py            # всё (около 17 минут)
python scripts/benchmark.py profile    # профили cProfile исходной и оптимизированных стадий (около минуты)
python scripts/benchmark.py chain      # один обмен «цепочкой» и сдвигом, 2–16 процессов (около минуты)
python scripts/benchmark.py stages     # T(p) всех стадий, N = 200, «линейка» и «сетка» (около 10 минут)
python scripts/benchmark.py large      # N = 1000, M = 300 (около 6 минут)

Стадия lecture (двойной цикл по массиву numpy) примерно в 80 раз медленнее остальных, поэтому для неё M = 100:
сравнение идёт по времени одного шага. Переменная окружения MPIEXEC — путь к mpiexec.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
PROCS = (1, 2, 4, 6, 8, 9, 12, 16)
FAST = ("numpy", "shift", "persistent", "overlap")


def heat13(p, stage, dims=1, N=200, M=4000, tau=1e-3, profile=None):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    cmd = [mpiexec, "-n", str(p), sys.executable, str(ROOT / "src" / "heat13.py"), "--stage", stage,
           "--dims", str(dims), "--N", str(N), "--M", str(M), "--tau", str(tau), "--json"]  # fmt: skip
    if profile:
        cmd += ["--profile", str(profile)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def save(name, rows):
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def show(name, row):
    print(f"{name:7s} {row['stage']:10s} p={row['p']:<2d} dims={str(row['dims']):7s} N={row['N']:<4d} M={row['M']:<4d} "
          f"loop {row['loop']:8.3f} s  compute {row['compute']:7.3f}  "
          f"exchange {row['exchange']:6.3f}  wait {row['wait']:6.3f}",
          flush=True)  # fmt: skip


def profile():
    runs = [("lecture", 1, 100), ("lecture", 4, 100), ("numpy", 1, 4000), ("numpy", 16, 4000),
            ("shift", 16, 4000), ("overlap", 16, 4000)]  # fmt: skip
    rows = []
    for stage, p, M in runs:
        directory = RAW / "prof" / f"{stage}_p{p}"
        row = heat13(p, stage, M=M, profile=directory)
        row["profile_dir"] = str(directory.relative_to(ROOT))
        rows.append(row)
        show("profile", row)
    save("profile", rows)


def sweep(name, configs, rounds):
    """Конфигурации перебираются по кругу rounds раз: дрейф скорости машины достаётся всем поровну."""
    rows = []
    for k in range(rounds):
        for config in configs:
            row = heat13(**config)
            row["round"] = k
            rows.append(row)
            save(name, rows)
            show(name, row)


def stages():
    configs = [dict(p=p, stage="lecture", M=100) for p in PROCS]
    configs += [dict(p=p, stage=s, dims=1) for p in PROCS for s in FAST]
    # «Сетка» на 1 и 2 процессах — та же «линейка» (Compute_dims даёт 1 x 1 и 2 x 1).
    configs += [dict(p=p, stage=s, dims=2) for p in PROCS if p >= 4 for s in FAST]
    sweep("stages", configs, rounds=2)


def large():
    configs = [dict(p=p, stage=s, N=1000, M=300, tau=1e-4) for p in PROCS for s in FAST]
    sweep("large", configs, rounds=2)


def chain():
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    rows = []
    for size in (201, 1001):
        for p in (2, 4, 8, 12, 16):
            cmd = [
                mpiexec,
                "-n",
                str(p),
                sys.executable,
                str(ROOT / "src" / "chain_demo.py"),
                "--size",
                str(size),
                "--json",
            ]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            row = json.loads(out.strip().splitlines()[-1])
            rows.append(row)
            print(f"chain   p={p:<2d} size={size:<5d} max finish: chain {max(row['chain']):7.1f} us, "
                  f"shift {max(row['shift']):7.1f} us", flush=True)  # fmt: skip
    save("chain", rows)


EXPERIMENTS = {"profile": profile, "chain": chain, "stages": stages, "large": large}


def main():
    names = sys.argv[1:] or list(EXPERIMENTS)
    for name in names:
        if name not in EXPERIMENTS:
            sys.exit(f"неизвестный эксперимент {name}; есть: {', '.join(EXPERIMENTS)}")
        EXPERIMENTS[name]()


if __name__ == "__main__":
    main()
