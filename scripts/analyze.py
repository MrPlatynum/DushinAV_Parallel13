#!/usr/bin/env python3
"""
Таблицы report/*.csv, профили report/profile_top.txt и графики report/*.png по report/raw (python scripts/analyze.py).
Время конфигурации — медиана по кругам замера, в миллисекундах на шаг по времени.
"""

import csv
import json
import pstats
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
OUT = ROOT / "report"
STAGES = ("lecture", "numpy", "shift", "persistent", "overlap")
LABELS = {
    "lecture": "1. код лекции 10",
    "numpy": "2. + векторизация",
    "shift": "3. + обмен без цепочки",
    "persistent": "4. + отложенные запросы",
    "overlap": "5. + перекрытие счёта и обмена",
}
COLORS = {stage: f"C{k}" for k, stage in enumerate(STAGES)}
# Вызовы mpi4py (Cython) cProfile отдельно не показывает: их время входит в tottime методов Halo.
EXCHANGE = ("chain", "shift", "start", "wait")


def write_csv(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def func_name(key):
    filename, line, name = key
    if filename == "~":
        return (
            name.replace("<method '", "")
            .replace("' of 'mpi4py.MPI.", " (")
            .replace("' objects>", ")")
        )
    return f"{Path(filename).name}:{line} {name}"


def profile():
    runs = json.loads((RAW / "profile.json").read_text(encoding="utf-8"))
    rows, lines = [], []
    for run in runs:
        directory = ROOT / run["profile_dir"]
        p = run["p"]
        for rank in range(p):
            stats = pstats.Stats(str(directory / f"rank{rank}.prof"))
            entries = stats.stats  # type: ignore[attr-defined]
            total = sum(v[2] for v in entries.values())
            kernel = sum(v[2] for k, v in entries.items() if k[2].startswith("step_"))
            mpi = {
                c: sum(
                    v[2]
                    for k, v in entries.items()
                    if k[2] == c and k[0].endswith("heat13.py")
                )
                for c in EXCHANGE
            }
            rows.append([run["stage"], p, rank, f"{total:.3f}", f"{kernel:.3f}", f"{kernel / total:.3f}"]
                        + [f"{mpi[c]:.3f}" for c in EXCHANGE])  # fmt: skip
            if rank not in (0, p // 2, p - 1):
                continue
            top = sorted(entries.items(), key=lambda kv: kv[1][2], reverse=True)[:6]
            lines.append(
                f"## {run['stage']}, p = {p}, процесс {rank}: всего {total:.3f} с (M = {run['M']})"
            )
            lines.append(f"{'ncalls':>9} {'tottime':>9} {'cumtime':>9}  функция")
            for key, (cc, nc, tt, ct, _) in top:
                lines.append(f"{nc:>9} {tt:>9.3f} {ct:>9.3f}  {func_name(key)}")
            lines.append("")
    write_csv("profile", ["stage", "p", "rank", "total_s", "kernel_s", "kernel_share"] + [f"{c}_s" for c in EXCHANGE],
              rows)  # fmt: skip
    (OUT / "profile_top.txt").write_text("\n".join(lines), encoding="utf-8")


def aggregate(name):
    rows = json.loads((RAW / f"{name}.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[
            (row["stage"], len(row["dims"]) if row["p"] > 1 else 1, row["p"])
        ].append(row)
    table = {}
    for key, runs in groups.items():
        M = runs[0]["M"]
        ms = (
            lambda field: 1e3 * float(np.median([r[field] for r in runs])) / M
        )  # noqa: E731
        loops = [r["loop"] for r in runs]
        table[key] = {"step": ms("loop"), "compute": ms("compute"), "exchange": ms("exchange"), "wait": ms("wait"),
                      "spread": float(max(loops) / min(loops) - 1), "dims": runs[0]["dims"],
                      "hash": {r["hash"] for r in runs}, "per_rank": runs[0]["per_rank"], "M": M}  # fmt: skip
    return table


def base_for(table, stage):
    return (
        table[(stage, 1, 1)]["step"]
        if stage == "lecture"
        else table[("numpy", 1, 1)]["step"]
    )


def stages_table(table, name):
    rows = []
    origin = table.get(("lecture", 1, 1), {}).get("step")
    for (stage, dims, p), e in sorted(
        table.items(), key=lambda kv: (STAGES.index(kv[0][0]), kv[0][1], kv[0][2])
    ):
        S = base_for(table, stage) / e["step"]
        rows.append([stage, "2d" if dims == 2 else "1d", p, "x".join(map(str, e["dims"])), f"{e['step']:.4g}",
                     f"{e['compute']:.4g}", f"{e['exchange'] + e['wait']:.4g}", f"{S:.2f}", f"{S / p:.2f}",
                     f"{origin / e['step']:.1f}" if origin else "", f"{e['spread']:.2f}", len(e["hash"])])  # fmt: skip
    write_csv(name, ["stage", "topology", "p", "dims", "ms_per_step", "compute_ms", "comm_ms", "S", "E",
                     "speedup_vs_lecture_p1", "spread", "distinct_hashes"], rows)  # fmt: skip


def plot_stages(table, name, title, dims_list=(1, 2)):
    fig, axes = plt.subplots(
        len(dims_list), 3, figsize=(14, 4.2 * len(dims_list)), squeeze=False
    )
    for row, dims in enumerate(dims_list):
        for stage in STAGES:
            points = sorted(
                (p, e)
                for (s, d, p), e in table.items()
                if s == stage and (d == dims or p == 1)
            )
            if stage == "lecture" and dims == 2 or len(points) < 2:
                continue
            ps = [p for p, _ in points]
            steps = [e["step"] for _, e in points]
            S = [base_for(table, stage) / v for v in steps]
            style = {"color": COLORS[stage], "label": LABELS[stage]}
            axes[row, 0].plot(ps, steps, "o-", **style)
            axes[row, 1].plot(ps, S, "o-", **style)
            axes[row, 2].plot(ps, [s / p for s, p in zip(S, ps)], "o-", **style)
        topology = "«линейка»" if dims == 1 else "«сетка»"
        axes[row, 0].set_yscale("log")
        axes[row, 0].set_ylabel("мс на шаг (лог. шкала)")
        axes[row, 1].set_ylabel("ускорение S относительно p = 1")
        axes[row, 2].set_ylabel("эффективность E = S / p")
        axes[row, 2].set_ylim(0, 1.2)
        for ax in axes[row]:
            ax.set_xlabel(f"процессов, {topology}")
            ax.grid(alpha=0.3)
        axes[row, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def plot_chain():
    rows = json.loads((RAW / "chain.json").read_text(encoding="utf-8"))
    table = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for row in rows:
        table.append([row["size"], row["p"], f"{max(row['chain']):.1f}", f"{max(row['shift']):.1f}"]
                     + [f"{v:.1f}" for v in row["chain"]])  # fmt: skip
        if row["size"] == 201 and row["p"] == 12:
            for name, label in (
                ("chain", "«цепочка» (лекция 10)"),
                ("shift", "сдвиг (лекция 14)"),
            ):
                axes[0].plot(range(row["p"]), row[name], "o-", label=label)
    for name, label in (("chain", "«цепочка»"), ("shift", "сдвиг")):
        for size, style in ((201, "o-"), (1001, "s--")):
            points = [(r["p"], max(r[name])) for r in rows if r["size"] == size]
            axes[1].plot(*zip(*points), style, label=f"{label}, строка из {size} чисел")
    axes[0].set_xlabel("номер процесса (12 процессов, строка из 201 числа)")
    axes[0].set_ylabel("обмен закончен через, мкс")
    axes[1].set_xlabel("процессов")
    axes[1].set_ylabel("последний процесс закончил через, мкс")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=0)
    fig.suptitle(
        "Один обмен соседними строками сразу после Barrier (src/chain_demo.py)"
    )
    fig.tight_layout()
    fig.savefig(OUT / "chain.png", dpi=130)
    plt.close(fig)
    write_csv(
        "chain",
        ["size", "p", "chain_max_us", "shift_max_us", "chain_us_by_rank..."],
        table,
    )


def main():
    profile()
    stages = aggregate("stages")
    stages_table(stages, "stages")
    plot_stages(
        stages,
        "stages",
        "N = 200, M = 4000: время шага, ускорение и эффективность по стадиям",
    )
    plot_chain()
    large = aggregate("large")
    stages_table(large, "large")
    plot_stages(
        large,
        "large",
        "N = 1000, M = 300: время шага, ускорение и эффективность",
        dims_list=(1,),
    )
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
