#!/usr/bin/env python3
"""
Общая часть ЛР10: задача (10.1) лекции 10, явная схема, ядра шага, разбиение узлов, аргументы и вывод.

eps (u_xx + u_yy) - u_t = -u (u_x + u_y) - u^3 в (a, b) x (c, d), t в (t_0, T];
u = 0,33 на всей границе, u(x, y, t_0) = u_init(x, y).

Ядра делают шаг над «расширенным» блоком u: новые значения считаются в u[1:-1, 1:-1], а крайние строки и
столбцы — граничные условия или узлы соседних процессов. Так одни и те же функции служат и последовательной
версии (вся сетка), и параллельным (блок процесса с соседями). Индекс по y последний: строка u[i] — непрерывный
кусок памяти, столбец u[:, j] — нет.
"""

import argparse
import hashlib
import json

import numpy as np

__all__ = [
    "KERNELS",
    "u_init",
    "u_left",
    "u_right",
    "u_top",
    "u_bottom",
    "set_boundary",
    "Problem",
    "block_sizes",
    "frame_indices",
    "parser",
    "problem_from_args",
    "save_frames",
    "print_summary",
]

EPS = 10 ** (-1.5)


def u_init(x, y):
    return 0.5 * np.tanh(1 / EPS * ((x - 0.5) ** 2 + (y - 0.5) ** 2 - 0.35**2)) - 0.17


def u_left(y, t):
    return 0.33


def u_right(y, t):
    return 0.33


def u_top(x, t):
    return 0.33


def u_bottom(x, t):
    return 0.33


def set_boundary(u, x, y, t, left=True, right=True, bottom=True, top=True):
    """Граничные условия на сторонах блока, лежащих на границе области; углы — от top и bottom, как в лекции."""
    if left:
        u[0, :] = u_left(y, t)
    if right:
        u[-1, :] = u_right(y, t)
    if bottom:
        u[:, 0] = u_bottom(x, t)
    if top:
        u[:, -1] = u_top(x, t)


# --- Ядра шага: new[1:-1, 1:-1] по слою u. Порядок операций одинаков во всех трёх, как в формуле лекции.


def _step_lecture(u, new, h_x, h_y, tau, eps):
    for i in range(1, u.shape[0] - 1):
        for j in range(1, u.shape[1] - 1):
            d2x = (u[i + 1, j] - 2 * u[i, j] + u[i - 1, j]) / h_x**2
            d2y = (u[i, j + 1] - 2 * u[i, j] + u[i, j - 1]) / h_y**2
            d1x = (u[i + 1, j] - u[i - 1, j]) / (2 * h_x)
            d1y = (u[i, j + 1] - u[i, j - 1]) / (2 * h_y)
            new[i, j] = u[i, j] + tau * (
                eps * (d2x + d2y) + u[i, j] * (d1x + d1y) + u[i, j] ** 3
            )


def _step_loop(u, new, h_x, h_y, tau, eps):
    v = u.tolist()
    hx2, hy2, hx2c, hy2c = h_x**2, h_y**2, 2 * h_x, 2 * h_y
    rows = []
    for i in range(1, len(v) - 1):
        lo, row, hi = v[i - 1], v[i], v[i + 1]
        out = [0.0] * (len(row) - 2)
        for j in range(1, len(row) - 1):
            c, down, up = row[j], row[j - 1], row[j + 1]
            d2x = (hi[j] - 2 * c + lo[j]) / hx2
            d2y = (up - 2 * c + down) / hy2
            d1x = (hi[j] - lo[j]) / hx2c
            d1y = (up - down) / hy2c
            out[j - 1] = c + tau * (eps * (d2x + d2y) + c * (d1x + d1y) + c**3)
        rows.append(out)
    if rows:
        new[1:-1, 1:-1] = rows


def _step_numpy(u, new, h_x, h_y, tau, eps):
    c = u[1:-1, 1:-1]
    xp, xm, yp, ym = u[2:, 1:-1], u[:-2, 1:-1], u[1:-1, 2:], u[1:-1, :-2]
    d2x = (xp - 2 * c + xm) / h_x**2
    d2y = (yp - 2 * c + ym) / h_y**2
    d1x = (xp - xm) / (2 * h_x)
    d1y = (yp - ym) / (2 * h_y)
    new[1:-1, 1:-1] = c + tau * (eps * (d2x + d2y) + c * (d1x + d1y) + c**3)


# lecture — код лекции (индексация массива numpy в двойном цикле), loop — тот же цикл над списками Python,
# numpy — векторизованный шаг.
KERNELS = {"lecture": _step_lecture, "loop": _step_loop, "numpy": _step_numpy}


class Problem:
    def __init__(
        self,
        N_x=200,
        N_y=200,
        M=4000,
        T=4.0,
        a=-2.0,
        b=2.0,
        c=-2.0,
        d=2.0,
        t_0=0.0,
        eps=EPS,
    ):
        self.N_x, self.N_y, self.M, self.eps = N_x, N_y, M, eps
        self.x, self.h_x = np.linspace(a, b, N_x + 1, retstep=True)
        self.y, self.h_y = np.linspace(c, d, N_y + 1, retstep=True)
        self.t, self.tau = np.linspace(t_0, T, M + 1, retstep=True)


def block_sizes(total, numprocs):
    ave, res = divmod(total, numprocs)
    rcounts = np.array(
        [ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32
    )
    displs = np.concatenate(([0], np.cumsum(rcounts)[:-1])).astype(np.int32)
    return rcounts, displs


def frame_indices(M, frames):
    if frames <= 0:
        return np.array([M])
    return np.unique(np.linspace(0, M, min(frames, M + 1)).round().astype(int))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--N", type=int, default=200, help="число интервалов по x и по y")
    p.add_argument("--M", type=int, default=4000, help="число шагов по времени")
    p.add_argument("--T", type=float, default=4.0, help="конечный момент времени")
    p.add_argument("--kernel", choices=list(KERNELS), default="loop")
    p.add_argument(
        "--frames",
        type=int,
        default=50,
        help="сколько слоёв записать в файл; 0 — только последний",
    )
    p.add_argument("--output", default="results_of_calculations.npz")
    p.add_argument(
        "--no-save", action="store_true", help="не записывать файл результатов"
    )
    p.add_argument(
        "--json", action="store_true", help="одна строка JSON (для benchmark.py)"
    )
    return p


def problem_from_args(args):
    if args.no_save:
        args.output = ""
    return Problem(N_x=args.N, N_y=args.N, M=args.M, T=args.T)


def save_frames(path, problem, frames, layers):
    if path:
        np.savez(path, x=problem.x, y=problem.y, t=problem.t[frames], u=layers)


def print_summary(args, version, numprocs, times, final, extra=None):
    if args.json:
        row = {
            "version": version,
            "p": numprocs,
            "N": args.N,
            "M": args.M,
            "kernel": args.kernel,
            **(extra or {}),
            **times,
            "hash": hashlib.sha1(final.tobytes()).hexdigest()[:16],
            "min": float(final.min()),
            "max": float(final.max()),
        }
        print(json.dumps(row))
        return
    print(
        f"{version}: N_x = N_y = {args.N}, M = {args.M}, kernel = {args.kernel}, processes = {numprocs}"
    )
    if extra:
        print("  " + ", ".join(f"{k} = {v}" for k, v in extra.items()))
    print(f"Elapsed time is {times['total']:.4f} sec. (time loop {times['loop']:.4f})")
    phases = {k: v for k, v in times.items() if k not in ("total", "loop")}
    if phases:
        print("  " + ", ".join(f"{k} {v:.4f}" for k, v in phases.items()))
    print(f"u(x, y, T): min {final.min():.6f}, max {final.max():.6f}")
    if args.output:
        print(f"Result written to {args.output}")
