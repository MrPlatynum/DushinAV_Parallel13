#!/usr/bin/env python3
"""
Финальный проект: явная схема для двумерного уравнения теплопроводности (ЛР10, лекция 10) и её пошаговая
оптимизация по лекции 14. Стадии (--stage) — каждая добавляет одно изменение к предыдущей:

  lecture     код лекции 10: шаг двойным циклом по массиву numpy, обмен «цепочкой» — сначала Sendrecv
              с соседом слева, затем с соседом справа (лекция 14 разбирает его как ошибку);
  numpy       векторизованный шаг, обмен прежний;
  shift       обмен без цепочки (лекция 14): все одновременно шлют вправо и принимают слева, затем наоборот;
  persistent  отложенные запросы Send_init/Recv_init, все направления одним Startall и одним Waitall;
  overlap     то же, но пока идут пересылки, считаются внутренние узлы, а после Waitall — узлы у границы.

Топология: --dims 1 — «линейка» (делится x), --dims 2 — «сетка» (Compute_dims). Результат любой стадии
побитно равен последовательному. С --profile DIR каждый процесс пишет профиль cProfile в DIR/rank<k>.prof.

Запуск: mpiexec -n 4 python src/heat13.py --stage overlap [--dims 2] [--N 200] [--M 4000] [--tau 1e-3]
"""

import argparse
import cProfile
import hashlib
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI

from heat2d import Problem, block_sizes, set_boundary, u_init

STAGES = ("lecture", "numpy", "shift", "persistent", "overlap")
TAG_UP, TAG_DOWN = 0, 1


def step_lecture(u, new, rows, cols, h_x, h_y, tau, eps):
    for i in range(*rows):
        for j in range(*cols):
            d2x = (u[i + 1, j] - 2 * u[i, j] + u[i - 1, j]) / h_x**2
            d2y = (u[i, j + 1] - 2 * u[i, j] + u[i, j - 1]) / h_y**2
            d1x = (u[i + 1, j] - u[i - 1, j]) / (2 * h_x)
            d1y = (u[i, j + 1] - u[i, j - 1]) / (2 * h_y)
            new[i, j] = u[i, j] + tau * (
                eps * (d2x + d2y) + u[i, j] * (d1x + d1y) + u[i, j] ** 3
            )


def step_numpy(u, new, rows, cols, h_x, h_y, tau, eps):
    (a, b), (c, d) = rows, cols
    if a >= b or c >= d:
        return
    centre = u[a:b, c:d]
    xp, xm = u[a + 1:b + 1, c:d], u[a - 1:b - 1, c:d]  # fmt: skip
    yp, ym = u[a:b, c + 1:d + 1], u[a:b, c - 1:d - 1]  # fmt: skip
    d2x = (xp - 2 * centre + xm) / h_x**2
    d2y = (yp - 2 * centre + ym) / h_y**2
    d1x = (xp - xm) / (2 * h_x)
    d1y = (yp - ym) / (2 * h_y)
    new[a:b, c:d] = centre + tau * (
        eps * (d2x + d2y) + centre * (d1x + d1y) + centre**3
    )


def _bounds(coord, dims, total):
    rcounts, displs = block_sizes(total, dims)
    lo, hi = int(displs[coord]), int(displs[coord] + rcounts[coord])
    return lo, hi, max(lo - 1, 0), min(hi + 1, total)


class Halo:
    """
    Обмен соседними узлами расширенного блока по каждому делящемуся направлению. Для каждого из двух слоёв
    (u и new меняются местами) заранее описаны буферы: строки u[k] непрерывны, столбцы u[:, k] — производный
    тип MPI. Отложенный запрос привязан к памяти, поэтому запросов два набора — по одному на слой.
    """

    def __init__(self, comm, layers):
        self.comm = comm
        n_x, n_y = layers[0].shape
        self.column = MPI.DOUBLE.Create_vector(n_x, 1, n_y).Commit()
        self.dirs = []
        for axis in range(comm.Get_dim()):
            lo, hi = comm.Shift(direction=axis, disp=1)
            self.dirs.append((axis, lo, hi))
        self.buffers = [self._buffers(u) for u in layers]
        self.requests = [self._persistent(b) for b in self.buffers]

    def _part(self, u, axis, k):
        if axis == 0:
            return [u[k], MPI.DOUBLE]
        return [u.reshape(-1)[k % u.shape[1]:], 1, self.column]  # fmt: skip

    def _buffers(self, u):
        """(ось, соседи, что отправить, куда принять, сторона) для обмена с нижним и с верхним соседом."""
        out = []
        for axis, lo, hi in self.dirs:
            out.append(
                (axis, lo, hi, self._part(u, axis, 1), self._part(u, axis, 0), "lo")
            )
            out.append(
                (axis, lo, hi, self._part(u, axis, -2), self._part(u, axis, -1), "hi")
            )
        return out

    def _persistent(self, buffers):
        requests = []
        for axis, lo, hi, send, recv, side in buffers:
            peer = lo if side == "lo" else hi
            if peer == MPI.PROC_NULL:
                continue
            # Узел, ушедший вниз (к lo), сосед примет как пришедший сверху: метки зеркальны.
            send_tag, recv_tag = (
                (TAG_DOWN, TAG_UP) if side == "lo" else (TAG_UP, TAG_DOWN)
            )
            requests.append(
                self.comm.Send_init(send, dest=peer, tag=2 * axis + send_tag)
            )
            requests.append(
                self.comm.Recv_init(recv, source=peer, tag=2 * axis + recv_tag)
            )
        return requests

    def chain(self, layer):
        """Как в лекции 10: if rank > 0: Sendrecv с левым; if rank < n - 1: Sendrecv с правым."""
        for axis, lo, hi, send, recv, side in self.buffers[layer]:
            peer = lo if side == "lo" else hi
            if peer != MPI.PROC_NULL:
                self.comm.Sendrecv(
                    send, dest=peer, sendtag=0, recvbuf=recv, source=peer, recvtag=0
                )

    def shift(self, layer):
        """Лекция 14: вверх уходит и снизу приходит одновременно у всех, затем наоборот."""
        by_axis: dict = {}
        for axis, lo, hi, send, recv, side in self.buffers[layer]:
            by_axis.setdefault(axis, {})[side] = (lo, hi, send, recv)
        for sides in by_axis.values():
            lo, hi, send_lo, recv_lo = sides["lo"]
            _, _, send_hi, recv_hi = sides["hi"]
            self.comm.Sendrecv(
                send_hi, dest=hi, sendtag=1, recvbuf=recv_lo, source=lo, recvtag=1
            )
            self.comm.Sendrecv(
                send_lo, dest=lo, sendtag=2, recvbuf=recv_hi, source=hi, recvtag=2
            )

    def start(self, layer):
        MPI.Prequest.Startall(self.requests[layer])

    def wait(self, layer):
        MPI.Request.Waitall(self.requests[layer])

    def free(self):
        for group in self.requests:
            for request in group:
                request.Free()
        self.column.Free()


def regions(shape, dirs):
    """Внутренняя часть (не зависит от присланных узлов) и рамка вокруг неё; вместе — [1, n-1) x [1, m-1)."""
    n_x, n_y = shape
    has = {}
    for axis, lo, hi in dirs:
        has[axis, "lo"], has[axis, "hi"] = lo != MPI.PROC_NULL, hi != MPI.PROC_NULL
    i0 = 2 if has.get((0, "lo")) else 1
    i1 = max(n_x - 2 if has.get((0, "hi")) else n_x - 1, i0)
    j0 = 2 if has.get((1, "lo")) else 1
    j1 = max(n_y - 2 if has.get((1, "hi")) else n_y - 1, j0)
    inner = ((i0, i1), (j0, j1))
    frame = [
        ((1, i0), (1, n_y - 1)),
        ((i1, n_x - 1), (1, n_y - 1)),
        ((i0, i1), (1, j0)),
        ((i0, i1), (j1, n_y - 1)),
    ]
    return inner, frame


def solve(comm, problem, stage, phases):
    """Последний слой на процессе 0 топологии; phases — время фаз этого процесса."""
    rank = comm.Get_rank()
    dims, coords = list(comm.Get_topo()[0]), list(comm.Get_coords(rank))
    dims += [1] * (2 - len(dims))
    coords += [0] * (2 - len(coords))
    x, y, t = problem.x, problem.y, problem.t
    ix, iy = _bounds(coords[0], dims[0], len(x)), _bounds(coords[1], dims[1], len(y))
    x_aux, y_aux = x[ix[2]:ix[3]], y[iy[2]:iy[3]]  # fmt: skip
    own = (slice(ix[0] - ix[2], ix[1] - ix[2]), slice(iy[0] - iy[2], iy[1] - iy[2]))
    sides = {
        "left": coords[0] == 0,
        "right": coords[0] == dims[0] - 1,
        "bottom": coords[1] == 0,
        "top": coords[1] == dims[1] - 1,
    }
    kernel = step_lecture if stage == "lecture" else step_numpy
    coef = (problem.h_x, problem.h_y, problem.tau, problem.eps)

    first = u_init(x_aux[:, None], y_aux[None, :])
    set_boundary(first, x_aux, y_aux, t[0], **sides)
    layers = [first, first.copy()]
    halo = Halo(comm, layers)
    full = ((1, first.shape[0] - 1), (1, first.shape[1] - 1))
    inner, frame = regions(first.shape, halo.dirs)
    for key in ("compute", "exchange", "wait"):
        phases[key] = 0.0
    cur = 0
    comm.Barrier()
    for m in range(problem.M):
        u, new = layers[cur], layers[1 - cur]
        t0 = MPI.Wtime()
        if stage == "overlap":
            # Узлы u, которые ждут соседи, посчитаны на прошлом шаге — их можно отправлять уже сейчас.
            halo.start(cur)
            kernel(u, new, *inner, *coef)
            t1 = MPI.Wtime()
            halo.wait(cur)
            t2 = MPI.Wtime()
            for rows, cols in frame:
                kernel(u, new, rows, cols, *coef)
            set_boundary(new, x_aux, y_aux, t[m + 1], **sides)
            phases["compute"] += (t1 - t0) + (MPI.Wtime() - t2)
            phases["wait"] += t2 - t1
        else:
            kernel(u, new, *full, *coef)
            set_boundary(new, x_aux, y_aux, t[m + 1], **sides)
            t1 = MPI.Wtime()
            if stage == "persistent":
                halo.start(1 - cur)
                halo.wait(1 - cur)
            elif stage == "shift":
                halo.shift(1 - cur)
            else:
                halo.chain(1 - cur)
            phases["compute"] += t1 - t0
            phases["exchange"] += MPI.Wtime() - t1
        cur = 1 - cur
    final = layers[cur][own].copy()
    halo.free()
    return gather(comm, final, dims, len(x), len(y))


def gather(comm, block, dims, n_x, n_y):
    rank, size = comm.Get_rank(), comm.Get_size()
    bounds = []
    for r in range(size):
        c = list(comm.Get_coords(r)) + [0]
        bx, by = _bounds(c[0], dims[0], n_x), _bounds(c[1], dims[1], n_y)
        bounds.append((bx[0], bx[1], by[0], by[1]))
    counts = np.array([(b[1] - b[0]) * (b[3] - b[2]) for b in bounds])
    displs = np.concatenate(([0], np.cumsum(counts)[:-1]))
    buf = np.empty(counts.sum()) if rank == 0 else None
    comm.Gatherv(block.reshape(-1), [buf, counts, displs, MPI.DOUBLE], root=0)
    if rank != 0:
        return None
    u = np.empty((n_x, n_y))
    for (x0, x1, y0, y1), d, c in zip(bounds, displs, counts):
        u[x0:x1, y0:y1] = buf[d:d + c].reshape(x1 - x0, y1 - y0)  # fmt: skip
    return u


def make_cart(comm, ndims):
    dims = MPI.Compute_dims(comm.Get_size(), ndims)
    return comm.Create_cart(dims=dims, periods=[False] * ndims, reorder=True)


def main():
    parser = argparse.ArgumentParser(
        description="Явная схема 2D: стадии оптимизации (лекция 14)"
    )
    parser.add_argument("--stage", choices=STAGES, default="overlap")
    parser.add_argument("--dims", type=int, choices=(1, 2), default=1)
    parser.add_argument("--N", type=int, default=200)
    parser.add_argument("--M", type=int, default=4000)
    parser.add_argument(
        "--tau", type=float, default=1e-3, help="шаг по времени; T = tau * M"
    )
    parser.add_argument(
        "--profile", help="каталог для профилей cProfile (по файлу на процесс)"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    world = MPI.COMM_WORLD
    problem = Problem(N_x=args.N, N_y=args.N, M=args.M, T=args.tau * args.M)
    comm = make_cart(world, args.dims)
    phases: dict = {}
    profiler = cProfile.Profile() if args.profile else None
    world.Barrier()
    t0 = MPI.Wtime()
    if profiler:
        profiler.enable()
    u = solve(comm, problem, args.stage, phases)
    if profiler:
        profiler.disable()
    loop = MPI.Wtime() - t0
    if profiler:
        Path(args.profile).mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(str(Path(args.profile) / f"rank{comm.Get_rank()}.prof"))
    per_rank = comm.gather({"loop": loop, **phases}, root=0)
    dims = list(comm.Get_topo()[0])
    comm.Free()
    if u is None:
        return
    row = {
        "stage": args.stage,
        "p": world.Get_size(),
        "dims": dims,
        "N": args.N,
        "M": args.M,
        "tau": args.tau,
        "loop": max(r["loop"] for r in per_rank),
        **{k: max(r[k] for r in per_rank) for k in phases},
        "per_rank": per_rank,
        "hash": hashlib.sha1(u.tobytes()).hexdigest()[:16],
        "min": float(u.min()),
        "max": float(u.max()),
    }
    if args.json:
        print(json.dumps(row))
        return
    print(
        f"stage = {args.stage}, processes = {row['p']}, dims = {dims}, N = {args.N}, M = {args.M}"
    )
    print(
        f"time loop {row['loop']:.4f} s: compute {row['compute']:.4f}, exchange {row['exchange']:.4f}, "
        f"wait {row['wait']:.4f} (max over processes)"
    )
    print(f"u(x, y, T): min {row['min']:.6f}, max {row['max']:.6f}, hash {row['hash']}")


if __name__ == "__main__":
    main()
