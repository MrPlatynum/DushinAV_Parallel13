#!/usr/bin/env python3
"""
Один обмен соседними строками после Barrier: когда каждый процесс его заканчивает. «Цепочка» из лекции 10
(сначала Sendrecv с левым, потом с правым) против сдвига из лекции 14 (все вправо, затем все влево).

Запуск: mpiexec -n 8 python src/chain_demo.py [--size 201] [--repeats 300] [--json]
"""

import argparse
import json

import numpy as np
from mpi4py import MPI


def chain(comm, send, recv, left, right):
    if left != MPI.PROC_NULL:
        comm.Sendrecv(
            send[0], dest=left, sendtag=0, recvbuf=recv[0], source=left, recvtag=0
        )
    if right != MPI.PROC_NULL:
        comm.Sendrecv(
            send[1], dest=right, sendtag=0, recvbuf=recv[1], source=right, recvtag=0
        )


def shift(comm, send, recv, left, right):
    comm.Sendrecv(
        send[1], dest=right, sendtag=1, recvbuf=recv[0], source=left, recvtag=1
    )
    comm.Sendrecv(
        send[0], dest=left, sendtag=2, recvbuf=recv[1], source=right, recvtag=2
    )


def main():
    parser = argparse.ArgumentParser(
        description="Цепочка Sendrecv против сдвига (лекция 14)"
    )
    parser.add_argument(
        "--size", type=int, default=201, help="длина пересылаемой строки"
    )
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD.Create_cart(dims=[MPI.COMM_WORLD.Get_size()], periods=[False])
    left, right = comm.Shift(direction=0, disp=1)
    send = [np.full(args.size, comm.Get_rank(), dtype=float) for _ in range(2)]
    recv = [np.empty(args.size) for _ in range(2)]
    result = {}
    for name, exchange in (("chain", chain), ("shift", shift)):
        times = []
        for k in range(args.repeats + 20):
            comm.Barrier()
            t0 = MPI.Wtime()
            exchange(comm, send, recv, left, right)
            if k >= 20:
                times.append(MPI.Wtime() - t0)
        result[name] = comm.gather(float(np.median(times)) * 1e6, root=0)
    comm.Free()
    if MPI.COMM_WORLD.Get_rank() != 0:
        return
    if args.json:
        print(json.dumps({"p": MPI.COMM_WORLD.Get_size(), "size": args.size, **result}))
        return
    for name, values in result.items():
        print(
            f"{name:5s} finish time per rank, us: "
            + " ".join(f"{v:.1f}" for v in values)
        )


if __name__ == "__main__":
    main()
