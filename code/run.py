"""Runs all methods on all problems. Usage: python run.py <processes> <output folder>

One file <instance>__<method>.npz per run: products, values of F, step sizes, number of values of f, last iterate and its quality
(distance to the solution, test accuracy in percent or PSNR in dB). reference.json: min F of every instance with a bound for its error.
Set OMP_NUM_THREADS=1 (and OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1) before the start.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import pathlib
import platform
import sys

import numpy as np

import methods as M
import problems as P

SEED = 200
MAX_PRODUCTS = 10000
REFERENCE_PRODUCTS = {"deblur": 20000, "exp": 40000}
GAMMA0 = {"l2": 0.1, "l2hard": 0.1, "exp": 0.001, "deblur": 1.0}  # first step size of the method of Lu and Mei
METHODS = {
    "sdi_fbl": lambda p, B, c: M.sdi_fbl(p, B),
    "without_second_term": lambda p, B, c: M.sdi_fbl(p, B, terms="first"),
    "without_first_term": lambda p, B, c: M.sdi_fbl(p, B, terms="second"),
    "fista_restart": lambda p, B, c: M.fista_restart(p, B),
    "adapgm": lambda p, B, c: M.adapgm(p, B),
    "lu_mei": lambda p, B, c: M.lu_mei(p, B, GAMMA0[c]),
    "method3": lambda p, B, c: M.method3(p, B),
}
INSTANCES = ([("l2", SEED + s) for s in range(10)] + [("l2hard", SEED + s) for s in range(10)]
             + [("exp", name, k, SEED) for name in P.DATA_SETS for k in range(10)] + [("deblur", name) for name in P.IMAGES])


def quality(p: P.Problem, x: np.ndarray) -> float:
    if hasattr(p, "solution"):
        return float(np.linalg.norm(x - p.solution))
    return p.psnr(x) if hasattr(p, "psnr") else p.test_accuracy(x)


def solve(job: tuple) -> str:
    key, name, max_products, out = job
    p = P.make(key)
    h = METHODS[name](p, max_products, key[0])
    tag = "_".join(map(str, key))
    np.savez_compressed(out / f"{tag}__{name}.npz", products=h.products, F=h.F, step=h.step, values=p.values, x=np.float32(h.x), quality=quality(p, h.x))
    return f"{tag} {name}: {len(h.F) - 1} iterations, {h.products[-1]} products, {p.values} values of f, F = {h.F[-1]:.12g}"


def reference(key: tuple) -> dict:
    """min F: known for the example, otherwise the smallest value of two long runs, with the duality gap at that point."""
    p = P.make(key)
    if hasattr(p, "minimum"):
        return dict(instance=list(key), minimum=p.minimum, error=0.0, quality=0.0)
    best = None
    for beta_bar in (0.01, 1.0):
        x = M.sdi_fbl(p, p.products + REFERENCE_PRODUCTS[key[0]], beta_bar=beta_bar).x
        for v in (x, p.polish(x)) if hasattr(p, "polish") else (x,):
            F = p.F(v, p.A(v))
            if best is None or F < best[0]:
                best = (F, v)
    start = p.psnr(p.x0) if hasattr(p, "psnr") else None
    return dict(instance=list(key), minimum=best[0], error=p.duality_gap(best[1]), quality=quality(p, best[1]), start=start)


def main() -> None:
    processes, out = int(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with cf.ProcessPoolExecutor(processes) as pool:
        for line in pool.map(solve, [(key, name, MAX_PRODUCTS, out) for key in INSTANCES for name in METHODS]):
            print(line, flush=True)
        references = list(pool.map(reference, INSTANCES))
    (out / "reference.json").write_text(json.dumps(references, indent=1))
    (out / "machine.json").write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, system=platform.platform()), indent=1))


if __name__ == "__main__":
    main()
