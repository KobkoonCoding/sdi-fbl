"""Computing times, and SDI-FBL with the fixed step alpha_n = 1, on instances that are not in the paper.

Instances: ten further random instances of each size of the example, another split of the classification data, and six parts of two photographs
of scikit-image. Usage: python code/further.py <processes> <output file> [number of instances]
For every run: products and seconds until the relative gaps 1e-3 and 1e-6 are reached. The seconds are the smallest of five runs and do not contain
the time for the storage of the results."""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time

import numpy as np

import methods as M
import problems as P
import run

PARTS = {"camera": [(0, 0), (0, 288), (288, 0), (288, 288)], "coins": [(0, 0), (79, 160)]}
INSTANCES = ([("l2", s) for s in range(110, 120)] + [("l2hard", s) for s in range(110, 120)] + [("exp", d, k, 101) for d in P.DATA_SETS for k in range(10)]
             + [("deblur", name, i) for name in PARTS for i in range(len(PARTS[name]))])
MAX_PRODUCTS = {"l2": 10000, "l2hard": 10000, "exp": 10000, "deblur": 3000}
GAPS = (1e-3, 1e-6)


def fixed_step(p: P.Problem, max_products: int) -> M.History:
    """SDI-FBL with alpha_n = 1 for all n and first trial step size 1."""
    original, M.first_step = M.first_step, lambda *_: 1.0
    try:
        return M.sdi_fbl(p, max_products, beta_bar=1.0, spread=1.0)
    finally:
        M.first_step = original


def make(key: tuple) -> P.Problem:
    if key[0] != "deblur":
        return P.make(key)
    from skimage import data
    r, c = PARTS[key[1]][key[2]]
    return P.Deblur(getattr(data, key[1])()[r:r + 224, c:c + 224].astype(float) / 255)


def minimum(key: tuple) -> float:
    p = make(key)
    if hasattr(p, "minimum"):
        return p.minimum
    x = M.sdi_fbl(p, run.REFERENCE_PRODUCTS[key[0]]).x
    return min(p.F(v, p.A(v)) for v in ((x, p.polish(x)) if hasattr(p, "polish") else (x,)))


class Timed(M.History):
    """The clock is stopped while a result is stored."""

    def __init__(self, *args):
        super().__init__(*args)
        self.seconds, self.used, self.start = [], 0.0, time.perf_counter()

    def push(self, F, x):
        self.used += time.perf_counter() - self.start
        self.seconds.append(self.used)
        done = super().push(F, x)
        self.start = time.perf_counter()
        return done


def job(key: tuple) -> list[dict]:
    low, rows = minimum(key), []
    M.History = Timed
    methods = {m: f for m, f in run.METHODS.items()} | {"fixed_step": lambda p, B, c: fixed_step(p, B)}
    for name, method in methods.items():
        seconds = np.full(len(GAPS), np.inf)
        for _ in range(5):
            h = method(make(key), MAX_PRODUCTS[key[0]], key[0])
            F = np.array(h.F)
            hit = [np.nonzero(F - low <= g * (F[0] - low))[0] for g in GAPS]
            seconds = np.minimum(seconds, [h.seconds[i[0]] if len(i) else np.inf for i in hit])
        rows.append(dict(instance=list(key), method=name, products=[h.products[i[0]] if len(i) else None for i in hit],
                         seconds=[float(s) if np.isfinite(s) else None for s in seconds]))
    return rows


def main() -> None:
    keys = INSTANCES[:int(sys.argv[3])] if len(sys.argv) > 3 else INSTANCES
    with cf.ProcessPoolExecutor(int(sys.argv[1])) as pool:
        rows = [r for part in pool.map(job, keys) for r in part]
    with open(sys.argv[2], "w") as fh:
        json.dump(rows, fh, indent=0)


if __name__ == "__main__":
    main()
