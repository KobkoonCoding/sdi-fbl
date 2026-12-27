"""Recomputes the first instance of the example with SDI-FBL and FISTA with restart and compares it with the stored results.
Usage: python code/check_one.py results"""
import pathlib
import sys

import numpy as np

import methods as M
import problems as P
import run

folder = pathlib.Path(sys.argv[1])
key = run.INSTANCES[0]
for name in ("sdi_fbl", "fista_restart"):
    h = run.METHODS[name](P.make(key), run.MAX_PRODUCTS, key[0])
    stored = np.load(folder / f"{'_'.join(map(str, key))}__{name}.npz")
    minimum = P.make(key).minimum
    for gap in (1e-3, 1e-6):
        new, old = (float(p[np.nonzero(F - minimum <= gap * (F[0] - minimum))[0][0]])
                    for F, p in ((np.array(h.F), np.array(h.products)), (stored["F"], stored["products"])))
        print(f"{name}, gap {gap:.0e}: {new:.0f} products, stored {old:.0f}", "ok" if abs(new - old) <= 0.05 * old else "DIFFERENT")
