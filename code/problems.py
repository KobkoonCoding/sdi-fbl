"""Test problems min F = f + g with f(x) = phi(Ax) and g(x) = lam ||x||_1.

The gradient of f is Lipschitz continuous on bounded sets, but not globally.
Every problem counts the products with A and with its adjoint (`products`) and the values of f (`values`).

L2Example  f(x) = 1/4 ||Ax - b||_4^4 in l^2 with A = I - gamma S, S the right shift; the solution is known
Deblur     f(c) = 1/(4 s^2) ||K W'c - b||_4^4 with a periodic Gaussian blur K, the cosine transform W and a quantized image b
ExpLoss    f(x) = sum_l exp(-t_l (Hx)_l), H = outputs of random hidden nodes, t = labels
"""
from __future__ import annotations

import csv
import functools
import pathlib

import numpy as np
from scipy.fft import dctn, idctn, irfft2, rfft2

DATA = pathlib.Path(__file__).parent / "data"
IMAGES = ("test_0001_label0", "test_0003_label0", "test_0009_label0", "test_0019_label0",
          "test_0000_label1", "test_0002_label1", "test_0004_label1", "test_0005_label1")
DATA_SETS = ("wdbc", "diabetes", "ilpd")
SIZES = {"l2": dict(m=60, gamma=0.9, length=400), "l2hard": dict(m=100, gamma=0.97, length=700)}


class Problem:
    """Subclasses define _A, _At, _phi, dphi, phi_conj and bregman, and the attributes lam and x0."""

    lam: float
    x0: np.ndarray

    def __init__(self) -> None:
        self.products = 0
        self.values = 0

    def A(self, x: np.ndarray) -> np.ndarray:
        self.products += 1
        return self._A(x)

    def grad(self, Ax: np.ndarray) -> np.ndarray:
        """Gradient of f at x, computed from Ax with one product."""
        self.products += 1
        return self._At(self.dphi(Ax))

    def phi(self, y: np.ndarray) -> float:
        self.values += 1
        return self._phi(y)

    def g(self, x: np.ndarray) -> float:
        return self.lam * float(np.abs(x).sum())

    def prox(self, v: np.ndarray, step: float) -> np.ndarray:
        return np.sign(v) * np.maximum(np.abs(v) - step * self.lam, 0.0)

    def F(self, x: np.ndarray, Ax: np.ndarray) -> float:
        return self.phi(Ax) + self.g(x)

    def duality_gap(self, x: np.ndarray) -> float:
        """F(x) minus the dual value at the scaled residual, an upper bound for F(x) - min F."""
        Ax = self._A(x)
        w = self.dphi(Ax)
        top = float(np.abs(self._At(w)).max())
        w = w * min(1.0, self.lam / top) if top > 0 else w
        return self._phi(Ax) + self.g(x) + self.phi_conj(w)


class Quartic(Problem):
    """phi(y) = 1/(4 s^2) sum_i (y_i - b_i)^4."""

    b: np.ndarray
    s: float

    def _phi(self, y: np.ndarray) -> float:
        r2 = (y - self.b) ** 2
        return float((r2 * r2).sum()) / (4 * self.s ** 2)

    def dphi(self, y: np.ndarray) -> np.ndarray:
        r = y - self.b
        return r * r * r / self.s ** 2

    def phi_conj(self, w: np.ndarray) -> float:
        return float(self.b.ravel() @ w.ravel()) + 0.75 * self.s ** (2 / 3) * float((np.abs(w) ** (4 / 3)).sum())

    def bregman(self, Au: np.ndarray, h: np.ndarray) -> float:
        """D_f(v, u) for Av = Au + h, summed without cancellation."""
        r = Au - self.b
        a = r + r
        a += h
        a *= a
        r *= r
        a += r
        a += r
        return float(np.vdot(np.multiply(h, h, out=r), a)) / (4 * self.s ** 2)


class L2Example(Quartic):
    """The solution x* is positive on the first m entries and 0 elsewhere. The array of the given length holds the iterates."""

    def __init__(self, seed: int, m: int, gamma: float, length: int, lam: float = 0.1) -> None:
        super().__init__()
        rng = np.random.default_rng([2026, seed])
        self.gamma, self.lam, self.s = gamma, lam, 1.0
        solution = np.zeros(length)
        solution[:m] = 5.0 * (0.2 + rng.random(m))
        i = np.arange(1, m + 1)
        w = np.zeros(length)
        w[:m] = -lam * (1 - gamma ** (m + 1 - i)) / (1 - gamma)
        self.b = self._A(solution) - np.cbrt(w)
        self.solution, self.x0 = solution, np.zeros(length)
        self.minimum = 0.25 * float((np.abs(w) ** (4 / 3)).sum()) + lam * float(np.abs(solution).sum())

    def _A(self, x: np.ndarray) -> np.ndarray:
        y = x.copy()
        y[1:] -= self.gamma * x[:-1]
        return y

    def _At(self, w: np.ndarray) -> np.ndarray:
        y = w.copy()
        y[:-1] -= self.gamma * w[1:]
        return y


class Deblur(Quartic):
    """image: grey values in [0, 1]. The data are the blurred image, rounded to multiples of 1/16."""

    def __init__(self, image: np.ndarray, lam: float = 3e-3, levels: int = 16, size: int = 9, sd: float = 4.0) -> None:
        super().__init__()
        self.image, self.shape, self.lam, self.s = image, image.shape, lam, 0.5 / levels
        r = np.arange(size) - size // 2
        k = np.exp(-(r ** 2) / (2 * sd ** 2))
        k = np.outer(k, k)
        pad = np.zeros(self.shape)
        pad[:size, :size] = k / k.sum()
        self.K = rfft2(np.roll(pad, (-(size // 2), -(size // 2)), (0, 1)))
        self.b = np.round(self._blur(image, self.K) * levels) / levels
        self.x0 = dctn(self.b, norm="ortho")

    def _blur(self, u: np.ndarray, K: np.ndarray) -> np.ndarray:
        return irfft2(K * rfft2(u), s=self.shape)

    def _A(self, c: np.ndarray) -> np.ndarray:
        return self._blur(idctn(c, norm="ortho"), self.K)

    def _At(self, w: np.ndarray) -> np.ndarray:
        return dctn(self._blur(w, np.conj(self.K)), norm="ortho")

    def psnr(self, c: np.ndarray) -> float:
        return -10 * float(np.log10(np.mean((idctn(c, norm="ortho") - self.image) ** 2)))


class ExpLoss(Problem):
    """X: samples in rows, t: labels in {-1, 1}. Hidden nodes: sigmoid, weights and biases uniform on [-1, 1]."""

    def __init__(self, X: np.ndarray, t: np.ndarray, seed: int, lam: float = 3e-4, nodes: int = 30) -> None:
        super().__init__()
        rng = np.random.default_rng([3, seed])
        self.weights, self.bias = rng.uniform(-1, 1, (X.shape[1], nodes)), rng.uniform(-1, 1, nodes)
        self.M = t[:, None] * self.features(X)
        self.lam, self.x0 = lam * len(t), np.zeros(nodes)

    def features(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(X @ self.weights + self.bias)))

    def accuracy(self, x: np.ndarray, X: np.ndarray, t: np.ndarray) -> float:
        return 100 * float(np.mean(np.where(self.features(X) @ x >= 0, 1, -1) == t))

    def _A(self, x: np.ndarray) -> np.ndarray:
        return self.M @ x

    def _At(self, w: np.ndarray) -> np.ndarray:
        return self.M.T @ w

    def _phi(self, z: np.ndarray) -> float:
        return np.inf if -z.min() > 600 else float(np.exp(-z).sum())

    def dphi(self, z: np.ndarray) -> np.ndarray:
        return -np.exp(np.minimum(-z, 600.0))

    def phi_conj(self, w: np.ndarray) -> float:
        v = -w[w < 0]
        return float((v * np.log(v) - v).sum())

    def bregman(self, Au: np.ndarray, h: np.ndarray) -> float:
        """D_f(v, u) for Av = Au + h, summed without cancellation."""
        e = np.exp(np.minimum(-Au, 600.0))
        return float(np.vdot(e, np.expm1(np.minimum(-h, 600.0)) + h))

    def polish(self, x: np.ndarray, steps: int = 60) -> np.ndarray:
        """Newton steps on the support of x with fixed signs. An entry that would change its sign is set to 0."""
        value = lambda v: self._phi(self._A(v)) + self.g(v)
        x = np.where(np.abs(x) > 1e-8 * np.abs(x).max(), x, 0.0)
        if not np.any(x):
            return x
        for _ in range(steps):
            on = np.nonzero(x)[0]
            MA, e = self.M[:, on], np.exp(-self._A(x))
            grad = -MA.T @ e + self.lam * np.sign(x[on])
            d = -np.linalg.lstsq(MA.T @ (e[:, None] * MA), grad, rcond=None)[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(d * x[on] < 0, -x[on] / d, np.inf)
            largest, F0 = min(1.0, float(t.min())), value(x)
            s = largest
            while s > 1e-12:
                y = x.copy()
                y[on] += s * d
                if s == largest and largest < 1:
                    y[on[int(np.argmin(t))]] = 0.0
                if value(y) <= F0:
                    break
                s /= 2
            if s <= 1e-12 or np.linalg.norm(y - x) <= 1e-15 * np.linalg.norm(x):
                break
            x = y
        return x


# ------------------------------------------------------------------------------------------------------------- instances
@functools.lru_cache(maxsize=None)
def table(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Features (samples in rows) and labels in {-1, 1} of a data set. The label is the first column of the csv file."""
    with open(DATA / f"{name}.csv", newline="") as fh:
        rows = np.array([[float(v) for v in r] for r in csv.reader(fh)])
    return rows[:, 1:], np.where(rows[:, 0] > 0.5, 1, -1)


def fold(name: str, k: int, seed: int) -> tuple[np.ndarray, ...]:
    """Fold k of a stratified 10-fold split: training and test samples. The features are scaled to [0, 1] with the training part."""
    X, t = table(name)
    rng = np.random.default_rng([11, seed])
    part = np.empty(len(t), int)
    for c in (-1, 1):
        index = rng.permutation(np.nonzero(t == c)[0])
        part[index] = np.arange(len(index)) % 10
    train, test = part != k, part == k
    lo, hi = X[train].min(0), X[train].max(0)
    X = (X - lo) / np.where(hi > lo, hi - lo, 1)
    return X[train], t[train], X[test], t[test]


def make(key: tuple) -> Problem:
    """key = ("l2", seed), ("l2hard", seed), ("deblur", image) or ("exp", data set, fold, seed of the split)."""
    if key[0] in SIZES:
        return L2Example(key[1], **SIZES[key[0]])
    if key[0] == "deblur":
        from skimage import io
        return Deblur(io.imread(DATA / "xray" / f"{key[1]}.png", as_gray=True).astype(float) / 255)
    X_train, t_train, X_test, t_test = fold(*key[1:])
    p = ExpLoss(X_train, t_train, seed=1000 * key[3] + key[2])
    p.test_accuracy = lambda x: p.accuracy(x, X_test, t_test)
    return p
