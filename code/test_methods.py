"""Tests. Usage: cd code && python -m pytest -q test_methods.py"""
import numpy as np
import pytest

import methods as M
import problems as P
import run

EXAMPLE, FOLD = ("l2", 300), ("exp", "wdbc", 0, 300)


class Quadratic(P.Problem):
    """f(x) = ||Ax - b||^2/2 and g = 0."""

    def __init__(self, n: int = 30) -> None:
        super().__init__()
        rng = np.random.default_rng(0)
        U, _ = np.linalg.qr(rng.standard_normal((n, n)))
        self.lam, self.x0, self.b, self.B = 0.0, np.zeros(n), rng.standard_normal(n), U * np.linspace(1, 10, n) @ U.T
        self._A, self._At, self.dphi = (lambda x: self.B @ x), (lambda w: self.B.T @ w), (lambda y: y - self.b)

    def _phi(self, y):
        return 0.5 * float((y - self.b) @ (y - self.b))

    def bregman(self, Au, h):
        return 0.5 * float(h @ h)


def conjugate_gradients(p: Quadratic, steps: int) -> list[float]:
    Q, c, x = p.B.T @ p.B, p.B.T @ p.b, p.x0.copy()
    r = c - Q @ x
    d, values = r.copy(), [p._phi(p.B @ x)]
    for _ in range(steps):
        a = r @ r / (d @ Q @ d)
        x, r_new = x + a * d, r - a * (Q @ d)
        d, r = r_new + r_new @ r_new / (r @ r) * d, r_new
        values.append(p._phi(p.B @ x))
    return values


@pytest.mark.parametrize("beta_bar", [1.0, 0.1, 0.01])
def test_conjugate_gradients_for_quadratic_functions(beta_bar):
    p, points = Quadratic(), []
    grad = p.grad
    p.grad = lambda Ax: (points.append(p._phi(Ax)), grad(Ax))[1]
    M.sdi_fbl(p, 45, beta_bar=beta_bar)
    exact = conjugate_gradients(p, 15)
    assert np.allclose(points[:15], exact[:15], atol=1e-7 * exact[0], rtol=0)


@pytest.mark.parametrize("key", [EXAMPLE, FOLD])
def test_bregman_distance(key):
    p, rng = P.make(key), np.random.default_rng(1)
    u, v = rng.normal(size=p.x0.shape), rng.normal(size=p.x0.shape)
    Au, Av = p._A(u), p._A(v)
    assert np.isclose(p.bregman(Au, Av - Au), p._phi(Av) - p._phi(Au) - p._At(p.dphi(Au)) @ (v - u), rtol=1e-10)


@pytest.mark.parametrize("key", [EXAMPLE, FOLD])
def test_values_do_not_increase(key):
    F = np.array(M.sdi_fbl(P.make(key), 600).F)
    assert np.all(np.diff(F) <= 1e-12 * F[0])


def test_inertial_parameters_minimize_the_model():
    rng = np.random.default_rng(2)
    B = rng.normal(size=(2, 2))
    H, s = B @ B.T, rng.normal(size=2)
    theta, mu = M.inertial_parameters(s[0], s[1], H[0, 0], H[0, 1], H[1, 1])
    assert np.allclose(H @ np.array([1 + theta, mu]) + s, 0)


def test_scaling_of_the_objective():
    a, p = M.sdi_fbl(P.make(EXAMPLE), 200), P.make(EXAMPLE)
    phi, dphi, bregman, c = p._phi, p.dphi, p.bregman, 2.0 ** 10
    p.lam *= c
    p._phi, p.dphi, p.bregman = (lambda y: c * phi(y)), (lambda y: c * dphi(y)), (lambda A, h: c * bregman(A, h))
    assert np.allclose(np.array(M.sdi_fbl(p, 200).F) / c, a.F, rtol=1e-8)


@pytest.mark.parametrize("name", list(run.METHODS))
def test_all_methods_decrease_the_gap(name):
    p = P.make(EXAMPLE)
    h = run.METHODS[name](p, 600, "l2")
    assert min(h.F) - p.minimum < 0.1 * (h.F[0] - p.minimum)
    assert min(h.F) >= p.minimum - 1e-9 * h.F[0]


def test_duality_gap_bounds_the_error():
    p = P.make(EXAMPLE)
    x = M.sdi_fbl(p, 300).x
    assert p.duality_gap(x) >= p.F(x, p._A(x)) - p.minimum - 1e-9
