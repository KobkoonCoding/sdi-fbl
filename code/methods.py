"""SDI-FBL and the compared methods for min f + g with f(x) = phi(Ax). No method knows a Lipschitz constant.

Products of A with linear combinations of known vectors are computed from stored products, for every method.
Every method returns a `History`. `max_products` bounds the number of products with A and its adjoint.

Sources of the compared methods and of their parameters
  fista_restart  Beck and Teboulle 2009; before each iteration the Lipschitz estimate is multiplied by 0.9, and each rejected trial doubles it
                 (Becker, Candes and Grant 2011, Section 5.3); restart from the current iterate when F increases (O'Donoghue and Candes 2015)
  adapgm         Latafat, Themelis, Stella and Patrinos, Algorithm 2.1; first step from the local estimate at a randomly perturbed point
  lu_mei         Lu and Mei 2023, Algorithm 1 with alpha_0 = 1
  method3        Bello Cruz and Nghia 2016, Method 3 with Linesearch 2
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ROUNDING = 1e-14     # relative slack for rounding errors in the linesearch tests
SMALLEST = 1e-15     # a linesearch stops at this step size
CANCELLATION = 1e-8  # a Bregman distance below this fraction of |f| is summed elementwise
DRIFT = 1e5          # a stored product is computed again when its rounding error may exceed this many units


@dataclass
class History:
    """Values of F and numbers of products after each iteration, and the last iterate."""

    problem: object
    max_products: int
    products: list = field(default_factory=list)
    F: list = field(default_factory=list)
    step: list = field(default_factory=list)
    x: np.ndarray | None = None

    def push(self, F: float, x: np.ndarray) -> bool:
        """Store one iterate. Returns True when the budget is used."""
        self.products.append(self.problem.products)
        self.F.append(F)
        self.x = x
        return self.problem.products >= self.max_products or not np.isfinite(F)


# ---------------------------------------------------------------------------------------------------------------- SDI-FBL
def first_step(problem, Ax: np.ndarray, grad: np.ndarray) -> float:
    """1/curvature of f on the ray x - s grad f(x), with one product.

    s is the largest power of 2 with D_f(x - s grad f(x), x) <= s ||grad f(x)||^2/2."""
    gg = float(np.vdot(grad, grad))
    if gg == 0:
        return 1.0
    Ag = problem.A(grad)
    s = 1.0
    if problem.bregman(Ax, -s * Ag) <= s * gg / 2:
        while s < 1e15 and problem.bregman(Ax, -2 * s * Ag) <= s * gg:
            s *= 2
    else:
        while s > SMALLEST and not problem.bregman(Ax, -s * Ag) <= s * gg / 2:
            s /= 2
    D = problem.bregman(Ax, -s * Ag)
    return s * s * gg / (2 * D) if D > 0 else s


def inertial_parameters(Gp: float, Gq: float, h11: float, h12: float, h22: float, terms: str = "both") -> tuple[float, float]:
    """(theta, mu) such that (1 + theta, mu) minimizes a Gp + b Gq + (a^2 h11 + 2 a b h12 + b^2 h22)/2 over (a, b).

    terms = "first": only the first inertial term (mu = 0). terms = "second": only the second one (theta = 0)."""
    if h11 <= 0:
        return 0.0, 0.0
    if terms == "second":
        return 0.0, (-(Gq + h12) / h22 if h22 > 0 else 0.0)
    det = h11 * h22 - h12 * h12
    if terms == "first" or h22 <= 0 or det <= 1e-10 * h11 * h22:
        return -Gp / h11 - 1, 0.0
    return (-Gp * h22 + Gq * h12) / det - 1, (-Gq * h11 + Gp * h12) / det


def sdi_fbl(problem, max_products: int, terms: str = "both", beta_bar: float = 0.01, sigma: float = 0.9, delta: float = 0.5, rho: float = 1 / 0.9,
            budget: float = 100.0, spread: float = 1e4, k_max: int = 6) -> History:
    """Algorithm 1 with the parameters of Section 3.3.

    budget: Lambda/||x_0 - J_0||; spread: alpha_n stays in [alpha_0/spread, spread*alpha_0]."""
    H = History(problem, max_products)
    dot = np.vdot
    x = problem.x0
    Ax = problem.A(x)
    fx, gx = problem.phi(Ax), problem.g(x)
    H.push(fx + gx, x)
    alpha = unit = u_old = None
    theta, mu, beta, n, length = 0.0, 0.0, beta_bar, 0, 0.0
    drift, drift_old = 1.0, 1.0
    while True:
        # Step 1: the inertial step, shortened by the budget and by the test of F
        u, Au, fu, gu, accepted = x, Ax, fx, gx, False
        if theta or mu:
            e, Ae = theta * p, theta * Ap
            if mu:
                e += mu * q
                Ae += mu * Aq
            size = float(dot(e, e)) ** 0.5
            tau = min(1.0, unit * max(budget - length, budget / (n + 1) ** 2) / size)
            for k in range(k_max + 1):
                v, Av = (x + e, Ax + Ae) if tau == 1.0 else (x + tau * e, Ax + tau * Ae)
                fv, gv = problem.phi(Av), problem.g(v)
                accepted = fv + gv <= fx + gx
                if accepted or tau <= 4.0 ** -k_max:
                    break
                tau /= 4
            if accepted:
                drift_new = abs(1 - beta * (1 + tau * theta) + tau * mu) * drift + tau * abs(mu) * drift_old + 1
                if drift_new > DRIFT:
                    Av, drift_new = problem.A(v), 1.0
                    fv = problem.phi(Av)
                    accepted = fv + gv <= fx + gx
            if accepted:
                u, Au, fu, gu = v, Av, fv, gv
                drift_old, drift = drift, drift_new
                length += tau * size / unit
        if not accepted:
            drift_old, drift = drift, (1 - beta) * drift + 1
        # Step 2: the forward-backward step
        grad = problem.grad(Au)
        if alpha is None:
            alpha = first_step(problem, Ax, grad) / beta_bar
            alpha_min, alpha_max = alpha / spread, spread * alpha
        J = problem.prox(u - alpha * grad, alpha)
        move = J - u
        dd = float(dot(move, move))
        if dd == 0:
            break
        unit = unit or dd ** 0.5
        AJ = problem.A(J)
        Amove = AJ - Au
        slope, gJ = float(dot(grad, move)), problem.g(J)
        m = gu - gJ - slope
        # Step 3: the linesearch
        beta = beta_bar
        while True:
            if beta == 1.0:
                p, Ap, x_new, Ax_new, g_new, convexity = move, Amove, J, AJ, gJ, 0.0
            else:
                p, Ap = beta * move, beta * Amove
                x_new, Ax_new = u + p, Au + Ap
                g_new = problem.g(x_new)
                convexity = g_new - (1 - beta) * gu - beta * gJ
            f_new = problem.phi(Ax_new)
            D = f_new - fu - beta * slope
            if not D > CANCELLATION * abs(fu):
                D = problem.bregman(Au, Ap)
            if D + convexity <= sigma * beta * m + ROUNDING * abs(fu + gu) or beta <= SMALLEST:
                break
            beta *= delta
        # Step 4: the next step and the inertial parameters
        used = alpha
        if D > 0:
            alpha = min(max(min(rho * alpha, beta * beta * dd / (2 * D * beta_bar)), alpha_min), alpha_max)
        if u_old is None or terms == "first":
            theta, mu = inertial_parameters(-beta * dd / used, 0.0, 2 * D, 0.0, 0.0, "first")
        else:
            q, Aq, y = u - u_old, Au - Au_old, grad - grad_old
            theta, mu = inertial_parameters(-beta * dd / used, -float(dot(move, q)) / used, 2 * D, beta * float(dot(y, move)), float(dot(y, q)), terms)
        u_old, Au_old, grad_old = u, Au, grad
        x, Ax, fx, gx = x_new, Ax_new, f_new, g_new
        H.step.append(beta * used)
        n += 1
        if H.push(fx + gx, x):
            break
    return H


# ------------------------------------------------------------------------------------------------------- compared methods
def fista_restart(problem, max_products: int, L0: float = 1.0, decrease: float = 0.9, increase: float = 2.0) -> History:
    H = History(problem, max_products)
    dot = np.vdot
    x = problem.x0
    Ax = problem.A(x)
    x_old, Ax_old, t, L, fresh = x, Ax, 1.0, L0, True
    fx = problem.phi(Ax)
    Fx = fx + problem.g(x)
    H.push(Fx, x)
    while True:
        L *= decrease
        t_old, t = t, 1.0 if fresh else (1 + np.sqrt(1 + 4 * t ** 2)) / 2
        w = 0.0 if fresh else (t_old - 1) / t
        if w == 0.0:
            y, Ay, fy = x, Ax, fx
        else:
            y, Ay = x + w * (x - x_old), Ax + w * (Ax - Ax_old)
            fy = problem.phi(Ay)
        gy = problem.grad(Ay)
        while True:
            x_new = problem.prox(y - gy / L, 1 / L)
            Ax_new = problem.A(x_new)
            d = x_new - y
            f_new = problem.phi(Ax_new)
            D = f_new - fy - float(dot(gy, d))
            if not D > CANCELLATION * abs(fy):
                D = problem.bregman(Ay, Ax_new - Ay)
            if D <= L / 2 * float(dot(d, d)) or L > 1 / SMALLEST:
                break
            L *= increase
        x_old, Ax_old, x, Ax, fx = x, Ax, x_new, Ax_new, f_new
        F_new = fx + problem.g(x)
        fresh, Fx = F_new > Fx, F_new
        H.step.append(1 / L)
        if H.push(Fx, x):
            return H


def adapgm(problem, max_products: int, perturbation: float = 1.0) -> History:
    H = History(problem, max_products)
    x_old = problem.x0.copy()
    Ax_old = problem.A(x_old)
    grad_old = problem.grad(Ax_old)
    H.push(problem.F(x_old, Ax_old), x_old)
    v = x_old + perturbation * np.random.default_rng([5, 0]).standard_normal(x_old.shape)
    step = float(np.linalg.norm(v - x_old) / np.linalg.norm(problem.grad(problem.A(v)) - grad_old))
    step_old = step
    x = problem.prox(x_old - step * grad_old, step)
    Ax = problem.A(x)
    while not H.push(problem.F(x, Ax), x):
        grad = problem.grad(Ax)
        dx, dg = x - x_old, grad - grad_old
        nx, inner = float(np.vdot(dx, dx)), float(np.vdot(dx, dg))
        if nx == 0:
            break
        ell, c = inner / nx, (float(np.vdot(dg, dg)) / inner if inner > 0 else 0.0)
        curvature = step * ell * (step * c - 1)
        step_new = step * min(np.sqrt(1 + step / step_old), 1 / (2 * np.sqrt(curvature)) if curvature > 0 else np.inf)
        x_old, grad_old, step_old, step = x, grad, step, step_new
        x = problem.prox(x - step * grad, step)
        Ax = problem.A(x)
        H.step.append(step)
    return H


def lu_mei(problem, max_products: int, gamma0: float, delta: float = 0.5) -> History:
    """For a merely convex function. In every trial y changes, and with it the gradient and the proximal step."""
    H = History(problem, max_products)
    x = problem.x0.copy()
    Ax = problem.A(x)
    z, Az, a0, g0 = x, Ax, 1.0, gamma0
    H.push(problem.F(x, Ax), x)
    while True:
        gamma = gamma0
        while True:
            r = gamma * a0 * a0 / g0
            a = 2 * r / (r + np.sqrt(r * r + 4 * r))
            y, Ay = (1 - a) * x + a * z, (1 - a) * Ax + a * Az
            gy = problem.grad(Ay)
            z_new = problem.prox(z - gamma / a * gy, gamma / a)
            Az_new = problem.A(z_new)
            x_new, Ax_new = (1 - a) * x + a * z_new, (1 - a) * Ax + a * Az_new
            d = x_new - y
            fy = problem.phi(Ay)
            D = problem.phi(Ax_new) - fy - float(np.vdot(gy, d))
            if 2 * gamma * (D - ROUNDING * abs(fy)) <= float(np.vdot(d, d)) or gamma < SMALLEST:
                break
            gamma *= delta
            if problem.products >= max_products:
                return H
        x, Ax, z, Az, a0, g0 = x_new, Ax_new, z_new, Az_new, a, gamma
        H.step.append(gamma)
        if H.push(problem.F(x, Ax), x):
            return H


def method3(problem, max_products: int, delta: float = 0.5) -> History:
    """Forward-backward step of length 1 and Linesearch 2 (sigma = 1/2, first trial step size 1)."""
    H = History(problem, max_products)
    x = problem.x0.copy()
    Ax = problem.A(x)
    Fx = problem.F(x, Ax)
    H.push(Fx, x)
    while True:
        grad = problem.grad(Ax)
        J = problem.prox(x - grad, 1.0)
        d = x - J
        dd = float(np.vdot(d, d))
        if dd == 0:
            break
        AJ = problem.A(J)
        Ad = Ax - AJ
        slope = problem.g(x) - problem.g(J) + float(np.vdot(grad, d))
        beta = 1.0
        while True:
            x_new, Ax_new = (J, AJ) if beta == 1.0 else (x - beta * d, Ax - beta * Ad)
            F_new = problem.F(x_new, Ax_new)
            if F_new <= Fx - beta * slope + 0.5 * beta * dd + ROUNDING * abs(Fx) or beta < SMALLEST:
                break
            beta *= delta
        x, Ax, Fx = x_new, Ax_new, F_new
        H.step.append(beta)
        if H.push(Fx, x):
            break
    return H
