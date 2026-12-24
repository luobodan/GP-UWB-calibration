"""Faster, numerically equivalent evaluation of the authors' GP in scikit-learn.

The kernel of fit3D_MCD.py, Matern(nu=5/3) + WhiteKernel, has no closed form:
scikit-learn evaluates a Bessel function for every pair of points, and
differentiates it by finite differences. Here the Matern function comes from a
cubic Hermite table with its analytic derivative, in loops compiled by Numba,
and the inverse from LAPACK potri. The model, the data, the optimiser and its restarts
stay those of the authors. validate_fast_gp.py compares both versions. The
variable NU selects another smoothness (run_demo.py).
"""
import math
import os
from fractions import Fraction

import numpy as np
from numba import njit
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import lapack
from scipy.special import kv
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, Sum, WhiteKernel

NU = float(Fraction(os.environ.get("NU", "5/3")))
STEP = 1e-3
R_MAX = 45.0
_C = 2 ** (1 - NU) / math.gamma(NU)
_ORIGINAL_LML = GaussianProcessRegressor.log_marginal_likelihood
_ORIGINAL_PREDICT = GaussianProcessRegressor.predict


def _value(r):
    out = np.ones_like(r)
    pos = r > 0
    out[pos] = _C * r[pos] ** NU * kv(NU, r[pos])
    return out


def _slope(r):
    out = np.zeros_like(r)
    pos = r > 0
    out[pos] = -_C * r[pos] ** NU * kv(NU - 1, r[pos])
    return out


def _table(values, slopes, grid):
    coef = CubicHermiteSpline(grid, values, slopes).c
    # one extra all-zero interval for r >= R_MAX
    return np.hstack([coef, np.zeros((4, 1))]).T.copy()


_GRID = np.arange(0.0, R_MAX + STEP / 2, STEP)
_F = _table(_value(_GRID), _slope(_GRID), _GRID)


def _slope_table():
    # g(r) = -r f'(r) = dK / dlog(length_scale); g' by the Bessel recurrence
    r = _GRID
    g = -r * _slope(r)
    dg = np.zeros_like(r)
    p = r[1:]
    dg[1:] = _C * ((NU + 1) * p ** NU * kv(NU - 1, p)
                   - p ** (NU + 1) * (kv(NU - 2, p) + (NU - 1) / p * kv(NU - 1, p)))
    return _table(g, dg, r)


_G = _slope_table()


@njit(nogil=True)
def _lookup(table, r):
    k = int(min(r / STEP, len(table) - 1.0))
    t = r - k * STEP
    return ((table[k, 0] * t + table[k, 1]) * t + table[k, 2]) * t + table[k, 3]


@njit(nogil=True)
def _distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                     + (a[2] - b[2]) ** 2)


@njit(nogil=True)
def _fill_lower(cov, x, scale, diagonal, table):
    for j in range(len(x)):
        cov[j, j] = diagonal
        for i in range(j + 1, len(x)):
            cov[i, j] = _lookup(table, _distance(x[i], x[j]) * scale)


@njit(nogil=True)
def _trace(inv, alpha, x, scale, table):
    """trace((alpha alpha' - inv) dK), from the lower triangle of inv."""
    total = 0.0
    for j in range(len(x)):
        for i in range(j + 1, len(x)):
            total += ((alpha[i] * alpha[j] - inv[i, j])
                      * _lookup(table, _distance(x[i], x[j]) * scale))
    return 2 * total


@njit(nogil=True)
def _mean(points, x, alpha, scale, table):
    out = np.zeros(len(points))
    for i in range(len(points)):
        for j in range(len(x)):
            out[i] += alpha[j] * _lookup(
                table, _distance(points[i], x[j]) * scale)
    return out


def _is_ours(kernel):
    return (isinstance(kernel, Sum) and isinstance(kernel.k1, Matern)
            and isinstance(kernel.k2, WhiteKernel)
            and np.isscalar(kernel.k1.length_scale)
            and abs(kernel.k1.nu - NU) < 1e-12)


def fast_lml(self, theta=None, eval_gradient=False, clone_kernel=True):
    """Same contract as GaussianProcessRegressor.log_marginal_likelihood."""
    if theta is None or not eval_gradient or not _is_ours(self.kernel_):
        return _ORIGINAL_LML(self, theta, eval_gradient, clone_kernel)
    if not clone_kernel:
        self.kernel_.theta = theta
    length, noise = np.exp(theta)
    x, y = self.X_train_, np.asarray(self.y_train_)
    n = len(x)
    scale = math.sqrt(2 * NU) / length
    cov = np.empty((n, n), order="F")
    _fill_lower(cov, x, scale, 1.0 + noise + self.alpha, _F)
    low, info = lapack.dpotrf(cov, lower=1, overwrite_a=1, clean=0)
    if info != 0:
        return -np.inf, np.zeros_like(theta)
    alpha, _ = lapack.dpotrs(low, y, lower=1)
    alpha = alpha.ravel()
    lml = (-0.5 * y @ alpha - np.log(np.diag(low)).sum()
           - 0.5 * n * math.log(2 * math.pi))
    inv, _ = lapack.dpotri(low, lower=1, overwrite_c=1)
    trace = _trace(inv, alpha, x, scale, _G)
    grad = 0.5 * np.array([trace, noise * (alpha @ alpha - np.trace(inv))])
    return lml, grad


def fast_predict(self, X, return_std=False, return_cov=False):
    """Exact GP mean. The standard deviation is NOT computed: NaN."""
    if return_cov or not _is_ours(self.kernel_):
        return _ORIGINAL_PREDICT(self, X, return_std, return_cov)
    scale = math.sqrt(2 * NU) / self.kernel_.k1.length_scale
    mean = _mean(np.ascontiguousarray(X), self.X_train_, self.alpha_.ravel(),
                 scale, _F)
    mean = self._y_train_std * mean + self._y_train_mean
    if return_std:
        return mean, np.full(len(mean), np.nan)
    return mean


def install():
    """Use the fast versions in this process and its children."""
    GaussianProcessRegressor.log_marginal_likelihood = fast_lml
    GaussianProcessRegressor.predict = fast_predict
