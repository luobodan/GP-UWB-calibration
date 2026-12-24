"""Compare fast_gp.py with unmodified scikit-learn on stored training samples.

usage: python validate_fast_gp.py concatenated_X_1.npy concatenated_dis_1.npy
"""
import sys
import time

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

import fast_gp


def fit(x, y, fast, restarts):
    np.random.seed(0)
    kernel = (Matern(length_scale=0.5, length_scale_bounds=(1e-4, 1e3), nu=5 / 3)
              + WhiteKernel(noise_level=1e-1, noise_level_bounds=(1e-20, 1e3)))
    cls = GaussianProcessRegressor
    cls.log_marginal_likelihood = (fast_gp.fast_lml if fast
                                   else fast_gp._ORIGINAL_LML)
    start = time.time()
    model = cls(kernel=kernel, n_restarts_optimizer=restarts).fit(x, y)
    print("fast    " if fast else "original", model.kernel_,
          "LML %.6f" % model.log_marginal_likelihood_value_,
          "%.1f s" % (time.time() - start), flush=True)
    return model


def main():
    x = StandardScaler().fit_transform(np.load(sys.argv[1]))
    y = np.load(sys.argv[2])
    print("samples", len(y))
    fast, slow = fit(x, y, True, 10), fit(x, y, False, 10)
    for theta in ([-2.0, -4.0], [0.5, -9.0], [-6.0, -1.0], [2.0, -12.0]):
        a = fast_gp.fast_lml(slow, np.array(theta), True)
        b = fast_gp._ORIGINAL_LML(slow, np.array(theta), True)
        print("theta", theta, "LML", a[0], b[0], "grad", a[1], b[1])
    points = np.random.uniform(-3, 3, (2000, 3))
    ref = fast_gp._ORIGINAL_PREDICT(slow, points)
    print("max |mean difference|, same model: %.2e"
          % np.abs(fast_gp.fast_predict(slow, points) - ref).max())
    print("max |mean difference|, both fits:  %.2e"
          % np.abs(fast_gp.fast_predict(fast, points) - ref).max())


if __name__ == "__main__":
    main()
