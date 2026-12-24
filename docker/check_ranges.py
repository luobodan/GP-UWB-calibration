"""Are the ranges in the CSV files equal to a distance to one fixed point?

usage: python check_ranges.py [folder with *_packed.csv]

For each anchor, one point is fitted to the ranges alone (robust least
squares, no use of the published anchor positions), and the residuals
|range - distance to that point| are printed. "on 1 mm grid" is the share of
ranges with a whole number of millimetres.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(os.path.dirname(HERE), "Calibration/MCDUWB/train")


def fit_point(points, ranges):
    """Point with the smallest robust range error, from several heights."""
    start = points[np.argmin(ranges)]
    fits = [least_squares(
        lambda a: np.linalg.norm(points - a, axis=1) - ranges,
        start + [0, 0, dz], loss="cauchy", f_scale=0.1) for dz in (-5, 1, 5)]
    return min(fits, key=lambda f: f.cost).x


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    data = pd.concat([pd.read_csv(f) for f in files])
    print("%d files, %d rows" % (len(files), len(data)))
    print("anchor  ranges   median |res|  95th perc. |res|  on 1 mm grid   "
          "fitted point (x y z)")
    for i in range(10):
        points, ranges = [], []
        for tag in (0, 1):
            dist = data["dis_%d_%d" % (tag, i)].to_numpy()
            used = dist > 0
            points.append(data[["pt%d%s" % (tag, c) for c in "xyz"]]
                          .to_numpy()[used])
            ranges.append(dist[used])
        points, ranges = np.concatenate(points), np.concatenate(ranges)
        anchor = fit_point(points, ranges)
        res = np.abs(np.linalg.norm(points - anchor, axis=1) - ranges)
        grid = np.abs(ranges * 1000 - np.round(ranges * 1000)) < 0.02
        print("A%d     %7d  %9.4f m   %10.4f m     %9.1f %%   " % (
            i, len(ranges), np.median(res), np.percentile(res, 95),
            100 * grid.mean()), anchor.round(2), flush=True)


if __name__ == "__main__":
    main()
