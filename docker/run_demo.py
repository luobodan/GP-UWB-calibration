"""Run the authors' two calibration scripts and compare the anchor positions
with Table I of the paper.

Environment:
  ANCHORS  for example "1" (default of the image) or "1 8"; "all" for all ten
           (about 2.3 h, compared with Table I). With "all" the two scripts
           run unmodified.
  NU       smoothness of the Matern kernel, default 5/3 as in the code; the
           paper says 3/2
  TAGS     "both" (default, as in the code) or "0": samples of one tag only
  SEED (default 0), WORKERS (default 2), OUT_DIR (default /out)
  EXACT=1  plain scikit-learn (many hours) instead of fast_gp.py
"""
import functools
import json
import multiprocessing
import os
import runpy
import shutil
import sys
import tempfile
import time

import joblib
import numpy as np
import pandas as pd

import fast_gp

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "Calibration")
FIT_DIR = "/home/lbd/slam/Lio/ntu/makern35/2/down_sample2/0926_2239_log10/7_3/"
DRAW_DIR = "/home/lbd/slam/Lio/ntu/makern35/2/"

# Anchor positions published by the dataset's authors, already shifted by
# (100, -100, -20): https://github.com/mcdviral/mcdviral.github.io/issues/11
TRUTH = np.array([
    [44.040199, 106.505188, 10.962217], [153.265209, 24.708542, 7.865494],
    [232.937271, -54.575962, 6.645304], [331.095978, -174.674271, -0.108408],
    [197.289055, -206.648407, -4.981771], [42.926933, -218.516457, -4.237675],
    [-16.521507, -170.543579, -1.922739], [-52.360474, -35.497032, 9.670841],
    [43.401745, -57.242390, 1.805058], [87.227119, -25.922913, 2.747515]])
ALL = list(range(10))
PAPER = np.array([3.77, 0.94, 3.64, 4.91, 1.38, 2.02, 1.31, 1.32, 1.02])

# Pass criterion, fixed before the first run
MAX_MEAN, MAX_ONE, MARGIN, MIN_CLOSE = 3.0, 7.5, 1.5, 7


def write_slam_file():
    """fit3D_MCD.py reads a SLAM trajectory that is not in the archive.

    It is used for printed diagnostics only, never by the fit. STAND-IN: the
    tag positions of ntu_day_01, plus one later row so the time-matching loop
    ends through the branch that works.
    """
    data = pd.read_csv("MCDUWB/train/ntu_day_01_packed.csv")
    rows = np.zeros((len(data) + 1, 8))
    rows[:-1, 0] = data["# t"]
    rows[:-1, 1:4] = data[["pt0x", "pt0y", "pt0z"]]
    rows[-1] = rows[-2]
    rows[-1, 0] += 10
    rows[:, 4] = 1
    folder = "MCDUWB/slam/FLO-STD/ntu_01_day/en_loop"
    os.makedirs(folder, exist_ok=True)
    np.savetxt(os.path.join(folder, "result.csv"), rows, fmt="%.6f")


def with_options(script, anchors, nu, tags):
    """Name of the script to run: the authors' file, or an edited copy."""
    edits = []
    if anchors != ALL:
        edits += [("process_list = [0,1,2,3,4,5,6,7,8,9]",
                   "process_list = %s" % anchors),
                  ("draw_list = [1,2,3,4,5,6,7,8,9]",
                   "draw_list = %s" % [i for i in anchors if i > 0])]
    if nu != "5/3":
        edits.append(("nu=5/3)", "nu=%s)" % nu))
    if tags == "0":
        edits += [("np.concatenate((filtered_X0, filtered_X1), axis=0)",
                   "filtered_X0"),
                  ("np.concatenate((filtered_dis0, filtered_dis1), axis=0)",
                   "filtered_dis0")]
    with open(script, encoding="utf-8") as f:
        text = f.read()
    new = text
    for old, value in edits:
        new = new.replace(old, value)
    if new == text:
        return script
    with open("edited_" + script, "w", encoding="utf-8") as f:
        f.write(new)
    return "edited_" + script


def main():
    choice = os.environ.get("ANCHORS", "all")
    anchors = ALL if choice == "all" else [int(i) for i in choice.split()]
    found = [i for i in anchors if i > 0]  # A0 is not in the search script
    nu = os.environ.get("NU", "5/3")
    tags = os.environ.get("TAGS", "both")
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
    seed = int(os.environ.get("SEED", "0"))
    workers = int(os.environ.get("WORKERS", "2"))
    os.makedirs(out, exist_ok=True)
    os.chdir(CODE)
    write_slam_file()
    os.cpu_count = lambda: workers  # size of the authors' process pool
    if os.environ.get("EXACT") != "1":
        fast_gp.install()
    if anchors != ALL:
        # one new process per anchor: the samples depend only on the seed
        multiprocessing.Pool = functools.partial(multiprocessing.Pool,
                                                 maxtasksperchild=1)
    np.random.seed(seed)

    start = time.time()
    script = with_options("fit3D_MCD.py", anchors, nu, tags)
    print("[demo] %s, anchors %s, nu %s, tags %s, seed %d" % (
        script, anchors, nu, tags, seed), flush=True)
    runpy.run_path(script, run_name="__main__")
    fit_min = (time.time() - start) / 60
    for i in anchors:
        name = "pipeline_model3D_sqrtinv_%d.pkl" % i
        shutil.copy(FIT_DIR + name, out)
        model = joblib.load(FIT_DIR + name).named_steps["regressor"]
        print("[demo] A%d: %d samples, %s, LML %.1f" % (
            i, len(model.X_train_), model.kernel_,
            model.log_marginal_likelihood_value_))
        # the two scripts disagree about the folder and the file name
        link = DRAW_DIR + "pipeline_model3D_sqrtinv%d.pkl" % i
        if not os.path.lexists(link):
            os.symlink(FIT_DIR + name, link)

    start = time.time()
    script = with_options("draw3D_arround_MCD.py", anchors, nu, tags)
    print("[demo]", script, flush=True)
    result = runpy.run_path(script, run_name="__main__")
    draw_min = (time.time() - start) / 60
    for i in found:
        shutil.copy(DRAW_DIR + "samplesqrt0911_init_%d.png" % i, out)
    estimate = np.array(result["aveg_list"])  # mean of the 10 best samples
    diff = estimate - TRUTH[found]
    paper = PAPER[[i - 1 for i in found]]
    error = np.linalg.norm(diff, axis=1)
    flat = np.linalg.norm(diff[:, :2], axis=1)

    print("[demo] anchor  estimate (x y z)            3D err  XY err  paper")
    for k, i in enumerate(found):
        print("[demo] A%d  %9.2f %9.2f %7.2f  %8.2f %7.2f %6.2f" % (
            i, *estimate[k], error[k], flat[k], paper[k]))
    close = int((error <= paper + MARGIN).sum())
    print("[demo] fit %.1f min, search %.1f min" % (fit_min, draw_min))
    if anchors == ALL:
        ok = (error.mean() <= MAX_MEAN and error.max() <= MAX_ONE
              and close >= MIN_CLOSE)
        print("[demo] mean of A1-A9: %.2f m (paper: 2.26 m from the nine "
              "values, printed as 2.031)" % error.mean())
        print("[demo] RESULT: %s (mean %.2f m <= %.1f, max %.2f m <= %.1f, "
              "%d/9 within paper + %.1f m, need %d)" % (
                  "PASS" if ok else "FAIL", error.mean(), MAX_MEAN,
                  error.max(), MAX_ONE, close, MARGIN, MIN_CLOSE))
    else:
        ok = close == len(found)
        print("[demo] SHORT RUN %s: %d of %d anchors within paper + %.1f m. "
              "This does not test Table I: use ANCHORS=all" % (
                  "OK" if ok else "NOT OK", close, len(found), MARGIN))
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump({"anchors": found, "nu": nu, "tags": tags, "seed": seed,
                   "estimate": estimate.tolist(), "error": error.tolist(),
                   "xy_error": flat.tolist(), "fit_min": fit_min,
                   "search_min": draw_min, "pass": bool(ok)}, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
