---
venue: ICRA
year: 2025
repo: luobodan__GP-UWB-calibration
url: https://github.com/luobodan/GP-UWB-calibration
commit: ecf4bd4
paper: Large-Scale UWB Anchor Calibration and One-Shot Localization Using Gaussian Process
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py, docker/fast_gp.py, docker/validate_fast_gp.py, docker/check_ranges.py, docker/fetch_measured.sh
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "authors' MCDUWB.zip (51 MB, Git LFS); extra run with the measured ranges of the co-author's ULoc repository (about 80 MB)"
demo: "Fits the authors' Gaussian process to the ranges of 18 MCD-NTU sequences for each UWB anchor, searches its maximum and compares the anchor positions with Table I"
run_command: docker build -t gp-uwb-calibration . && docker run --rm -v "$PWD/out:/out" gp-uwb-calibration
result: partial
result_detail: "Table I, mean 3D error of A1-A9: 4.45 m and 3.54 m in two runs (paper 2.26 m from its nine values, printed 2.031); criterion (mean <= 3.0 m, max <= 7.5 m, 7/9 near the paper) FAILED in both; the released ranges look like computed distances, with the measured ranges of the ULoc repository 3.89 m (FAIL); Table II has no code"
fixes: "LFS archive fetched in the build; fixed /home/lbd folders created; model file names of the two scripts linked; missing SLAM file replaced by a stand-in used only for printed diagnostics; exact but faster kernel evaluation (Numba), standard deviation not computed; process pool limited to 2"
image_size: 1.11 GB
build_minutes: 3
work_minutes: 120 (plus about 7.5 h of unattended computation)
date: "2026-12-23"
---

## Summary

The repository releases the anchor calibration of the paper (Table I). Both scripts run **unmodified** on the authors' data. All nine anchors A1-A9 are located to within 10 m on a 600 x 450 m site, but the mean error is 1.6 to 2 times the paper's and the pass criterion, written before the first run, fails in both runs. The localization experiment (Table II) has no released code. Result: **partial**.

Two facts matter for reading these numbers:

1. **The ranges in `MCDUWB.zip` look like computed distances.** For each anchor, one point fitted to the ranges alone explains them with a median residual of at most 0.2 mm and a 95th percentile of 3 to 5 mm, and only 4% of the ranges are whole millimetres. The files of the same sequences in the co-author's ULoc repository have identical timestamps and signal strengths, but there every range is a whole number of millimetres, the median residuals are 0.09 to 0.24 m, and there are outliers of tens of metres. An additional run with those ranges gives 3.89 m. We do not know the reason, nor which version was used for Table I, and we draw no conclusion about the paper.
2. **The printed average of Table I is the sum of nine errors divided by ten.** 20.31 / 10 = 2.031; the mean of the nine values is 2.257 m. The same holds for the GPS row (252.6 / 10 = 25.26; the mean is 28.07).

## Repository

- `Calibration/fit3D_MCD.py`: range sampling and one GP per anchor. `Calibration/draw3D_arround_MCD.py`: search of the maximum. `Localization/` and `Trajectory Estimation/` hold empty readmes.
- https://github.com/snakehaihai/GP-UWB-calibration is a fork; its main branch is the same commit `ecf4bd4`. No other code or data there, and **none of it was used**. (The 144 MB are the LFS/history size, not extra files in the tree.)
- Issues: #1 is an invitation from Hugging Face to upload the data, not a release; #3 asks when the code will be released, unanswered.
- No licence file.

## Pass criterion (written 2026-12-23 15:15, before any run, unchanged)

Error = 3D distance to the anchor positions published by the authors of the dataset (issue #11 of `mcdviral/mcdviral.github.io`, with the offset (100, -100, -20) given there; the same values are in `snakehaihai/Uloc_Case_Study/starter/anchors_ntu_world.json`). PASS when, in each of two runs with different seeds:

1. mean error over A1-A9 <= 3.0 m;
2. largest error <= 7.5 m;
3. at least 7 of 9 anchors within the paper's value + 1.5 m (the search grid step is 1.13 m).

## Steps

1. **Data.** `MCDUWB.zip` in a plain clone is a 133-byte LFS pointer; the build downloads it (SHA-256 checked). No registration needed.
2. **Missing file.** `fit3D_MCD.py:421` reads `slam/FLO-STD/ntu_01_day/en_loop/result.csv`, not in the archive. It is used only for printed diagnostics, never by the fit. STAND-IN: the tag positions of `ntu_day_01`, with one later row, because the other exit of the time-matching loop has a typo (`return p.array(...)`, line 328, a `NameError`).
3. **Paths.** Fixed folders under `/home/lbd` are created in the image (the README asks to change `save_dir` in the fit script; the search script has its own, not mentioned there). The fit writes `pipeline_model3D_sqrtinv_1.pkl`, the search reads `pipeline_model3D_sqrtinv1.pkl` in another folder: linked.
4. **Speed.** The code uses `Matern(nu=5/3)` (the paper says Matern 3/2), which has no closed form: 22 s per likelihood evaluation with 5500 samples in scikit-learn. `docker/fast_gp.py` evaluates the same model in 3.3 s. Checks against scikit-learn:
   - likelihood equal to about 1e-8 relative or better in well-conditioned cases, and to about 1e-5 in the worst near-singular one; GP mean equal to 3e-8 or better on test points;
   - gradients agree when well conditioned. For near-zero noise they differ, because scikit-learn uses finite differences there; so the optimiser can end in a slightly different optimum. Full fit of A1 with the same seed: fast log-likelihood 8863.8 (length 21.1), original 8802.2 (length 17.8). This full comparison was made for A1 only (with the first, NumPy version of the file), not for the 5500-sample anchors.
   - The standard deviation is not computed (NaN); the anchor estimate does not use it.
5. **Plumbing test** without kernel optimisation (not a result): 14.97 m, FAIL. A first start of the full run was stopped before any result, only to compile the kernel loop.
6. **Two full runs**, seeds 0 and 1: both FAIL.
7. **Range check.** Comparison of the ranges with the geometric distances (`docker/check_ranges.py`) and with the ULoc files (commit `9e0c71f`). No description of corrected or computed ranges was found in the README files, the paper, the MCD documentation, the issues, the ULoc repositories or the archive (it holds only CSV files).
8. **Additional run on measured ranges**, seed 0, same criterion: FAIL. Decided after the range check (step 7); it does not replace the two runs above.

## Result

3D error in metres:

| Anchor | Paper, Table I | Run 1 (seed 0) | Run 2 (seed 1) | Extra: measured ranges |
| --- | --- | --- | --- | --- |
| A1 | 3.77 | 1.49 | 1.49 | 4.41 |
| A2 | 0.94 | 4.03 | 3.56 | 5.13 |
| A3 | 3.64 | 8.32 | 8.88 | 5.19 |
| A4 | 4.91 | 9.62 | 8.79 | 9.57 |
| A5 | 1.38 | 8.65 | 0.48 | 3.09 |
| A6 | 2.02 | 3.31 | 2.87 | 2.92 |
| A7 | 1.31 | 2.87 | 2.87 | 2.82 |
| A8 | 1.32 | 0.82 | 1.71 | 0.47 |
| A9 | 1.02 | 0.99 | 1.19 | 1.41 |
| **Mean** | **2.26** (printed 2.031) | **4.45** | **3.54** | **3.89** |
| Within paper + 1.5 m | - | 4/9 | 5/9 | 4/9 |

```
[demo] RESULT: FAIL (mean 4.45 m <= 3.0, max 9.62 m <= 7.5, 4/9 within paper + 1.5 m, need 7)
[demo] RESULT: FAIL (mean 3.54 m <= 3.0, max 8.88 m <= 7.5, 5/9 within paper + 1.5 m, need 7)
[demo] RESULT: FAIL (mean 3.89 m <= 3.0, max 9.57 m <= 7.5, 4/9 within paper + 1.5 m, need 7)   (measured ranges)
```

All runs are far better than the GPS row of the paper (28.07 m mean).

**Kernel and number of tags** (added while preparing the pull request). The paper says Matern 3/2 and "only one UWB tag was used"; the code has nu = 5/3 and uses the samples of both tags. 3D error in metres, seed 0, the same samples for both kernels:

| Setting | nu = 5/3 (code) | nu = 3/2 (paper) |
| --- | --- | --- |
| Released ranges, both tags: A1 / A3 / A8 | 1.74 / 10.44 / 1.59 | 2.12 / 18.60 / 1.93 |
| Measured ranges, both tags: A1 / A3 / A8 | 4.17 / 5.19 / 0.82 | 3.39 / 7.66 / 0.82 |
| Released ranges, tag 0 only, mean of A1-A9 | 5.60 | 9.19 (A3: 45.46) |
| Measured ranges, tag 0 only, mean of A1-A9 | 4.97 | 5.80 |

On the whole, neither change brings the errors nearer to Table I. One seed only. The fast evaluation with nu = 3/2 agrees with the closed form of scikit-learn (likelihood to 2e-9 relative, mean to 1e-10).

**Changes for the pull request.** The default run now checks the range files and calibrates A1 only (about 2 minutes); the full run is `-e ANCHORS=all`, with the scripts unmodified as before. For fewer anchors, another kernel (`NU`) or one tag (`TAGS=0`), an edited copy of the scripts is used. `check_ranges.py` now fits one point per anchor and does not use the published positions. The short run is not a test of Table I, and A1 is one of the easier anchors: the criterion above failed and stays as it is.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/luobodan__GP-UWB-calibration.git
cd luobodan__GP-UWB-calibration
docker build -t gp-uwb-calibration .
mkdir -p out && chmod 777 out
docker run --rm -e SEED=0 -v "$PWD/out:/out" gp-uwb-calibration     # about 2.3 h; exit code 1 = FAIL
docker run --rm gp-uwb-calibration python /work/demo/check_ranges.py         # seconds
```

Measured ranges: `sh docker/fetch_measured.sh measured`, then add `-v "$PWD/measured:/work/Calibration/MCDUWB/train:ro"` to the run.

## Limitations / notes

- Runs used `--cpus=2` and no GPU, on a shared host: times are only indicative (fit 132 min per run, 70 min with measured ranges; search 5 min; paper: 55.64 min including capture).
- Why are the errors larger than in Table I? Not confirmed. The kernel (3/2 in the paper, 5/3 in the code) and the use of one tag were tested with one seed and did not bring the errors nearer to it. Other candidates: another sampling or search setting (many alternatives are commented out in the scripts), another reference for the anchors, or the data version. The random sampling alone moves A5 from 8.65 to 0.48 m.
- It is not known whether Table I was computed with the released ranges or with the measured ones.
- `EXACT=1` (plain scikit-learn for the whole run) exists but was not run: many hours.
- Not reproduced: Table II, the CT-LIO trajectories, the GPS, OKC and CT-UWB baselines.
- The published anchors are used as truth; how they were surveyed is not documented in the issue.

## Reviewer note (2026-12-23)

- **The released ranges, checked without the published anchor positions.** A robust fit of one point per anchor to the ranges alone (all 18 training sequences, 140985 rows) leaves a median residual of 0.0000 m and a 95th percentile of 3 to 5 mm for all ten anchors. The files of `brytsknguyen/uloc` have the same time stamps, the same signal strengths and almost the same pattern of missing values, but median residuals of 0.11 to 0.26 m and 95th percentiles of 0.4 to 38 m. So the ranges in `MCDUWB.zip` look computed from the geometry. The tag positions of the two versions differ by up to 0.25 m.
- **What this does not show.** The reason is unknown: it may be a derived version that was uploaded by mistake. We do not know which version gave Table I, and the paper describes real recordings. It is a question for the authors, not a conclusion about the paper.
- **Table I:** the nine values of the proposed method sum to 20.31, so 2.031 is the sum divided by 10; for GPS the sum is 252.60 and the printed value 25.26. A0 is marked as a failure, so the mean over the nine anchors is 2.257 m.
- **Why partial:** both scripts run and find all nine anchors within 10 m, much better than GPS in the paper, but the criterion failed in both runs, and Table II has no code.
