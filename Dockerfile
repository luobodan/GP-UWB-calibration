# GP-UWB-Calibration (ICRA 2025): Gaussian-process calibration of UWB anchors
# on the authors' MCD-NTU data. CPU only, headless.
#
#   docker build -t gp-uwb-calibration .
#   docker run --rm gp-uwb-calibration                      # about 2 min
#   docker run --rm -e ANCHORS=all gp-uwb-calibration       # about 2.3 h
#
# The default run prints a check of the range files and calibrates anchor A1.
# The data archive Calibration/MCDUWB.zip (51 MB) is a Git LFS file; the build
# downloads it, so the clone does not need git-lfs.
FROM python:3.10-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl unzip \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --retries 10 \
      numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 scikit-learn==1.5.1 \
      joblib==1.4.2 matplotlib==3.9.2 tqdm==4.66.5 numba==0.60.0

ARG DATA_URL=https://media.githubusercontent.com/media/luobodan/GP-UWB-calibration/main/Calibration/MCDUWB.zip
ARG DATA_SHA=39a5942522c89bd670607464bbf36f361dae803fa64bc5beb2e3d18f6e786418
WORKDIR /work/Calibration
RUN curl -fsSL --retry 10 -C - -o /tmp/d.zip "$DATA_URL" \
 && echo "$DATA_SHA  /tmp/d.zip" | sha256sum -c - \
 && unzip -q /tmp/d.zip -d /work/Calibration \
 && rm /tmp/d.zip

COPY Calibration/*.py /work/Calibration/
COPY docker/*.py /work/demo/

# The two scripts write to fixed folders under /home/lbd: create them instead
# of editing the scripts.
RUN useradd -m demo \
 && mkdir -p "/home/lbd/slam/Lio/ntu/makern35/2/down_sample2/0926_2239_log10/7_3" /out \
 && chown -R demo:demo /home/lbd /work /out
ENV NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OUT_DIR=/out ANCHORS=1
USER demo
CMD ["sh", "-c", "python /work/demo/check_ranges.py && python /work/demo/run_demo.py"]
