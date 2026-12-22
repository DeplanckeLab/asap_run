#!/bin/bash
# Builds the bench image from a clean export of the deployed commit (not the working tree), checks that its scripts
# are that commit's, then runs every size, smallest first. Rerun the same line to resume (recorded runs are skipped,
# the image build is then all cached):
#   nohup bench/pred/launch.sh > $ASAP_BENCH_DIR/logs/bench.log 2>&1 &
# WAIT_PID: a running build to wait for first (it fills the layer cache this build reuses).
set -u
BENCH=${ASAP_BENCH_DIR:-/data/gardeux/asap_bench}
# Images of the records: bench-v8.11 (fa9ee04) for most methods at 5k-500k, bench-v8.12 (1ebec5f, threaded filter)
# for the filters and 800k-1M, bench-v8.13 (a916393, PCA reads small chunks on 2 threads) for PCA [Scanpy],
# bench-v8.13b (2279859: integration with scVI and CCA / RPCA on a sketch above 50,000 cells, Find markers on de.v8.py
# Wilcoxon) for integration CCA / RPCA / scVI, Find markers and the de.v8.py tests (now measured from a cold
# gene-chunked copy), bench-v8.13c (524fd5d, + jackstraw.v8.py) for JackStraw. Their scripts differ otherwise only in
# the Loom locking.
IMAGE=${BENCH_IMAGE:-asap_run:bench-v8.13b}
COMMIT=${BENCH_COMMIT:-2279859}
DOCKERFILE=${BENCH_DOCKERFILE:-Dockerfile.v8.13}
# Methods whose script changed since the image of their records: measured again with $IMAGE (records keep the image
# they were measured with, "image" in bench.json).
RERUN=${BENCH_RERUN:-markers/asap_markers,de/wilcoxon,de/t_test,de/t_test_overestim_var,integration/cca,integration/rpca}
# Sizes, run in this order (BENCH_SIZES="5000 10000" to run some only)
SIZES=${BENCH_SIZES:-5000 10000 100000 200000 500000 800000 1000000}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
SRC=$BENCH/src_$COMMIT
mkdir -p "$BENCH/logs"
if [ -n "${WAIT_PID:-}" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
if [ ! -d "$SRC" ]; then
  mkdir -p "$SRC.tmp" && git -C "$REPO" archive "$COMMIT" | tar -x -C "$SRC.tmp" && mv "$SRC.tmp" "$SRC" || exit 1
fi
echo "building $IMAGE from $SRC $(date -Is)"
docker build "$SRC" -t "$IMAGE" -f "$SRC/$DOCKERFILE" > "$BENCH/logs/docker_build_clean.log" 2>&1 \
  || { echo "image build failed (see $BENCH/logs/docker_build_clean.log)"; exit 1; }
(cd "$SRC/python" && md5sum *.py; cd "$SRC/R" && md5sum *.R) | sort -k2 > "$BENCH/logs/src_md5.txt"
docker run --rm --entrypoint sh "$IMAGE" -c 'cd /srv && md5sum *.py *.R' | sort -k2 > "$BENCH/logs/image_md5.txt"
if ! cmp -s "$BENCH/logs/src_md5.txt" "$BENCH/logs/image_md5.txt"; then
  echo "the scripts in $IMAGE are not those of $COMMIT:"; diff "$BENCH/logs/src_md5.txt" "$BENCH/logs/image_md5.txt" | head; exit 1
fi
echo "image $IMAGE ready, scripts = $COMMIT $(date -Is)"
exec python3 -u "$HERE/run_bench.py" $SIZES --image "$IMAGE" --rerun-other-image "$RERUN"
