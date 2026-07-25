#!/usr/bin/env bash
# Fetch a small sample of the MIT Supercloud Dataset — real nvidia-smi
# telemetry from a production GPU cluster — and derive the healthy operating
# baselines the simulator starts from.
#
# The full dataset is ~2 TB. This pulls four job traces (~4 MB) which is
# plenty for stable percentile estimates: the sample already covers 74k
# readings.
#
# Dataset:  s3://mit-supercloud-dataset/datacenter-challenge/202201/gpu/
# Licence:  CC BY-NC-ND 4.0
# Cite:     Samsi, S., Weiss, M., Bestor, D., et al. "The MIT Supercloud
#           Dataset." 2021 IEEE HPEC. IEEE, 2021.
set -euo pipefail

cd "$(dirname "$0")/.."
BASE="https://mit-supercloud-dataset.s3.amazonaws.com/datacenter-challenge/202201/gpu/0000"
OUT="data/supercloud"
mkdir -p "$OUT"

FILES=(
  "10508503867162-r2998125-n208530"
  "10047800340911-r4858666-n830961"
  "10351156330246-r7217787-n386398"
  "1059916241808-r9352821-n851693"
)

echo "==> Fetching GPU traces from the MIT Supercloud Dataset"
for f in "${FILES[@]}"; do
  if [ -s "${OUT}/${f}.csv" ]; then
    echo "    ${f} (cached)"
    continue
  fi
  if curl -sf --max-time 180 -o "${OUT}/${f}.csv" "${BASE}/${f}.csv"; then
    echo "    ${f}  $(du -h "${OUT}/${f}.csv" | cut -f1)"
  else
    echo "    ${f}  FAILED — skipping"
    rm -f "${OUT}/${f}.csv"
  fi
done

if ! ls "${OUT}"/*.csv >/dev/null 2>&1; then
  echo "No traces downloaded — check your network connection." >&2
  exit 1
fi

echo
echo "==> Deriving operating baselines"
./.venv/bin/python -m autopilot.data.supercloud
