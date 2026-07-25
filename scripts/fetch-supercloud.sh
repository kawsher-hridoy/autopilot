#!/usr/bin/env bash
# Re-derive the healthy operating baselines from the MIT Supercloud Dataset —
# real nvidia-smi telemetry from a production GPU cluster.
#
# You do not need to run this. The four job traces this analyses (~3.7 MB,
# 74,201 readings) ship in data/supercloud/, and the derived baselines are in
# data/supercloud_profile.json. Run it to re-derive them yourself, or to
# re-download the sample if you deleted it.
#
# If the traces are already present they are used as-is — the full dataset is
# ~2 TB and pulling extra files would change the numbers the README quotes.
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

if ls "${OUT}"/*.csv >/dev/null 2>&1; then
  echo "==> Using the GPU traces already in ${OUT}"
  for f in "${OUT}"/*.csv; do
    echo "    $(basename "$f")  $(wc -l < "$f") rows"
  done
else
  echo "==> Fetching GPU traces from the MIT Supercloud Dataset"
  for f in "${FILES[@]}"; do
    if curl -sf --max-time 180 -o "${OUT}/${f}.csv" "${BASE}/${f}.csv"; then
      echo "    ${f}  $(wc -c < "${OUT}/${f}.csv") bytes"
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
  echo "    Note: this re-downloaded set may differ from the one that shipped"
  echo "    with the repo, so the derived baselines can shift slightly."
fi

echo
echo "==> Deriving operating baselines"
./.venv/bin/python -m autopilot.data.supercloud
