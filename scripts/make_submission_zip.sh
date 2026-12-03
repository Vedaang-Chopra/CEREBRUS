#!/usr/bin/env bash
# Build the Canvas code ZIP: tracked files at HEAD (minus archive/) + the CPU inputs that
# notebooks/paper_results.ipynb, scripts/paper_tables.py and the report figures read.
# Usage: scripts/make_submission_zip.sh  → execution_results/submission/adaloop_vlm_code.zip
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
NAME=adaloop_vlm_code
OUT="$PWD/execution_results/submission"
STAGE="$(mktemp -d)"  # fresh build folder each run
DEST="$STAGE/$NAME"
mkdir -p "$OUT" "$DEST"
git archive HEAD -- . ':(exclude)archive' | tar -x -C "$DEST"

# Copy files that git does not track, keeping their folder path. Missing patterns are skipped.
copy_files() {
  local f
  for f in "$@"; do
    [ -f "$f" ] || continue
    mkdir -p "$DEST/$(dirname "$f")"
    cp "$f" "$DEST/$f"
  done
}

R=execution_results
copy_files $R/paper_rows/*
copy_files $R/tables/final_dec02/*.csv $R/tables/final_dec02/*.md
copy_files $R/inara_pull/nov30/tables/*.csv $R/inara_pull/nov30/tables/*.meta.json $R/inara_pull/nov30/tables/final_nov30/*.csv
copy_files $R/inara_pull/dec02/stop_gate/*.csv
copy_files $R/inara_pull/dec02/router/compare.csv $R/inara_pull/dec02/router/lambda_table.csv \
           $R/inara_pull/dec02/router/transfer.csv $R/inara_pull/dec02/router/arch.json
copy_files $R/inara_pull/dec02/depth_sft/tables/*.csv
for f in $(find $R/inara_pull/dec02/depth_sft_v2 -type f 2>/dev/null); do copy_files "$f"; done
copy_files docs/report/*/main.pdf

rm -f "$OUT/$NAME.zip"
(cd "$STAGE" && zip -qr "$OUT/$NAME.zip" "$NAME")
echo "files: $(find "$DEST" -type f | wc -l | tr -d ' ') | size: $(du -h "$OUT/$NAME.zip" | cut -f1) | $OUT/$NAME.zip | staged in $DEST"
