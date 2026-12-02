#!/usr/bin/env bash
# Build the Canvas code ZIP: tracked files at HEAD (minus archive/) + the per-item rows and headline tables.
# Usage: scripts/make_submission_zip.sh  → execution_results/submission/adaloop_vlm_code.zip
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
NAME=adaloop_vlm_code
OUT="$PWD/execution_results/submission"
STAGE="$(mktemp -d)"  # fresh build folder each run
mkdir -p "$OUT" "$STAGE/$NAME"
git archive HEAD -- . ':(exclude)archive' | tar -x -C "$STAGE/$NAME"
mkdir -p "$STAGE/$NAME/execution_results/paper_rows" "$STAGE/$NAME/execution_results/tables/final_dec02"
cp execution_results/paper_rows/paper_rows_dec02.parquet "$STAGE/$NAME/execution_results/paper_rows/"
cp execution_results/tables/final_dec02/*.csv "$STAGE/$NAME/execution_results/tables/final_dec02/"
rm -f "$OUT/$NAME.zip"
(cd "$STAGE" && zip -qr "$OUT/$NAME.zip" "$NAME")
echo "files: $(find "$STAGE/$NAME" -type f | wc -l) | size: $(du -h "$OUT/$NAME.zip" | cut -f1) | $OUT/$NAME.zip"
