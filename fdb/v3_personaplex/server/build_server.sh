#!/usr/bin/env bash
# Assemble the moshi server the v3 bench runs: the production --client-tools server plus --quant.
#
#   src   personaplex-integration/personaplex-finetuning   (read only; prod code, never edited)
#         moshi/ training/ env.sh, copied as they are on disk (incl. uncommitted work)
#   quant personaplex-finetuning (main checkout, read only)
#         moshi/moshi/utils/quant.py and the quant hooks in modules/gating.py and
#         modules/transformer.py (copied whole: those files differ from prod only by the hooks),
#         then add_quant.py ports the --quant flag into server.py
#   out   v3_personaplex/server/personaplex_srv/  (rebuilt from scratch on every run)
#
# The copy is what start_model.sh runs, with PYTHONPATH=<out>/moshi:<out> ahead of the editable
# moshi install in the personaplex env. SOURCES.txt records the commits it was built from.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH="$(cd "$HERE/../../.." && pwd)"
SRC="${PP_SERVER_SRC:-$RESEARCH/personaplex-integration/personaplex-finetuning}"
QSRC="${PP_QUANT_SRC:-$RESEARCH/personaplex-finetuning}"
OUT="$HERE/personaplex_srv"

grep -q -- "--client-tools" "$SRC/moshi/moshi/server.py" || { echo "$SRC has no --client-tools server" >&2; exit 1; }
[ -f "$QSRC/moshi/moshi/utils/quant.py" ] || { echo "$QSRC has no moshi/utils/quant.py" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"
rsync -a --exclude __pycache__ --exclude '*.pyc' "$SRC/moshi" "$SRC/training" "$SRC/env.sh" "$OUT/"
for f in utils/quant.py modules/gating.py modules/transformer.py; do
  cp "$QSRC/moshi/moshi/$f" "$OUT/moshi/moshi/$f"
done
python3 "$HERE/add_quant.py" "$OUT/moshi/moshi/server.py"

{
  echo "built $(date -u '+%F %T') UTC"
  echo "server   $SRC @ $(git -C "$SRC" rev-parse HEAD) (branch $(git -C "$SRC" branch --show-current))"
  git -C "$SRC" status --short -- moshi training env.sh | sed 's/^/  dirty: /'
  echo "quant    $QSRC @ $(git -C "$QSRC" rev-parse HEAD) (branch $(git -C "$QSRC" branch --show-current))"
  for f in utils/quant.py modules/gating.py modules/transformer.py; do
    echo "  $f sha256 $(sha256sum "$QSRC/moshi/moshi/$f" | cut -c1-16)"
  done
} > "$OUT/SOURCES.txt"
echo "[build_server] -> $OUT"
cat "$OUT/SOURCES.txt"
