#!/usr/bin/env bash
# Assemble the optimized moshi server the v3 bench runs for the *_opt models: the Baseten
# personaplex-toolcall copy, i.e. the same prod --client-tools server as build_server.sh, plus
# patches/personaplex-l4-speed.patch (8 depformer steps, one Mimi, torch.compile, autotuned
# int8/fp8 GEMV, system prompts without sampling, [timing] log lines).
#
#   src   baseten-models personaplex branch worktree, personaplex-toolcall/data/personaplex
#         (read only; already vendored from personaplex-integration/personaplex-finetuning and
#         patched by its sync_source.sh, see its data/SOURCE.txt)
#   env   env.sh from personaplex-integration/personaplex-finetuning (the HF cache, as the
#         unoptimized copy uses)
#   out   v3_personaplex/server/personaplex_srv_opt/  (rebuilt from scratch on every run), laid out
#         like personaplex_srv/ (moshi/moshi, training) so env.sh's PYTHONPATH works unchanged
#
# The speed settings are environment variables, set per model by start_model.sh
# (PP_MODEL_ENV in models.sh). SOURCES.txt records what was copied.
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH="$(cd "$HERE/../../.." && pwd)"
BT="${PP_OPT_SRC:-$PROJECT_ROOT/baseten-models-personaplex/personaplex-toolcall}"
ENVSRC="${PP_SERVER_SRC:-$RESEARCH/personaplex-integration/personaplex-finetuning}"
SRC="$BT/data/personaplex"
OUT="$HERE/personaplex_srv_opt"

grep -q -- "--client-tools" "$SRC/moshi/server.py" || { echo "$SRC has no --client-tools server" >&2; exit 1; }
grep -q "MOSHI_DEPFORMER_STEPS" "$SRC/moshi/server.py" || { echo "$SRC has no speed patch" >&2; exit 1; }
[ -f "$ENVSRC/env.sh" ] || { echo "no env.sh in $ENVSRC" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/moshi"
rsync -a --exclude __pycache__ --exclude '*.pyc' "$SRC/moshi" "$OUT/moshi/"
rsync -a --exclude __pycache__ --exclude '*.pyc' "$SRC/training" "$OUT/"
cp "$ENVSRC/env.sh" "$OUT/env.sh"

{
  echo "built $(date -u '+%F %T') UTC"
  echo "server   $SRC"
  echo "  baseten-models @ $(git -C "$BT" rev-parse HEAD) (branch $(git -C "$BT" branch --show-current))"
  git -C "$BT" status --short -- data/personaplex | sed 's/^/  dirty: /'
  sed 's/^/  | /' "$BT/data/SOURCE.txt"
  echo "env.sh   $ENVSRC/env.sh sha256 $(sha256sum "$ENVSRC/env.sh" | cut -c1-16)"
} > "$OUT/SOURCES.txt"
echo "[build_server_opt] -> $OUT"
cat "$OUT/SOURCES.txt"
