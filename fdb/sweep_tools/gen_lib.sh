# Source me. Generation helpers shared by the run_*.sh wrappers in full-duplex-bench/.
#
#   gen_batched VERSION OUT MODE GPU BATCH     MODE: bf16 | int8 | base   (gen_fdb_batched.py)
#   gen_opt     VERSION OUT QUANT "GPUS" PER_GPU                          (gen_fdb_opt.py)
#   ensure_opt_server
#
# Fixes from earlier runs built in:
#   - OOM: v5 int8 at --fdb-batch 48 ran out of memory on an 80 GB H100 (32 worked). A failed
#     generation is relaunched (the generators resume) with the batch halved, up to GEN_TRIES times,
#     never retried in-process (lora_scale_sweep leaves batch-shaped streaming state behind).
#   - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True against fragmentation.
#   - The 8-bit kernels now live in personaplex-finetuning's own moshi (the personaplex-quant
#     worktree bench_personaplex.sh still prefixes no longer exists), so nothing extra on PYTHONPATH.
#   - GPU 0 usually hosts the voicechat stack: callers default to GPU 1 and check free memory.
# Requires FDB, PPX, RUN_DIR, ADAPTER, LOG and say() from the caller.
# Optional FDB_SEED (2026-12-07, seed runs): base sampling seed for both generators; unset = their default 3000.

CONDA_DIR=${CONDA_DIR:-$HOME/miniconda3}
PP_PY=${PERSONAPLEX_PYTHON:-$CONDA_DIR/envs/personaplex/bin/python}
OPT_SRV="$FDB/v3_personaplex/server/personaplex_srv_opt"
GEN_TRIES=${GEN_TRIES:-4}

need_free_gb() {  # GPU GB
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}')
  [ "$free" -ge "$2" ] || { say "GPU $1 has ${free} GB free, need ${2} GB; stop what runs there or pick another GPU"; return 1; }
}

gen_batched() {
  local version=$1 out=$2 mode=$3 gpu=$4 batch=$5 try rc
  local -a margs
  case "$mode" in
    base) margs=(--base) ;;
    bf16) margs=(--adapter "$ADAPTER") ;;
    int8|fp8) margs=(--adapter "$ADAPTER" --quant "$mode") ;;
    *) say "unknown mode $mode"; return 2 ;;
  esac
  [ -n "${LIMIT:-}" ] && margs+=(--limit "$LIMIT")
  mkdir -p "$out"
  for try in $(seq 1 "$GEN_TRIES"); do
    [ -f "$out/DONE_gen_$version" ] && { say "gen $version $mode: already done ($out)"; return 0; }
    say "gen $version $mode on GPU $gpu, batch $batch (try $try/$GEN_TRIES) -> $out"
    (
      set +u
      # no conda install on this instance (only the restored env): put the env on PATH instead
      export PATH="$CONDA_DIR/envs/personaplex/bin:$PATH"
      source "$PPX/env.sh"
      export CUDA_VISIBLE_DEVICES="$gpu" NO_TORCH_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      cd "$PPX" && python -u "$FDB/sweep_tools/gen_fdb_batched.py" --version "$version" \
        --run-dir "$RUN_DIR" --fdb-root "$FDB/data/fdb_dataset/$version" --out "$out" \
        --fdb-batch "$batch" "${margs[@]}" ${FDB_SEED:+--fdb-seed "$FDB_SEED"}
    ) >> "$out/gen.log" 2>&1
    rc=$?
    [ $rc = 0 ] && { say "gen $version $mode done"; return 0; }
    if grep -q "OutOfMemoryError\|CUDA out of memory" <(tail -n 50 "$out/gen.log"); then
      batch=$(( batch > 1 ? batch / 2 : 1 ))
      say "gen $version $mode: CUDA OOM, relaunching with batch $batch"
    else
      say "gen $version $mode failed (exit $rc), relaunching; see $out/gen.log"
    fi
    sleep 10
  done
  say "gen $version $mode: gave up after $GEN_TRIES tries"; return 1
}

ensure_opt_server() {
  [ -f "$OPT_SRV/moshi/moshi/server.py" ] && return 0
  say "building the optimized server copy (v3_personaplex/server/build_server_opt.sh)"
  bash "$FDB/v3_personaplex/server/build_server_opt.sh" >> "$LOG" 2>&1
}

# One process per shard (PER_GPU per GPU), each relaunched on failure; all shards share the output.
gen_opt() {
  local version=$1 out=$2 quant=$3 gpus=$4 per_gpu=$5
  ensure_opt_server || { say "opt server build failed"; return 1; }
  local -a G; read -r -a G <<< "$gpus"
  local N=$(( ${#G[@]} * per_gpu )) k=0 g j
  local -a pids
  mkdir -p "$out"
  say "gen $version opt/$quant: $N shard(s) on GPU(s) $gpus -> $out"
  for g in "${G[@]}"; do
    for j in $(seq 1 "$per_gpu"); do
      (
        for try in $(seq 1 "$GEN_TRIES"); do
          [ -f "$out/DONE_gen_$version.shard${k}of${N}" ] && exit 0
          (
            set +u
            cd "$OPT_SRV" && . ./env.sh
            # as start_model.sh for the *_opt models: speed env, torch.compile ON
            export CUDA_VISIBLE_DEVICES="$g" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
            export MOSHI_DEPFORMER_STEPS=8 MOSHI_FRAME_TIMING=0 MOSHI_FORCE_TOOL_ARGS=0 MOSHI_TOKEN_LOG=0 MOSHI_RAG_STT=0
            unset NO_TORCH_COMPILE
            "$PP_PY" -u "$FDB/sweep_tools/gen_fdb_opt.py" --version "$version" --run-dir "$RUN_DIR" \
              --adapter "$ADAPTER" --quant "$quant" --fdb-root "$FDB/data/fdb_dataset/$version" \
              --out "$out" --shard "$k/$N" ${LIMIT:+--limit "$LIMIT"} ${FDB_SEED:+--seed "$FDB_SEED"}
          ) >> "$out/gen_shard${k}.log" 2>&1 && exit 0
          echo "[gen_opt] shard $k try $try failed, relaunching" >> "$out/gen_shard${k}.log"
          sleep 10
        done
        exit 1
      ) &
      pids+=($!)
      k=$((k + 1))
      sleep 30   # stagger model loads / compiles
    done
  done
  local fail=0 p
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || { say "gen $version opt/$quant: a shard failed, see $out/gen_shard*.log (re-run to resume)"; return 1; }
  touch "$out/DONE_gen_$version"
  say "gen $version opt/$quant done"
}
