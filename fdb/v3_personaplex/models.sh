# Source me. The PersonaPlex variants the v3 bench knows, as moshi.server arguments.
# Same models as the v1.5 runs in bench_runs/personaplex (base, the two toolcalling_v4 adapters,
# and step 7832 quantized to 8 bits the way moshi.server --quant serves it).
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
PPX_RUN=$PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v4
PPX_RUN5=$PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v5/keep
declare -A PP_MODEL_ARGS=(
  [base]=""
  # custom: adapter from $PP_ADAPTER, set by the Makefile (make fdb3 CKPT=/path/adapter.pt).
  # Optional 8-bit via PP_QUANT=int8|fp8. Runs server/personaplex_srv unless PP_SERVER is set below.
  [custom]="${PP_ADAPTER:+--lora-adapter $PP_ADAPTER} ${PP_QUANT:+--quant $PP_QUANT}"
  [v4_step4895]="--lora-adapter $PPX_RUN/adapter_epoch02_step4895.pt"
  [v4_step7832]="--lora-adapter $PPX_RUN/adapter_epoch02_step7832.pt"
  [v4_step7832_int8]="--lora-adapter $PPX_RUN/adapter_epoch02_step7832.pt --quant int8"
  [v4_step7832_fp8]="--lora-adapter $PPX_RUN/adapter_epoch02_step7832.pt --quant fp8"
  [v4_step7832_opt]="--lora-adapter $PPX_RUN/adapter_epoch02_step7832.pt"
  [v4_step7832_opt_int8]="--lora-adapter $PPX_RUN/adapter_epoch02_step7832.pt --quant int8"
  # v5 (continued from v4 step 7832 on the v5 mix, 2026-11-03). step 2934 = best generation score,
  # step 978 = fewest false calls on the in-house test set.
  [v5_step2934]="--lora-adapter $PPX_RUN5/adapter_epoch02_step2934.pt"
  [v5_step2934_int8]="--lora-adapter $PPX_RUN5/adapter_epoch02_step2934.pt --quant int8"
  [v5_step978]="--lora-adapter $PPX_RUN5/adapter_epoch01_step978.pt"
  [v5_step2934_opt_int8]="--lora-adapter $PPX_RUN5/adapter_epoch02_step2934.pt --quant int8"
  # ablation (2026-11-05): v4 recipe with a dense action_linear head instead of the tied head, epoch 1.
  [ablation_dense_step3916]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_dense_head/keep/adapter_epoch01_step3916.pt"
  # final checkpoint of the same run (epoch 2, step 7832); run_v3_dense_step7832.sh copies it to keep/
  [ablation_dense_step7832]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_dense_head/keep/adapter_epoch02_step7832.pt"
  # v6_final (2026-11-22): full 2-epoch run on dataset/toolcall/v6_final, final adapter (step 33294)
  [v6final_adapter_final]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt"
  # 2026-12-07: extra sampling seeds of the main FDB v3 model (same model/server/env, MOSHI_SEED set in PP_MODEL_ENV)
  [v6final_seed2]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt"
  [v6final_seed3]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt"
  # 2026-12-07: extra sampling seeds (2, 3) of the epoch-1 ablation rows (MOSHI_SEED in PP_MODEL_ENV)
  [v6final_step16648_seed2]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/keep/adapter_epoch02_step16648.pt"
  [v6final_step16648_seed3]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_kl_vanilla_step16648_seed2]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_kl_vanilla/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_kl_vanilla_step16648_seed3]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_kl_vanilla/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_no_kl_step16648_seed2]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_no_kl/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_no_kl_step16648_seed3]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_no_kl/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_tool_only_step16648_seed2]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_tool_only/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_tool_only_step16648_seed3]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_tool_only/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_densetext_step16648_seed2]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_dense_text_head/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_densetext_step16648_seed3]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_dense_text_head/keep/adapter_epoch02_step16648.pt"
  # v6_final on the optimized server copy with 8-bit weights (2026-11-25), as v5_step2934_opt_int8
  [v6final_adapter_final_opt_int8]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt --quant int8"
  [v6final_adapter_final_opt_fp8]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt --quant fp8"
  # head ablation C2 on v6 data (2026-11-26): dense action head initialised from text_linear,
  # stopped at the end of epoch 1 (step 16648); compared with v6 at the same step
  [ablation_v6_densetext_step16648]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_dense_text_head/keep/adapter_epoch02_step16648.pt"
  # v6_final at the end of epoch 1 (step 16648): the full-recipe row of the ablation tables
  [v6final_step16648]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/keep/adapter_epoch02_step16648.pt"
  # KL / data ablations on v6 data (2026-12-02): epoch-1 checkpoints (step 16648), tied head, standard server
  [ablation_v6_kl_vanilla_step16648]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_kl_vanilla/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_no_kl_step16648]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_no_kl/keep/adapter_epoch02_step16648.pt"
  [ablation_v6_tool_only_step16648]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/ablation_v6_tool_only/keep/adapter_epoch02_step16648.pt"
  # end-of-turn gate for new tool calls (2026-12-05): v6_final bf16, standard server + eot_gate.py
  # (server/personaplex_srv_eot); hold 640 ms of user silence; defer = open the held burst, block = drop it
  [v6final_eot640_defer]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt"
  [v6final_eot640_block]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt"
  [v6final_eot960_defer]="--lora-adapter $PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt"
)
# The *_opt models run the optimized inference code of the Baseten deployment
# (baseten-models personaplex branch, personaplex-toolcall; built by server/build_server_opt.sh)
# with its speed settings: 8 depformer steps, torch.compile on. _opt is its default (bf16),
# _opt_int8 what its README says to set on an L4. Every other model runs server/personaplex_srv.
declare -A PP_MODEL_SERVER=(
  [custom]="${PP_SERVER:-personaplex_srv}"
  [v6final_eot640_defer]=personaplex_srv_eot
  [v6final_eot640_block]=personaplex_srv_eot
  [v6final_eot960_defer]=personaplex_srv_eot
  [v4_step7832_opt]=personaplex_srv_opt
  [v4_step7832_opt_int8]=personaplex_srv_opt
  [v5_step2934_opt_int8]=personaplex_srv_opt
  [v6final_adapter_final_opt_int8]=personaplex_srv_opt
  [v6final_adapter_final_opt_fp8]=personaplex_srv_opt
)
OPT_ENV="MOSHI_DEPFORMER_STEPS=8 MOSHI_FRAME_TIMING=1 NO_TORCH_COMPILE="
declare -A PP_MODEL_ENV=(
  [v6final_seed2]="MOSHI_SEED=2"
  [v6final_seed3]="MOSHI_SEED=3"
  [v6final_step16648_seed2]="MOSHI_SEED=2"
  [v6final_step16648_seed3]="MOSHI_SEED=3"
  [ablation_v6_kl_vanilla_step16648_seed2]="MOSHI_SEED=2"
  [ablation_v6_kl_vanilla_step16648_seed3]="MOSHI_SEED=3"
  [ablation_v6_no_kl_step16648_seed2]="MOSHI_SEED=2"
  [ablation_v6_no_kl_step16648_seed3]="MOSHI_SEED=3"
  [ablation_v6_tool_only_step16648_seed2]="MOSHI_SEED=2"
  [ablation_v6_tool_only_step16648_seed3]="MOSHI_SEED=3"
  [ablation_v6_densetext_step16648_seed2]="MOSHI_SEED=2"
  [ablation_v6_densetext_step16648_seed3]="MOSHI_SEED=3"
  [v6final_eot640_defer]="MOSHI_EOT_GATE_MS=640 MOSHI_EOT_GATE_MODE=defer"
  [v6final_eot640_block]="MOSHI_EOT_GATE_MS=640 MOSHI_EOT_GATE_MODE=block"
  [v6final_eot960_defer]="MOSHI_EOT_GATE_MS=960 MOSHI_EOT_GATE_MODE=defer"
  [v4_step7832_opt]="$OPT_ENV"
  [v4_step7832_opt_int8]="$OPT_ENV"
  [v5_step2934_opt_int8]="$OPT_ENV"
  [v6final_adapter_final_opt_int8]="$OPT_ENV"
  [v6final_adapter_final_opt_fp8]="$OPT_ENV"
)
unset OPT_ENV
# The default run. base has no action stream, so it never calls a tool: run it only on request
# (--models base), as a before-fine-tuning reference.
PP_MODELS=(v4_step4895 v4_step7832 v4_step7832_int8 v4_step7832_fp8 v4_step7832_opt v4_step7832_opt_int8)

# server copy (dir under server/) of one model
pp_server() { echo "${PP_MODEL_SERVER[$1]:-personaplex_srv}"; }
# result_<provider>.json / output_<provider>.wav suffix of one model + toolset
pp_provider() { echo "pp_${1}_${2}"; }
