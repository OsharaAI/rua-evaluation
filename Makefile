# RUA evaluation suite — one command per benchmark.
#
# Every target needs a checkpoint (the released adapter .pt) and the two sibling research
# checkouts on the same box (they hold `moshi`, the training package and the base weights the
# harnesses import — see README "Dependencies"). Override the paths on the command line, e.g.
#
#   make fdb3      CKPT=/path/to/adapter_final.pt
#   make bfcl      CKPT=/path/to/adapter_final.pt
#   make toolduplex CKPT=/path/to/adapter_final.pt RUN_DIR=$(PP_FT)/runs/toolcalling_v6_final
#   make serving   CKPT=/path/to/adapter_final.pt
#   make smoke     CKPT=/path/to/adapter_final.pt      # fast sanity path (few clips)
#
# These run real GPU/LiveKit/NIM evals; they are NOT dry. `make help` lists everything.

SHELL := /bin/bash
ROOT  := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

# PROJECT_ROOT is the folder that holds the sibling checkouts (default: parent of this repo).
# ---- paths you may override -------------------------------------------------------------------
# the adapter .pt under test (REQUIRED by most targets)
CKPT     ?=
PROJECT_ROOT ?= $(abspath $(ROOT)/..)
export PROJECT_ROOT
# training package + moshi + base weights
PP_FT    ?= $(PROJECT_ROOT)/personaplex-finetuning
# run dir whose config.json built the adapter
RUN_DIR  ?= $(PP_FT)/runs/toolcalling_v6_final
GPU      ?= 0
# int8 | fp8 (optional, where supported)
QUANT    ?=
# local (vLLM Qwen3.5-27B-FP8) | api (real gpt-4o)
JUDGE    ?= local
PY_FT    ?= /home/ubuntu/miniconda3/envs/personaplex/bin/python

require_ckpt = @test -n "$(CKPT)" || { echo "set CKPT=/path/to/adapter.pt"; exit 2; }

.PHONY: help fdb3 fdb1 bfcl toolduplex toolduplex-compare serving analysis smoke tests clean
help:
	@sed -n '1,13p' $(MAKEFILE_LIST)
	@echo
	@echo "targets: fdb3 fdb1 bfcl toolduplex toolduplex-compare serving analysis smoke tests"

# === Full-Duplex-Bench v3 (live LiveKit session; tab:fdb3_main) ================================
# Starts a local livekit-server + agent + a PersonaPlex model server, streams the 100 clips in
# real time, then runs FDB v3's three evaluators + comparison. Adapter -> PP_ADAPTER (models.sh
# `custom` key). all-12 toolset, as the paper reports.
fdb3:
	$(require_ckpt)
	cd $(ROOT)/fdb/v3_personaplex && \
	  PP_ADAPTER=$(CKPT) PP_QUANT=$(QUANT) PP_SERVER=$${PP_SERVER:-personaplex_srv} \
	  bash bench_v3.sh --models custom --toolsets all12 --gpu $(GPU) --judge $(JUDGE)

# === Full-Duplex-Bench v1.0 + v1.5 (turn-taking; tab:fdb1, tab:fdb15, tab:duplex) ==============
# Generation via lora_scale_sweep (PP_FT), then ASR/timing/features + the behaviour judge + stats.
fdb1:
	$(require_ckpt)
	cd $(ROOT)/fdb && \
	  bash bench_personaplex.sh --name custom --adapter $(CKPT) --run-dir $(RUN_DIR) \
	    --gpu $(GPU) --judge $(JUDGE) $(if $(QUANT),--quant $(QUANT),)

# === Spoken BFCL v3 (tab:bfcl, tab:bfcl_full) ==================================================
# prep_data once (24 kHz WAVs + manifest from voice-tool-bench/data/spoken_bfcl), then stream +
# score with BFCL's official AST checker.
bfcl:
	$(require_ckpt)
	cd $(ROOT)/bfcl && \
	  $(PY_FT) run_bfcl.py --adapter $(CKPT) --out runs/custom $(if $(QUANT),--quant $(QUANT) --optimized,) && \
	  .venv-score/bin/python score_bfcl.py runs/custom

# === ToolDuplex / \bench (996 synthetic held-out; tab:head_to_head, tab:buckets) ===============
# PersonaPlex's own batched evaluator (teacher-forced loss skipped under --quant), run from the
# training package in PP_FT. Writes <out>/eval/step*/buckets/ALL_data.json used by the scorers.
toolduplex:
	$(require_ckpt)
	cd $(PP_FT) && source env.sh && \
	  NO_TORCH_COMPILE=1 PYTHONPATH=$$PWD/moshi:$$PWD $(PY_FT) -m training.eval_inhouse \
	    --run-dir $(RUN_DIR) --adapter $(CKPT) --out eval_outputs/toolduplex_custom \
	    $(if $(QUANT),--quant $(QUANT) --optimized,)

# Head-to-head table vs the baselines + human subset (reads eval_outputs/*; run baselines first).
toolduplex-compare:
	cd $(ROOT)/toolduplex && $(PY_FT) compare_external.py && $(PY_FT) compare_human.py

# === Serving: frame time + GPU memory (tab:efficiency, tab:memory_budget, tab:frame_breakdown) =
# Builds the model as the server does and times every frame over 10 min of FDB v3 audio.
serving:
	$(require_ckpt)
	cd $(ROOT)/serving && \
	  SRV=$(ROOT)/fdb/v3_personaplex/server/personaplex_srv_opt; \
	  PYTHONPATH=$$SRV/moshi:$$SRV $(PY_FT) measure_h100.py --tag custom_$(if $(QUANT),$(QUANT),int8) \
	    --adapter $(CKPT) --quant $(if $(QUANT),$(QUANT),int8) --frames 7500

# === Paper statistics (paired McNemar, bootstrap CIs, KL call-timing) ==========================
# Operate on the eval_outputs produced above; paths are pinned to the NFS run dirs (see README).
analysis:
	cd $(ROOT)/analysis && $(PY_FT) bootstrap_cis.py && $(PY_FT) v3_latency.py && \
	  $(PY_FT) kl_call_timing.py && $(PY_FT) v15_base_vs_trained.py

# === Fast sanity path: 3 FDB v3 clips, inference only, no judge ================================
smoke:
	$(require_ckpt)
	cd $(ROOT)/fdb/v3_personaplex && \
	  PP_ADAPTER=$(CKPT) bash bench_v3.sh --models custom --toolsets all12 --limit 3 --stages infer --gpu $(GPU)

# No-GPU unit tests of the FDB v3 harness (rooms, prompts, plugin session, ready gate).
tests:
	cd $(ROOT)/fdb/v3_personaplex && python -m unittest discover -s tests -v

clean:
	@echo "nothing to clean (outputs live under each harness's runs/ and the finetuning eval_outputs/)"
