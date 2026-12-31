# Full-Duplex-Bench v1/v1.5 setup
- Activate: `source $PROJECT_ROOT/full-duplex-bench/activate_fdb.sh` (conda env in .venv-fdb, py3.10; caches in .cache/)
- Data: data/fdb_dataset/{v1.0,v1.5} extracted (zips kept alongside; v3.0 zip not extracted)
- Pinned beyond upstream requirements.txt: nemo_toolkit 2.4.1, pytorch-lightning 2.4.0, numpy<2, transformers<4.50-ish (4.51.3), datasets 3.2.0, huggingface_hub<0.30, pyannote.* <6/<4. Full list: requirements.lock.txt
- API keys: fill v1_v1.5/.env (OPENAI_API_KEY needed for behavior / user_interruption GPT eval)
- Verified: ASR (parakeet) and pause_handling eval on example data. Not run: GPT-based evals, general_before_after, model inference (needs your key / model).
