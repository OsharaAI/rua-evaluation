# source this file: sets up the Full-Duplex-Bench env
FDB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f /home/ubuntu/miniconda3/etc/profile.d/conda.sh ]; then
  source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
  conda activate "$FDB_ROOT/.venv-fdb"
else   # restored instance without a conda install: use the env's interpreter directly
  export PATH="$FDB_ROOT/.venv-fdb/bin:$PATH" VIRTUAL_ENV="$FDB_ROOT/.venv-fdb"
fi
export HF_HOME="$FDB_ROOT/.cache/huggingface"
export TORCH_HOME="$FDB_ROOT/.cache/torch"
export FDB_DATA="$FDB_ROOT/data/fdb_dataset"
[ -f "$FDB_ROOT/v1_v1.5/.env" ] && { _k="${OPENAI_API_KEY:-}"; set -a; . "$FDB_ROOT/v1_v1.5/.env"; set +a; [ -n "$_k" ] && export OPENAI_API_KEY="$_k"; unset _k; }  # an OPENAI_API_KEY already in the env wins over the file
true
