"""Offline evaluation of one adapter, or every adapter in a run directory, on an eval manifest.

For each adapter this runs two passes over the eval set and saves everything:

  1. LOSS (teacher-forced): every clip is chunked and tokenized exactly as in training (system
     prefix, action row, loss masks) — minus the user-channel noise augmentation — and scored with
     the training loss (``compute_loss``, same weights as the run). Every loss component the loss
     function returns (``loss``/``text``/``audio``/``action``) is stored per segment, per clip and
     aggregated overall and per category.
  2. GENERATION (free-running): the clip's USER channel is fed to the model through the same
     streaming path as the in-training probe / offline.py, under the clip's own system prompt. The
     answer text, every tool-call burst (verbatim + parsed), the action-stream log and the frame
     trace are stored, and scored against the clip's reference tool calls.

Clip categories (from the reference json):
  tool_call      tools offered and the reference agent calls >= 1 of them -> must fire the right call
  tool_declined  tools offered but the reference agent calls none         -> must NOT fire
  no_tools       no tools offered (``kind: nontoolcall``)                  -> must NOT fire, just talk

Tool results during generation: dataset tools (search_parks, ...) are not executable, so by default
(``--tool-results reference``) a model call whose function matches one of the clip's reference
calls gets that call's RECORDED result injected — the model reacts to the same result it was trained
on. Anything else falls back to live execution (``execute_tool``), which only covers
get_current_date / web_search / search_knowledge_base. ``--tool-results live`` disables the
reference injection.

Output: ./eval_outputs/eval-run-<N>/
  eval_log.txt           everything printed (stdout + stderr, incl. tracebacks), verbatim
  eval_config.json       CLI args, the resolved training config, eval data and adapter list
  summary.json           per-adapter aggregates (rewritten after every adapter)
  adapters/<name>.json   full detail per adapter: losses per segment/clip, every generation
  questions/<id>.wav     the mono user-channel question fed to the model, per clip

Launch (same env vars as training):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NO_TORCH_COMPILE=1 \
  PYTHONPATH=$PWD/moshi:$PWD python3 -m training.eval_offline \
      --adapters runs/toolcalling_lora --eval-data dataset/toolcall/split/test.jsonl
"""
from __future__ import annotations

import os

# Inductor fails on this torch build (see configs/toolcall.yaml); must be set before moshi imports.
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import argparse
import json
import re
import sys
import time
import traceback
from argparse import Namespace

import sphn
import torch

from moshi.models.tool_loss import compute_loss, compute_lm_loss, LossWeights

from .train import (_Tee, build_model, build_tokenizer, loss_weights_from_args,
                    parse_args as parse_train_args)
from .lora import load_adapter_state_dict, pin_action_pad_embedding
from .system_prefix import compact

ADAPTER_RE = re.compile(r"adapter_(final|(?:epoch(\d+)_)?step(\d+))\.pt")


# ---- setup ---------------------------------------------------------------------------------------

def _start_log(out_dir: str):
    """Mirror stdout+stderr into <out_dir>/eval_log.txt for the rest of the process."""
    log_path = os.path.join(out_dir, "eval_log.txt")
    f = open(log_path, "a", buffering=1)
    f.write(f"{'='*70}\n[eval_log] run started {time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(pid {os.getpid()})\n[eval_log] argv: {' '.join(sys.argv)}\n{'='*70}\n")
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)
    print(f"[eval_log] mirroring all terminal output to {log_path}")
    return f


def _next_run_dir(root: str, name: str | None) -> str:
    os.makedirs(root, exist_ok=True)
    if name is None:
        nums = [int(m.group(1)) for d in os.listdir(root)
                if (m := re.fullmatch(r"eval-run-(\d+)", d))]
        name = f"eval-run-{max(nums, default=0) + 1}"
    out = os.path.join(root, name)
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists; pick another --run-name")
    os.makedirs(out)
    return out


def _find_adapters(path: str) -> list[str]:
    """A single .pt, or every adapter_*.pt directly inside a directory, sorted by step (final last)."""
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        raise SystemExit(f"--adapters: {path} does not exist")

    def key(f):
        m = ADAPTER_RE.fullmatch(f)
        return (float("inf"), f) if m.group(1) == "final" else (int(m.group(3)), f)

    names = sorted((f for f in os.listdir(path) if ADAPTER_RE.fullmatch(f)), key=key)
    return [os.path.join(path, f) for f in names]


def _load_train_config(cli) -> Namespace:
    """The training config the adapters were trained with: --config YAML, else <dir>/config.json."""
    if cli.config:
        return parse_train_args(["--config", cli.config])
    run_dir = cli.adapters if os.path.isdir(cli.adapters) else os.path.dirname(cli.adapters)
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"no {cfg_path}; pass --config <training yaml> for these adapters")
    # Start from the trainer's defaults so keys added after the run was trained still exist.
    base = vars(parse_train_args(["--mode", "toolcall", "--train-data", "unused"]))
    with open(cfg_path) as f:
        base.update(json.load(f))
    return Namespace(**base)


def _read_manifest(path: str, max_clips: int | None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if max_clips:
        rows = rows[:max_clips]
    for r in rows:
        jpath = r.get("json") or os.path.splitext(r["path"])[0] + ".json"
        with open(jpath) as f:
            data = json.load(f)
        r["_data"] = data
        if any(a.get("function") for a in (data.get("actions") or [])):
            r["category"] = "tool_call"
        elif r.get("kind") == "nontoolcall":
            r["category"] = "no_tools"
        else:
            r["category"] = "tool_declined"
        r["id"] = r.get("id") or os.path.splitext(os.path.basename(r["path"]))[0]
    return rows


# ---- pass 1: teacher-forced loss -----------------------------------------------------------------

def _tokenize_segments(rows, tok, sample_rate, duration_sec):
    """Chunk every clip into duration_sec windows (like sphn.dataset_jsonl) and tokenize once.
    The result is reused for every adapter; tensors are kept on CPU."""
    segs = []
    seg_len = int(round(duration_sec * sample_rate))
    for ci, r in enumerate(rows):
        wav, _ = sphn.read(r["path"], sample_rate=sample_rate)
        for start in range(0, max(1, wav.shape[-1]), seg_len):
            chunk = wav[..., start:start + seg_len]
            s = tok(chunk, start / sample_rate, r["path"])
            segs.append({"clip_index": ci, "clip_id": r["id"], "category": r["category"],
                         "start_sec": start / sample_rate,
                         "codes": s.codes.cpu(),
                         "loss_mask": None if s.loss_mask is None else s.loss_mask.cpu(),
                         "action_tier": None if s.action_tier is None else s.action_tier.cpu()})
        print(f"[data] tokenized {ci+1}/{len(rows)} {r['id']} ({r['category']}) "
              f"-> {sum(1 for s in segs if s['clip_index'] == ci)} segment(s)")
    return segs


@torch.no_grad()
def _loss_pass(model, segs, weights, device, use_amp, is_pretrain):
    out = []
    for i, s in enumerate(segs):
        codes = s["codes"].to(device)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.autocast("cpu", enabled=False)
        with ctx:
            if is_pretrain:
                d = compute_lm_loss(model.forward_text_train(codes), codes,
                                    ignore_id=model.text_padding_token_id)
            else:
                lm = None if s["loss_mask"] is None else s["loss_mask"].to(device)
                at = None if s["action_tier"] is None else s["action_tier"].to(device)
                d = compute_loss(model.forward_train(codes), codes, model, loss_mask=lm,
                                 w=weights, action_tier=at)
        losses = {k: float(v) for k, v in d.items()}
        rec = {k: s[k] for k in ("clip_index", "clip_id", "category", "start_sec")}
        rec.update(losses)
        out.append(rec)
        print(f"[loss] seg {i+1}/{len(segs)} {s['clip_id']} @{s['start_sec']:.1f}s "
              + " ".join(f"{k} {v:.4f}" for k, v in losses.items()))
    return out


def _mean_dicts(recs, keys):
    return {k: (sum(r[k] for r in recs) / len(recs) if recs else None) for k in keys}


def _summarize_losses(seg_losses, rows):
    keys = [k for k in seg_losses[0] if k not in ("clip_index", "clip_id", "category", "start_sec")] \
        if seg_losses else []
    per_clip = []
    for ci, r in enumerate(rows):
        recs = [s for s in seg_losses if s["clip_index"] == ci]
        per_clip.append({"clip_id": r["id"], "category": r["category"], "n_segments": len(recs),
                         **_mean_dicts(recs, keys)})
    cats = sorted({r["category"] for r in rows})
    return {
        "loss_keys": keys,
        "mean_over_segments": {"n": len(seg_losses), **_mean_dicts(seg_losses, keys)},
        "mean_over_clips": {"n": len(per_clip), **_mean_dicts(per_clip, keys)},
        "by_category": {c: {"n_segments": sum(1 for s in seg_losses if s["category"] == c),
                            **_mean_dicts([s for s in seg_losses if s["category"] == c], keys)}
                        for c in cats},
        "per_clip": per_clip,
        "per_segment": seg_losses,
    }


# ---- pass 2: generation --------------------------------------------------------------------------

def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _make_tool_executor(ref_actions, spm, mode, log):
    """Executor for run_probe: inject the clip's recorded result for a matching reference call
    (each reference call used at most once), else run the tool live."""
    from moshi.utils.tool_exec import execute_tool, encode_result, normalize_function
    used = [False] * len(ref_actions)
    injections = []

    def execute(pending):
        rec = {"function": pending.fn, "arguments": pending.args, "source": None, "result": None}
        if mode == "reference":
            for i, a in enumerate(ref_actions):
                if not used[i] and normalize_function(a["function"]) == pending.fn \
                        and a.get("result") is not None:
                    used[i] = True
                    res = a["result"] if isinstance(a["result"], str) else _canon(a["result"])
                    rec.update(source="reference", result=res, reference_index=i)
                    injections.append(rec)
                    log(f"[tool] {pending.fn} -> injecting REFERENCE result #{i}: {res}")
                    return encode_result(res, spm)
        res = execute_tool(pending.fn, pending.args)
        rec.update(source="live" if res is not None else "none", result=res)
        injections.append(rec)
        log(f"[tool] {pending.fn} -> " + (f"LIVE result: {res}" if res is not None
                                          else "not executable, nothing injected"))
        return encode_result(res, spm) if res is not None else []

    return execute, injections


def _score_generation(category, ref_actions, calls, answer, timeline, result_spans):
    attempted = [c for c in calls if c["has_toolcall_begin"]]
    valid = [c for c in attempted if c["valid"] and isinstance(c.get("function"), str) and c["function"]]
    pred_fns = [c["function"] for c in valid]
    exp_fns = [a["function"] for a in ref_actions]
    fired = bool(valid)
    m = {
        "expected_call": category == "tool_call",
        "fired": fired,                         # >= 1 valid tool call emitted
        "attempted": bool(attempted),           # >= 1 <|toolcall_begin|> emitted (valid or not)
        "decision_correct": fired == (category == "tool_call"),
        "n_bursts": len(calls),
        "n_toolcall_bursts": len(attempted),
        "n_valid_json": len(valid),
        "valid_json_rate": (len(valid) / len(attempted)) if attempted else None,
        "functions_predicted": pred_fns,
        "functions_expected": exp_fns,
        "non_verbal": not answer.strip(),
        "n_text_tokens": len(timeline),
        "n_results_injected": len(result_spans),
    }
    if category == "tool_call":
        m["first_function_correct"] = bool(pred_fns) and pred_fns[0] == exp_fns[0]
        m["functions_exact"] = sorted(pred_fns) == sorted(exp_fns)
        remaining = [(c["function"], _canon(c["arguments"])) for c in valid]
        hits = 0
        for a in ref_actions:
            sig = (a["function"], _canon(a.get("arguments")))
            if sig in remaining:
                remaining.remove(sig)
                hits += 1
        m["args_exact_frac"] = hits / len(ref_actions)
    if result_spans:
        last_end = result_spans[-1][1]
        m["text_tokens_before_result_end"] = sum(1 for f, _ in timeline if f <= last_end)
    return m


def _rate(vals):
    """Mean of the non-None values (bools count as 0/1); None if there are none."""
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _summarize_generation(clips):
    def agg(cs):
        ms = [c["metrics"] for c in cs if c.get("metrics")]
        s = {"n": len(cs), "n_failed": sum(1 for c in cs if c.get("error"))}
        for k in ("decision_correct", "fired", "attempted", "non_verbal", "valid_json_rate",
                  "first_function_correct", "functions_exact", "args_exact_frac"):
            s[k] = _rate([m.get(k) for m in ms])
        return s
    cats = sorted({c["category"] for c in clips})
    return {"overall": agg(clips), "by_category": {c: agg([x for x in clips if x["category"] == c])
                                                   for c in cats}}


def _generation_pass(model, mimi, spm, rows, qwavs, qtexts, args, cli, device, save_cb):
    from .eval_probe import run_probe
    clips = []
    for ci, r in enumerate(rows):
        data = r["_data"]
        system = data.get("system", "") or ""
        if system and args.system_prompt and not args.system_no_compact:
            system = compact(system)
        text_prompt = system or args.eval_text_prompt
        ref_actions = [a for a in (data.get("actions") or []) if a.get("function")]
        rec = {
            "clip_id": r["id"], "category": r["category"], "kind": r.get("kind"),
            "path": r["path"], "duration": r.get("duration"),
            "user_transcript": qtexts[ci],
            "reference_agent_transcript": " ".join(w for w, _ts, spk in data.get("alignments", [])
                                                   if spk != "SPEAKER_USER"),
            "reference_actions": [{k: a.get(k) for k in ("time", "planning", "function",
                                                         "arguments", "result", "result_time")}
                                  for a in ref_actions],
            "text_prompt": text_prompt, "voice_prompt": args.eval_voice_prompt,
            "seed": cli.seed + ci,
        }
        print(f"\n{'-'*70}\n[gen] {ci+1}/{len(rows)} {r['id']} ({r['category']})\n"
              f"[gen] user: \"{qtexts[ci]}\"\n"
              f"[gen] reference calls: {[(a['function'], a.get('arguments')) for a in ref_actions]}")
        t0 = time.time()
        try:
            tool_lines = []
            executor, injections = _make_tool_executor(
                ref_actions, spm, cli.tool_results, lambda m: (tool_lines.append(m), print("    " + m)))
            torch.manual_seed(cli.seed + ci)
            details = {}
            result = run_probe(model, mimi, spm, qwavs[ci], args.eval_voice_prompt, text_prompt,
                               device, max_text_tokens=cli.max_text_tokens, details=details,
                               tool_executor=executor)
            if isinstance(result, tuple):
                answer, action_log, trace, raw_calls = result
            else:
                answer, action_log, trace, raw_calls = result, [], "", []
            rec.update(answer=answer, raw_calls=raw_calls, calls=details.get("calls", []),
                       action_log=action_log, tool_log=tool_lines, tool_injections=injections,
                       trace=trace, text_timeline=details.get("text_timeline", []),
                       result_spans=details.get("result_spans", []))
            rec["metrics"] = _score_generation(r["category"], ref_actions, rec["calls"], answer,
                                               rec["text_timeline"], rec["result_spans"])
            print(f"[gen] answer: {answer if answer.strip() else '<NON-VERBAL: no text>'}")
            for i, rc in enumerate(raw_calls):
                print(f"[gen] burst {i+1}: " + rc.replace("\n", "\n    "))
            for line in action_log:
                print(f"    [action] {line}")
            if trace:
                print("[gen] trace:\n    " + trace.replace("\n", "\n    "))
            print(f"[gen] metrics: {json.dumps(rec['metrics'])}")
        except Exception as e:
            rec["error"] = f"{e!r}"
            rec["traceback"] = traceback.format_exc()
            print(f"[gen] FAILED: {e!r}\n{rec['traceback']}")
        rec["gen_seconds"] = time.time() - t0
        clips.append(rec)
        save_cb(clips)
    return clips


# ---- driver --------------------------------------------------------------------------------------

LOSS_KEYS = ("loss", "text", "audio", "action")  # what compute_loss returns; extras are added as seen


def _summary_losses(res, train_steps, cats):
    """Every loss component for one adapter, in every view, with the same keys everywhere (None
    where a value doesn't exist, e.g. the loss pass was skipped or failed)."""
    ev = res.get("losses") or {}
    keys = list(LOSS_KEYS) + [k for k in ev.get("loss_keys", []) if k not in LOSS_KEYS]

    def full(d):
        d = d or {}
        counts = {k: d[k] for k in ("n", "n_segments") if k in d}
        return {**counts, **{k: d.get(k) for k in keys}}

    # Training-time components at the last logged step <= the checkpoint's step.
    step = res.get("step")
    logged = [r for r in train_steps if step is not None and r.get("step", 0) <= step]
    tr = max(logged, key=lambda r: r["step"]) if logged else {}
    extra_train = [k for k in tr if k not in keys and k not in ("epoch", "step", "ema", "lr")]
    return {
        "loss_keys": keys,
        "train_ema_at_checkpoint": res.get("train_ema_loss"),
        "train_logged": {"step": tr.get("step"), "ema": tr.get("ema"),
                         **{k: tr.get(k) for k in keys + extra_train}},
        "eval_mean_over_segments": full(ev.get("mean_over_segments")),
        "eval_mean_over_clips": full(ev.get("mean_over_clips")),
        "eval_by_category": {c: full((ev.get("by_category") or {}).get(c)) for c in cats},
    }

def _write_json(path, obj):
    tmp = path + ".partial"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapters", required=True,
                   help="Run directory (every adapter_*.pt directly in it) or a single adapter .pt.")
    p.add_argument("--eval-data", required=True, help="Eval manifest .jsonl (e.g. the held-out test split).")
    p.add_argument("--config", default=None,
                   help="Training YAML the adapters were trained with. Default: <adapters dir>/config.json.")
    p.add_argument("--out-root", default="./eval_outputs")
    p.add_argument("--run-name", default=None, help="Output subdir name (default: next eval-run-<N>).")
    p.add_argument("--only", default=None,
                   help="Comma-separated adapter filenames to evaluate (default: all in the dir).")
    p.add_argument("--keep-duplicate-steps", action="store_true",
                   help="Also evaluate adapter_final.pt when a periodic checkpoint has the same step "
                        "(identical weights; skipped by default).")
    p.add_argument("--max-clips", type=int, default=None, help="Use only the first N clips (smoke tests).")
    p.add_argument("--no-loss", action="store_true", help="Skip the teacher-forced loss pass.")
    p.add_argument("--no-generate", action="store_true", help="Skip the generation pass.")
    p.add_argument("--tool-results", choices=["reference", "live"], default="reference",
                   help="reference: inject the clip's recorded result for a matching call (default); "
                        "live: only tools executable server-side return anything.")
    p.add_argument("--max-text-tokens", type=int, default=400)
    p.add_argument("--duration-sec", type=float, default=None,
                   help="Loss-pass window (default: the training duration_sec).")
    p.add_argument("--eval-voice-prompt", default=None, help="Override the run's eval_voice_prompt.")
    p.add_argument("--ckpt", default=None, help="Override the base model path from the run config.")
    p.add_argument("--mimi", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, choices=["bf16", "fp32"])
    p.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)  # CPU smoke tests only
    p.add_argument("--seed", type=int, default=0, help="Generation seed (clip i uses seed + i).")
    cli = p.parse_args(argv)

    out_dir = _next_run_dir(cli.out_root, cli.run_name)
    _start_log(out_dir)
    os.makedirs(os.path.join(out_dir, "adapters"))
    os.makedirs(os.path.join(out_dir, "questions"))

    args = _load_train_config(cli)
    for k in ("ckpt", "mimi", "tokenizer", "device", "dtype", "duration_sec", "eval_voice_prompt"):
        if getattr(cli, k) is not None:
            setattr(args, k, getattr(cli, k))
    args.tiny = cli.tiny
    args.grad_ckpt = False          # no backward pass here
    args.user_noise_prob = 0.0      # evaluate on clean input, deterministic losses
    if getattr(args, "rag_index_dir", None):
        os.environ["MOSHI_RAG_INDEX_DIR"] = args.rag_index_dir
    for k, env in (("rag_min_score", "MOSHI_RAG_MIN_SCORE"), ("rag_top_k", "MOSHI_RAG_TOP_K")):
        if getattr(args, k, None) is not None:
            os.environ[env] = str(getattr(args, k))

    adapters = _find_adapters(cli.adapters)
    if cli.only:
        wanted = {s.strip() for s in cli.only.split(",") if s.strip()}
        adapters = [a for a in adapters if os.path.basename(a) in wanted]
    if not adapters:
        raise SystemExit(f"no adapters to evaluate in {cli.adapters}")

    rows = _read_manifest(cli.eval_data, cli.max_clips)
    cats = {c: sum(1 for r in rows if r["category"] == c) for c in sorted({r["category"] for r in rows})}
    print(f"[eval] {len(rows)} clip(s) from {cli.eval_data}: {cats}")
    print(f"[eval] {len(adapters)} adapter(s): {[os.path.basename(a) for a in adapters]}")
    print(f"[eval] outputs -> {out_dir}")
    _write_json(os.path.join(out_dir, "eval_config.json"), {
        "cli": vars(cli), "train_config": {k: v for k, v in vars(args).items() if not k.startswith("_")},
        "eval_data": cli.eval_data, "n_clips": len(rows), "categories": cats,
        "adapters": adapters, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    use_amp = device.type == "cuda" and args.dtype == "bf16"
    is_pretrain = args.mode == "continued_pretrain"
    if is_pretrain:
        raise SystemExit("continued_pretrain (text-only) runs are not supported by this audio eval")
    torch.manual_seed(args.seed)
    model = build_model(args, device, dtype)
    model.eval()
    tok, mimi, spm = build_tokenizer(args, model, device)
    weights = loss_weights_from_args(args)
    print(f"[eval] loss weights: {weights}")

    segs = [] if cli.no_loss else _tokenize_segments(rows, tok, mimi.sample_rate, args.duration_sec)
    qwavs, qtexts = [], []
    if not cli.no_generate:
        from .eval_probe import prepare_user_question
        for r in rows:
            q = os.path.join(out_dir, "questions", re.sub(r"[^\w.-]", "_", r["id"]) + ".wav")
            qtexts.append(prepare_user_question(r["path"], q))
            qwavs.append(q)

    # Training-time loss components per logged step (written by train.py), to put each adapter's
    # training loss next to its eval loss in summary.json.
    run_dir = cli.adapters if os.path.isdir(cli.adapters) else os.path.dirname(cli.adapters)
    train_steps = []
    sl_path = os.path.join(run_dir, "step_losses.json")
    if os.path.exists(sl_path):
        with open(sl_path) as f:
            train_steps = json.load(f)
        print(f"[eval] {len(train_steps)} training loss records from {sl_path}")
    else:
        print(f"[eval] no {sl_path}; summary.json will have only the checkpoint's train ema loss")

    summary = {}
    seen_steps = {}
    for ai, apath in enumerate(adapters):
        name = os.path.basename(apath)
        stem = os.path.splitext(name)[0]
        print(f"\n{'='*70}\n[adapter {ai+1}/{len(adapters)}] {apath}\n{'='*70}")
        t0 = time.time()
        res = {"adapter": name, "path": os.path.abspath(apath)}
        try:
            ckpt = torch.load(apath, map_location="cpu")
            res.update({k: ckpt.get(k) for k in ("mode", "step", "epoch", "lora")})
            res["train_ema_loss"] = ckpt.get("loss")
            if ckpt.get("full"):
                raise ValueError("full-finetune checkpoint; this eval only swaps LoRA adapters")
            if ckpt.get("mode") not in (None, args.mode):
                raise ValueError(f"checkpoint mode {ckpt.get('mode')!r} != run mode {args.mode!r}")
            if (ckpt["lora"]["r"], ckpt["lora"]["alpha"]) != (args.lora_r, args.lora_alpha):
                raise ValueError(f"checkpoint LoRA {ckpt['lora']} != config "
                                 f"(r={args.lora_r}, alpha={args.lora_alpha})")
            step = ckpt.get("step")
            if step in seen_steps and not cli.keep_duplicate_steps:
                print(f"[adapter] {name} has the same step ({step}) as {seen_steps[step]} — identical "
                      f"weights, skipping (--keep-duplicate-steps to evaluate anyway)")
                res["skipped"] = f"duplicate of {seen_steps[step]} (step {step})"
                orig = summary.get(os.path.splitext(seen_steps[step])[0], {})
                summary[stem] = {"adapter": name, "step": step, "skipped": res["skipped"],
                                 "losses": orig.get("losses"),
                                 "generation": orig.get("generation")}
                _write_json(os.path.join(out_dir, "summary.json"), summary)
                continue
            seen_steps[step] = name
            load_adapter_state_dict(model, ckpt["adapter"], strict=True)
            pin_action_pad_embedding(model)
            del ckpt
            model.eval()
            print(f"[adapter] loaded {name} (step {res['step']}, epoch {res['epoch']}, "
                  f"train ema loss {res['train_ema_loss']})")
            detail_path = os.path.join(out_dir, "adapters", f"{stem}.json")

            if not cli.no_loss:
                res["losses"] = _summarize_losses(
                    _loss_pass(model, segs, weights, device, use_amp, is_pretrain), rows)
                print(f"[loss] {name} mean over segments: "
                      + json.dumps(res["losses"]["mean_over_segments"]))
                for c, v in res["losses"]["by_category"].items():
                    print(f"[loss] {name} {c}: {json.dumps(v)}")
                _write_json(detail_path, res)

            if not cli.no_generate:
                def _save(clips):
                    res["generation"] = {**_summarize_generation(clips), "clips": clips}
                    _write_json(detail_path, res)
                _generation_pass(model, mimi, spm, rows, qwavs, qtexts, args, cli, device, _save)
                print(f"[gen] {name} summary: "
                      + json.dumps({k: v for k, v in res["generation"].items() if k != "clips"}))
        except Exception as e:
            res["error"] = f"{e!r}"
            res["traceback"] = traceback.format_exc()
            print(f"[adapter] {name} FAILED: {e!r}\n{res['traceback']}")
        res["eval_seconds"] = time.time() - t0
        _write_json(os.path.join(out_dir, "adapters", f"{stem}.json"), res)
        summary[stem] = {
            "adapter": name, "step": res.get("step"), "epoch": res.get("epoch"),
            "losses": _summary_losses(res, train_steps, cats),
            "generation": {k: v for k, v in (res.get("generation") or {}).items() if k != "clips"},
            "error": res.get("error"), "eval_seconds": res["eval_seconds"],
        }
        _write_json(os.path.join(out_dir, "summary.json"), summary)

    print(f"\n{'='*70}\n[eval] done. summary:")
    for stem, s in summary.items():
        el = (s.get("losses") or {}).get("eval_mean_over_segments") or {}
        g = (s.get("generation") or {}).get("overall") or {}
        print(f"  {stem}: " + (s.get("skipped") or s.get("error") or
              f"eval loss {el.get('loss')} (text {el.get('text')} audio {el.get('audio')} "
              f"action {el.get('action')}) | decision acc {g.get('decision_correct')} "
              f"valid json {g.get('valid_json_rate')} non-verbal {g.get('non_verbal')}"))
    print(f"[eval] results in {out_dir}")


if __name__ == "__main__":
    main()
