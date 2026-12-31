"""Score run_bfcl.py results with BFCL's official AST checker (bfcl-eval, Python AST categories).

  .venv-score/bin/python score_bfcl.py runs/<name> [runs/<name2> ...]

Per clip, the model's parsed calls become BFCL's model output, [{fn: {arg: value}}, ...], and are
checked against the record's possible answers with `bfcl_eval.eval_checker.ast_eval.ast_checker`,
called with the test category as BFCL does (parallel* -> unordered parallel checker; multiple ->
multiple checker; simple -> exactly one call). Irrelevance follows BFCL: a clip passes when the
model makes no valid function call. Calls whose JSON did not parse count as no call there, and as
a wrong answer everywhere else.

bfcl-eval is installed with --no-deps (.venv-score). Its `constants.model_config` imports every API
SDK, only to look up whether a model's handler rewrites "." in function names. PersonaPlex emits
names verbatim, so that module is replaced by a stub answering underscore_to_dot=False. Nothing
else in the checker is touched.

Writes <run>/scores.json (per-clip verdicts + summary) and prints a table. Summary:
  per category accuracy; AST summary = unweighted mean of simple, multiple, parallel and
  parallel_multiple (BFCL's non-live AST average); irrelevance reported separately; and an
  overall unweighted mean of all five.
"""
from __future__ import annotations

import json
import os
import sys
import types
from collections import defaultdict

_stub = types.ModuleType("bfcl_eval.constants.model_config")
_stub.MODEL_CONFIG_MAPPING = defaultdict(lambda: types.SimpleNamespace(underscore_to_dot=False))
sys.modules["bfcl_eval.constants.model_config"] = _stub

from bfcl_eval.constants.enums import Language  # noqa: E402
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AST_CATS = ["simple", "multiple", "parallel", "parallel_multiple"]
MODEL_NAME = "personaplex"


def score_run(run_dir: str, manifest: dict) -> dict:
    rows = [json.loads(line) for line in open(os.path.join(run_dir, "results.jsonl"))]
    per_clip, by_cat = [], defaultdict(list)
    for r in rows:
        ref = manifest[r["id"]]
        cat = ref["category"]
        out = [{c["name"]: c["arguments"]} for c in r["calls"]]
        if cat == "irrelevance":
            ok = len(out) == 0
            v = {"valid": ok, "error": [] if ok else ["made a call on an irrelevance item"],
                 "error_type": "" if ok else "irrelevance:called"}
        elif not out:
            v = {"valid": False, "error": ["no valid call"], "error_type": "no_call"}
        else:
            try:
                v = ast_checker(ref["tools"], out, ref["reference"], Language.PYTHON, cat, MODEL_NAME)
            except Exception as e:   # noqa: BLE001 - a checker crash is a failed item, logged
                v = {"valid": False, "error": [f"checker exception {type(e).__name__}: {e}"],
                     "error_type": "checker_exception"}
        per_clip.append({"id": r["id"], "category": cat, "valid": bool(v["valid"]),
                         "error_type": v.get("error_type", ""), "error": v.get("error", []),
                         "n_calls": len(out), "n_invalid_bursts": len(r["invalid_bursts"])})
        by_cat[cat].append(bool(v["valid"]))

    summary = {c: {"n": len(by_cat[c]), "acc": sum(by_cat[c]) / len(by_cat[c])} for c in by_cat}
    ast_present = [c for c in AST_CATS if c in summary]
    if ast_present:
        summary["ast_summary"] = sum(summary[c]["acc"] for c in ast_present) / len(ast_present)
    allc = [c for c in AST_CATS + ["irrelevance"] if c in summary]
    summary["overall_unweighted"] = sum(summary[c]["acc"] for c in allc) / len(allc)
    summary["n_clips"] = len(rows)
    summary["any_invalid_burst_rate"] = sum(p["n_invalid_bursts"] > 0 for p in per_clip) / max(1, len(per_clip))
    errs = defaultdict(int)
    for p in per_clip:
        if not p["valid"]:
            errs[p["error_type"]] += 1
    summary["error_types"] = dict(sorted(errs.items(), key=lambda kv: -kv[1]))
    meta_p = os.path.join(run_dir, "run_meta.json")
    res = {"run": run_dir, "summary": summary, "per_clip": per_clip,
           "run_meta": json.load(open(meta_p)) if os.path.exists(meta_p) else None}
    with open(os.path.join(run_dir, "scores.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    runs = sys.argv[1:]
    if not runs:
        sys.exit(__doc__)
    manifest = {}
    for line in open(os.path.join(HERE, "data", "manifest.jsonl")):
        r = json.loads(line)
        manifest[r["id"]] = r
    cols = AST_CATS + ["irrelevance"]
    print("| run | " + " | ".join(cols) + " | AST avg | overall | n |")
    print("|---|" + "---|" * (len(cols) + 3))
    for run in runs:
        s = score_run(run, manifest)["summary"]
        cells = [f"{100 * s[c]['acc']:.1f} ({s[c]['n']})" if c in s else "–" for c in cols]
        ast = f"{100 * s['ast_summary']:.1f}" if "ast_summary" in s else "–"
        print(f"| {os.path.basename(run.rstrip('/'))} | " + " | ".join(cells)
              + f" | {ast} | {100 * s['overall_unweighted']:.1f} | {s['n_clips']} |")
        print(f"   errors: {s['error_types']}")


if __name__ == "__main__":
    main()
