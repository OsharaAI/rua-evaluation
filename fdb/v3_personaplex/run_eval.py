#!/usr/bin/env python3
"""Run one of v3's evaluators unchanged, counting what its LLM judge actually did.

v3/evaluate_tool_calls.py and v3/evaluate_pass_rate.py fall back to exact string matching when a
judge call raises or returns something json.loads rejects -- silently, so a judge that is down,
misnamed (the scripts hardcode model="gpt-4o") or chatty would quietly turn argument accuracy into
exact match. This wrapper counts judge calls, API errors and unparseable replies, prints them,
writes them next to the report (<output>.judge.json) and exits 2 if any fell back.

    python run_eval.py evaluate_tool_calls --provider X --output R.json --use-llm [...]
    python run_eval.py evaluate_pass_rate  --provider X --output R.json --use-llm [...]
    python run_eval.py analyze_tool_latency --provider X --output R.json [...]
(all arguments after the module name are passed to that evaluator as they are)
"""

import importlib
import json
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1] / "v3"
sys.path.insert(0, str(V3))

MODULES = ("evaluate_tool_calls", "evaluate_pass_rate", "analyze_tool_latency")
stats = {"calls": 0, "api_errors": 0, "unparseable": 0, "examples": []}


def _note(kind: str, detail: str) -> None:
    stats[kind] += 1
    if len(stats["examples"]) < 5:
        stats["examples"].append(f"{kind}: {detail[:300]}")


def patch_openai() -> None:
    from openai.resources.chat.completions import Completions

    orig = Completions.create

    def create(self, *args, **kwargs):
        stats["calls"] += 1
        try:
            return orig(self, *args, **kwargs)
        except Exception as e:
            _note("api_errors", f"{type(e).__name__}: {e}")
            raise

    Completions.create = create


def patch_parse(mod) -> None:
    strip = getattr(mod, "_strip_json_fences", None)
    if strip is None:
        return

    def checked(text):
        out = strip(text)
        try:
            json.loads(out)
        except Exception:
            _note("unparseable", repr(text))
        return out

    mod._strip_json_fences = checked


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        sys.exit(f"usage: run_eval.py {{{'|'.join(MODULES)}}} [evaluator args]")
    name = sys.argv[1]
    patch_openai()
    mod = importlib.import_module(name)
    patch_parse(mod)
    sys.argv = [name] + sys.argv[2:]
    try:
        mod.main()
    finally:
        # also when the evaluator crashes after saving its report (e.g. evaluate_tool_calls'
        # summary print with no turn-taken clip), so the judge counts are never lost
        print(f"[judge] {name}: {stats['calls']} judge calls, {stats['api_errors']} API errors, "
              f"{stats['unparseable']} unparseable replies")
        for ex in stats["examples"]:
            print(f"[judge]   {ex}")
        out = sys.argv[sys.argv.index("--output") + 1] if "--output" in sys.argv else None
        if out:
            Path(out + ".judge.json").write_text(json.dumps(stats, indent=1))

    fell_back = stats["api_errors"] + stats["unparseable"]
    if fell_back:
        print(f"[judge] WARNING: {fell_back} judgement(s) fell back to exact match / defaults")
        sys.exit(2)


if __name__ == "__main__":
    main()
