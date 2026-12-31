#!/usr/bin/env python3
"""One table over the v3 reports of several providers (eval_v3.sh output layout):

    <root>/<provider>/{evaluation_report,pass_rate_report,latency_report}.json

    python compare_v3.py --root ../bench_runs/personaplex_v3 pp_v4_step7832_all12 ...
writes <root>/compare.md and <root>/compare.json and prints the table.
"""

import argparse
import json
from pathlib import Path


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def row(root: Path, provider: str) -> dict:
    d = root / provider
    ev, pr, lat = (_load(d / f) for f in ("evaluation_report.json", "pass_rate_report.json",
                                          "latency_report.json"))
    lat = _get(lat, "aggregate") or lat      # analyze_tool_latency nests its stats there
    judge = {f: _load(d / f"{f}.judge.json") for f in
             ("evaluation_report.json", "pass_rate_report.json")}
    return {
        "provider": provider,
        "n": _get(ev, "total_scenarios"),
        "pass_rate": _get(pr, "overall_pass_rate"),
        "turn_take": _get(ev, "turn_taking", "turn_take_rate"),
        "tool_sel": _get(ev, "by_metric", "tool_selection_acc"),
        "args": _get(ev, "by_metric", "argument_acc"),
        "response": _get(ev, "by_metric", "response_qual"),
        "first_resp_s": _get(lat, "first_response_latency", "mean"),
        "tool_call_s": _get(lat, "tool_call_latency", "mean"),
        "task_done_s": _get(lat, "task_completion_latency", "mean"),
        "pass_by_difficulty": {k: v.get("pass_rate") if isinstance(v, dict) else v
                               for k, v in (_get(pr, "by_difficulty") or {}).items()},
        "judge_fallbacks": sum((j or {}).get("api_errors", 0) + (j or {}).get("unparseable", 0)
                               for j in judge.values()),
    }


def fmt(v, pct=False):
    if v is None:
        return "–"
    return f"{v:.1%}" if pct else f"{v:.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("providers", nargs="+")
    a = p.parse_args()
    root = Path(a.root)
    rows = [row(root, prov) for prov in a.providers]
    head = ("| provider | n | pass rate | turn-take | tool selection F1 | argument acc | "
            "response qual | first resp s | tool call s | task done s | pass easy/med/hard | "
            "judge fallbacks |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        diff = r["pass_by_difficulty"]
        lines.append(
            f"| {r['provider']} | {r['n'] if r['n'] is not None else '–'} | {fmt(r['pass_rate'], True)} | "
            f"{fmt(r['turn_take'], True)} | {fmt(r['tool_sel'], True)} | {fmt(r['args'], True)} | "
            f"{fmt(r['response'], True)} | {fmt(r['first_resp_s'])} | {fmt(r['tool_call_s'])} | "
            f"{fmt(r['task_done_s'])} | "
            f"{' / '.join(fmt(diff.get(k), True) for k in ('easy', 'medium', 'hard'))} | "
            f"{r['judge_fallbacks']} |")
    md = "### FDB v3 (tool use), PersonaPlex\n\n" + "\n".join(lines) + "\n"
    (root / "compare.md").write_text(md)
    (root / "compare.json").write_text(json.dumps(rows, indent=1))
    print(md)


if __name__ == "__main__":
    main()
