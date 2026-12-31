"""Side-by-side FDB v1.5 (+ tool-call eval) table for models benchmarked by bench_personaplex.sh.

Each <root>/<name> is one bench_personaplex.sh output: fdb/base_personaplex (plain PersonaPlex) or
fdb/scale_1.00 (adapter as trained), plus tool/ for adapters. Metrics come from aggregate_sweep.

    python sweep_tools/compare_models.py --root bench_runs/personaplex base v4_step4895 v4_step7832
Writes <root>/compare.md and <root>/compare.json.
"""
import argparse
import glob
import json
import os

from aggregate_sweep import DESIRED, SUBSETS, fdb_dir_metrics, fmt, tool_metrics


def model_metrics(d):
    fdb_dirs = sorted(glob.glob(os.path.join(d, "fdb", "*")))
    fdb = fdb_dir_metrics(fdb_dirs[0]) if fdb_dirs else {}
    tool = tool_metrics(d)
    return {"fdb_dir": fdb_dirs[0] if fdb_dirs else None, "fdb": fdb or {},
            "tool": next(iter(tool.values()), None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    M = {n: model_metrics(os.path.join(a.root, n)) for n in a.names}

    L = ["### FDB v1.5: share of samples with the desired behaviour (judge labels)\n",
         "| model | " + " | ".join(f"{s} ({DESIRED[s][2:]})" for s in SUBSETS) + " | macro |",
         "|---" * (len(SUBSETS) + 2) + "|"]
    for n, m in M.items():
        f = m["fdb"]
        L.append(f"| {n} | " + " | ".join(fmt((f.get(s) or {}).get("appropriate")) for s in SUBSETS)
                 + f" | {fmt((f.get('_overall') or {}).get('appropriate_macro'))} |")

    L += ["\n### FDB v1.5: timing and speech (mean over subsets)\n",
          "| model | resp. latency s | stop latency s (UI) | UTMOSv2 post | UTMOSv2 clean | silent output | tool-call emitted |",
          "|---|---|---|---|---|---|---|"]
    for n, m in M.items():
        o = m["fdb"].get("_overall") or {}
        L.append(f"| {n} | {fmt(o.get('resp_latency'), 2)} | {fmt(o.get('stop_latency_ui'), 2)} | "
                 f"{fmt(o.get('utmosv2_post'), 2)} | {fmt(o.get('utmosv2_clean'), 2)} | "
                 f"{fmt(o.get('silent_rate'), 2)} | {fmt(o.get('spurious_toolcall'), 2)} |")

    L += ["\n### Tool-call eval (adapters only; mean of seeds)\n",
          "| model | gen score | decision | called on tool clips | false call on no-tool clips | valid JSON | correct fn | exact args |",
          "|---|---|---|---|---|---|---|---|"]
    for n, m in M.items():
        t = m["tool"]
        if t:
            L.append(f"| {n} | {fmt(t['generation_score'])} | {fmt(t['decision_correct'])} | "
                     f"{fmt(t['tool_clip_fired'])} | {fmt(t['no_tool_false_call'])} | {fmt(t['valid_json'])} | "
                     f"{fmt(t['function_correct'])} | {fmt(t['args_exact'])} |")
        else:
            L.append(f"| {n} | – | – | – | – | – | – | – |")

    out = "\n".join(L)
    print(out)
    with open(os.path.join(a.root, "compare.md"), "w") as f:
        f.write(out + "\n")
    with open(os.path.join(a.root, "compare.json"), "w") as f:
        json.dump(M, f, indent=1)


if __name__ == "__main__":
    main()
