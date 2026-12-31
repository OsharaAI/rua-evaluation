#!/usr/bin/env python3
"""End-of-turn gate vs the bf16 v6_final baseline: FDB v3 (all-12) and the in-house held-out test.

FDB v3: Pass@1 (paired McNemar vs baseline), Pass@1 by calls needed, failure split, early first calls
(first call before FDB's user_speech_end_rel) and their pass rate, median first-call latency, self-correction clips,
tool F1 / args from compare.md. In-house: paper metrics on the 996 held-out clips (same definitions as
compare_external.py / inhouse_paper.py), paired against bf16; gate counters from the per-clip records."""
import json, glob, math, os, re, statistics as st, sys

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
FDB = PROJECT_ROOT + "/full-duplex-bench"; REP = f"{FDB}/bench_runs/personaplex_v3"
BASE = "pp_v6final_adapter_final_all12"
GATED = ["pp_v6final_eot640_defer_all12", "pp_v6final_eot640_block_all12", "pp_v6final_eot960_defer_all12"]


def mcnemar(b, c):
    t = b + c
    return 1.0 if t == 0 else min(1.0, 2 * sum(math.comb(t, j) for j in range(min(b, c) + 1)) / 2 ** t)


def keyed(lst, k):
    import collections
    c, out = collections.Counter(), {}
    for x in lst:
        sid = x.get(k) or x.get("example_id"); out[(sid, c[sid])] = x; c[sid] += 1
    return out


def load_fdb(p):
    f = f"{REP}/{p}/pass_rate_report.json"
    if not os.path.exists(f):
        return None
    pr = json.load(open(f))
    sc = keyed(pr["scenario_results"], "scenario_id")       # ids repeat across recordings: (id, occurrence)
    lat = keyed(json.load(open(f"{REP}/{p}/latency_report.json"))["per_scenario"], "example_id")
    return pr, sc, lat


def cmp_row(p):
    f = f"{REP}/compare.md"
    if os.path.exists(f):
        for line in open(f):
            if f"| {p} |" in line or f"**{p}**" in line:
                return line.strip()
    return "(not in compare.md)"


out = ["# End-of-turn gate for new tool calls (v6_final bf16)", ""]
b = load_fdb(BASE)
out += ["## FDB v3, all-12", "",
        "| setting | Pass@1 | paired vs bf16 (gated-only / bf16-only, p) | 1 / 2 / 3 calls | wrong tools / args | "
        "early first calls (pass) | later first calls (pass) | median call lat. s | self-corr. pass |",
        "|---|---|---|---|---|---|---|---|---|"]
for p in [BASE] + GATED:
    r = load_fdb(p)
    if r is None:
        out.append(f"| {p} | not run | | | | | | | |"); continue
    pr, sc, lat = r
    ids = sorted(set(sc) & set(b[1]))
    g_only = sum(sc[i]["passed"] and not b[1][i]["passed"] for i in ids)
    b_only = sum(b[1][i]["passed"] and not sc[i]["passed"] for i in ids)
    early, late = [], []
    lats = []
    for i, s in sc.items():
        L = lat.get(i) or {}
        t, e = L.get("first_tool_call_time"), L.get("user_speech_end_rel")
        if t is None or e is None:
            continue
        lats.append(t - e)
        (early if t < e else late).append(s["passed"])
    corr = [s["passed"] for s in sc.values() if "SELF_CORRECTION" in (s.get("disfluency") or [])]
    bn = pr["by_num_tools"]; fb = pr["failure_breakdown"]
    out.append(f"| {p} | {100 * pr['overall_pass_rate']:.1f} | {g_only} / {b_only}, p={mcnemar(g_only, b_only):.3g} | "
               f"{100 * bn.get('1', 0):.1f} / {100 * bn.get('2', 0):.1f} / {100 * bn.get('3', 0):.1f} | "
               f"{fb.get('wrong_tools', 0)} / {fb.get('wrong_arguments', 0)} | {len(early)} ({sum(early)}) | "
               f"{len(late)} ({sum(late)}) | {st.median(lats):.2f} | {sum(corr)}/{len(corr)} |")
out += ["", "compare.md rows (tool F1, args, response quality, turn-take):", ""]
out += [cmp_row(p) for p in [BASE] + GATED]

# ---------------- in-house ----------------
sys.path.insert(0, PROJECT_ROOT + "/nemotron-voicechat/inhouse")
from run_inhouse_vc import clip_rows  # noqa: E402
E = PROJECT_ROOT + "/personaplex-finetuning/eval_outputs"
man = {r["id"]: r for r in clip_rows()}
NOCALL = {"refusal_no_call", "tools_related_no_call", "tools_declared_unused", "chat_no_tools"}


def ld(tag):
    c = {}
    for part in ("v7", "v8new"):
        fs = glob.glob(f"{E}/inhouse_{part}_v6final_{tag}/eval/*/buckets/ALL_data.json")
        if not fs:
            return None
        c.update({x["clip_id"]: x for x in json.load(open(fs[0]))["clips"]})
    return {k: v for k, v in c.items() if k in man}


def metric(C, grp, key):
    xs = [C[i]["metrics"].get(key) for i in C if grp(man[i]["bucket"]) and C[i].get("metrics")]
    xs = [float(x) for x in xs if x is not None]
    return (100 * sum(xs) / len(xs), len(xs)) if xs else (float("nan"), 0)


def paired(A, B, grp, key):
    bb = cc = 0
    for i in A:
        if i in B and grp(man[i]["bucket"]) and A[i].get("metrics") and B[i].get("metrics"):
            x, y = A[i]["metrics"].get(key), B[i]["metrics"].get(key)
            if x is None or y is None:
                continue
            x, y = x >= .5, y >= .5; bb += x and not y; cc += y and not x
    return bb, cc, mcnemar(bb, cc)


M = [("Dec.", lambda b: True, "decision_correct"), ("False", lambda b: b in NOCALL, "fired"),
     ("Fn unseen", lambda b: b == "unseen_tool", "first_function_correct"),
     ("Fn seen", lambda b: b == "seen_tool", "first_function_correct"),
     ("Fn all", lambda b: True, "first_function_correct")]
ours = ld("bf16")
out += ["", "## In-house held-out test (996 clips)", "",
        "| setting | " + " | ".join(m[0] for m in M) + " | Args | paired vs bf16 (gated-only / bf16-only, p) |",
        "|---|" + "---|" * (len(M) + 2)]
for tag in ("bf16", "eot640_defer", "eot640_block"):
    C = ld(tag)
    if C is None:
        out.append(f"| {tag} | not run |"); continue
    cells = [f"{metric(C, g, k)[0]:.1f}" for _, g, k in M]
    args = [C[i]["metrics"].get("args_exact_frac") for i in C if man[i]["category"] == "tool_call" and C[i].get("metrics")]
    args = [a for a in args if a is not None]
    pp = "" if tag == "bf16" else "; ".join(
        f"{n}: {x[0]}/{x[1]} p={x[2]:.3g}" for n, g, k in M for x in [paired(C, ours, g, k)])
    gs = [C[i].get("eot_gate") for i in C if C[i].get("eot_gate")]
    extra = f" (gate: {sum(x['n_blocked'] > 0 for x in gs)} clips blocked, {sum(x['n_forced'] for x in gs)} deferred bursts opened)" if gs else ""
    out.append(f"| {tag}{extra} | " + " | ".join(cells) + f" | {100 * sum(args) / max(1, len(args)):.1f} | {pp} |")
print("\n".join(out))
