"""Other native full-duplex tool callers (VoiceChat, Duopra) vs PersonaPlex-Tools bf16 on the audited in-house test.

Same held-out clips, metric definitions and groups as inhouse_paper.py; external per-clip records come from
  eval_outputs/inhouse_voicechat/clips/*.json  (nemotron-voicechat/inhouse/run_inhouse_vc.py, all 996 clips)
  eval_outputs/inhouse_duopra/clips/*.json     (duopra/inhouse/run_inhouse_duopra.py, clips with <= 8 tools)
Two comparison sets: ALL (996 held-out clips) and LE8 (clips declaring <= 8 tools, where Duopra sees every tool).
Every system is compared with ours paired on the clips both have (McNemar, exact two-sided).
Writes eval_outputs/inhouse_external/compare.json and compare.md."""
import json, glob, os, math, sys
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
P = PROJECT_ROOT + "/personaplex-finetuning"; E = f"{P}/eval_outputs"
sys.path.insert(0, PROJECT_ROOT + "/nemotron-voicechat/inhouse")
from run_inhouse_vc import clip_rows, split_prompt, _score_generation  # noqa: E402

man = {r["id"]: r for r in clip_rows()}                       # 996 held-out clips
ntools = {}
for i, r in man.items():
    ntools[i] = len(split_prompt(json.load(open(os.path.splitext(r["path"])[0] + ".json")).get("system", "") or "")[1])


def load_ours(a, b):
    def ld(d):
        f = glob.glob(f"{E}/{d}/eval/*/buckets/ALL_data.json")[0]
        return {c["clip_id"]: c for c in json.load(open(f))["clips"]}
    c = ld(a); c.update(ld(b))
    return {k: v for k, v in c.items() if k in man}


def load_ext(d):
    """External records, RESCORED here with the eval's category (run-time records before the category fix used
    the manifest label); calls/answer are taken as stored."""
    out = {}
    for f in glob.glob(f"{E}/{d}/clips/*.json"):
        r = json.load(open(f))
        i = r.get("clip_id")
        if i not in man:
            continue
        if r.get("metrics") is not None:
            r["category"] = man[i]["category"]
            r["metrics"] = _score_generation(r["category"], r["reference_actions"], r["calls"], r.get("answer", ""), [], [])
        out[i] = r
    return out


R = {"ours": load_ours("inhouse_v7_v6final_bf16", "inhouse_v8new_v6final_bf16"),
     "voicechat": load_ext("inhouse_voicechat"), "duopra": load_ext("inhouse_duopra")}
NOCALL = {"refusal_no_call", "tools_related_no_call", "tools_declared_unused", "chat_no_tools"}
GROUPS = {"all": lambda b: True, "nocall": lambda b: b in NOCALL,
          "refusal_no_call": lambda b: b == "refusal_no_call",
          "nocall_excl_refusal": lambda b: b in NOCALL - {"refusal_no_call"},
          "unseen_tool": lambda b: b == "unseen_tool", "seen_tool": lambda b: b == "seen_tool",
          "clarify_fam": lambda b: b in ("clarify", "clarify_partial", "clarify_second_call"),
          "multi_tool": lambda b: b == "multi_tool"}
METRICS = ["all.decision_correct", "nocall.fired", "refusal_no_call.fired", "nocall_excl_refusal.fired",
           "unseen_tool.first_function_correct", "seen_tool.first_function_correct", "all.first_function_correct",
           "all.args_exact_frac", "clarify_fam.first_function_correct", "all.valid_json_rate", "all.n_toolcall_bursts"]


def v(c, k):
    m = c.get("metrics") or {}
    x = m.get(k)
    return None if x is None else float(x)


def wilson(p, n):
    p /= 100; z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def stat(m, ids, key):
    g, k = key.split(".")
    xs = [v(R[m][i], k) for i in ids if i in R[m] and GROUPS[g](man[i]["bucket"])]
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    val = sum(xs) / len(xs)
    if k == "n_toolcall_bursts":
        return {"v": round(val, 2), "n": len(xs)}
    out = {"v": round(100 * val, 1), "n": len(xs)}
    if k not in ("args_exact_frac", "valid_json_rate"):
        out["ci"] = wilson(out["v"], len(xs))
    return out


def mcn(A, B, ids, key):
    g, k = key.split(".")
    b = c = n = 0
    for i in ids:
        if i not in R[A] or i not in R[B] or not GROUPS[g](man[i]["bucket"]):
            continue
        x, y = v(R[A][i], k), v(R[B][i], k)
        if x is None or y is None:
            continue
        n += 1; x, y = x >= .5, y >= .5; b += x and not y; c += y and not x
    t = b + c
    p = 1.0 if t == 0 else min(1.0, 2 * sum(math.comb(t, j) for j in range(min(b, c) + 1)) / 2 ** t)
    return {"n": n, "A_only": b, "B_only": c, "p": float(f"{p:.3g}")}


held = sorted(man)
SETS = {"ALL": held, "LE8": [i for i in held if ntools[i] <= 8]}
out = {"n_clips": {s: len(ids) for s, ids in SETS.items()},
       "coverage": {m: {s: sum(i in R[m] and (R[m][i].get("metrics") is not None) for i in ids)
                        for s, ids in SETS.items()} for m in R},
       "errors": {m: sum(1 for x in R[m].values() if x.get("metrics") is None) for m in R},
       "models": {}, "paired_vs_ours": {}}
for s, ids in SETS.items():
    for m in R:
        out["models"].setdefault(m, {})[s] = {k: stat(m, ids, k) for k in METRICS}
    for m in ("voicechat", "duopra"):
        out["paired_vs_ours"].setdefault(m, {})[s] = {
            k: mcn("ours", m, ids, k) for k in METRICS
            if k.split(".")[1] in ("decision_correct", "fired", "first_function_correct")}
os.makedirs(f"{E}/inhouse_external", exist_ok=True)
json.dump(out, open(f"{E}/inhouse_external/compare.json", "w"), indent=1)

lines = ["# In-house held-out test: other native full-duplex tool callers vs PersonaPlex-Tools (bf16)", "",
         f"clips: {out['n_clips']}  coverage (scored clips): {out['coverage']}  errors: {out['errors']}", ""]
for s in SETS:
    lines += [f"## {s} ({len(SETS[s])} clips)", "", "| metric | " + " | ".join(R) + " |", "|---|" + "---|" * len(R)]
    for k in METRICS:
        cells = []
        for m in R:
            x = out["models"][m][s][k]
            cells.append("–" if x is None else f"{x['v']} (n={x['n']})")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines.append("")
    for m in ("voicechat", "duopra"):
        pr = out["paired_vs_ours"][m][s]
        lines.append(f"paired ours vs {m} [{s}]: " + "; ".join(
            f"{k}: ours-only {x['A_only']} / {m}-only {x['B_only']} (n={x['n']}, p={x['p']})" for k, x in pr.items()))
    lines.append("")
open(f"{E}/inhouse_external/compare.md", "w").write("\n".join(lines))
print("\n".join(lines))
