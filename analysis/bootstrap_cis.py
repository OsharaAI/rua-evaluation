"""Task 2: 95% bootstrap CIs for v4 vs v5 (paired where the same items are scored).
  A. FDB v3 (tool use): pass rate, tool selection, argument accuracy per scenario; v4 lanes from the
     2026-11-02 run (tool metrics are valid there, only audio metrics were broken).
  B. FDB v1.5 (conversation): appropriate-behaviour rate per subset + macro, tool-call-emitted rate.
  C. In-house tool test: the 202 v4 test clips, v4 step 7832 vs v5 step 2934 (same clips).
Paired bootstrap of the difference: resample item ids, recompute both models on the same ids.
"""
import json, glob, os, random, statistics as st

random.seed(0)
B = 2000
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
FDB = PROJECT_ROOT + "/full-duplex-bench/bench_runs"
PPX = PROJECT_ROOT + "/personaplex-finetuning/runs"


def ci(vals):
    vals = sorted(vals)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def paired(a: dict, b: dict, stat):
    """a, b: id -> value (or list of values). stat(list_of_values) -> number. Returns (a, b, diff, ci_lo, ci_hi)."""
    ids = sorted(set(a) & set(b))
    A = stat([a[i] for i in ids]); Bv = stat([b[i] for i in ids])
    diffs = []
    for _ in range(B):
        s = random.choices(ids, k=len(ids))
        diffs.append(stat([b[i] for i in s]) - stat([a[i] for i in s]))
    lo, hi = ci(diffs)
    return A, Bv, Bv - A, lo, hi, len(ids)


def single(a: dict, stat):
    ids = list(a)
    v = stat([a[i] for i in ids])
    lo, hi = ci([stat([a[i] for i in random.choices(ids, k=len(ids))]) for _ in range(B)])
    return v, lo, hi


mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
mean_nn = lambda xs: mean([x for x in xs if x is not None])
sig = lambda lo, hi: "yes" if lo > 0 or hi < 0 else "no"
pct = lambda x: f"{100*x:.1f}"

out = []
# ---------------- A. FDB v3 ----------------
def v3(provider_dir):
    pr = json.load(open(f"{provider_dir}/pass_rate_report.json"))["scenario_results"]
    ev = json.load(open(f"{provider_dir}/evaluation_report.json"))["scenario_results"]
    # scenario_id repeats (several variants per id): key by order within id
    def keyed(rows):
        seen, outd = {}, {}
        for r in rows:
            k = r["scenario_id"]; seen[k] = seen.get(k, 0) + 1
            outd[f"{k}#{seen[k]}"] = r
        return outd
    pr, ev = keyed(pr), keyed(ev)
    passed = {k: float(r["passed"]) for k, r in pr.items()}
    def m(r, name):
        x = (r.get("metrics") or {}).get(name)
        return x.get("score") if isinstance(x, dict) else None
    tsel = {k: m(r, "tool_selection_acc") for k, r in ev.items()}
    arg = {k: m(r, "argument_acc") for k, r in ev.items()}
    return passed, tsel, arg

pairs = [("domain", "pp_v4_step7832_domain", "pp_v5_step2934_domain"),
         ("all12", "pp_v4_step7832_all12", "pp_v5_step2934_all12"),
         ("opt int8 domain", "pp_v4_step7832_opt_int8_domain", "pp_v5_step2934_opt_int8_domain"),
         ("opt int8 all12", "pp_v4_step7832_opt_int8_all12", "pp_v5_step2934_opt_int8_all12")]
out.append("### A. FDB v3 (tool use): v4 vs v5, paired bootstrap over the same 100 scenarios\n")
out.append("| setup | metric | v4 | v5 | v5 − v4 [95% CI] | real difference? |")
out.append("|---|---|---|---|---|---|")
for name, p4, p5 in pairs:
    a = v3(f"{FDB}/personaplex_v3_20261102_buggy_recording/{p4}")
    b = v3(f"{FDB}/personaplex_v3/{p5}")
    for label, i in (("pass rate", 0), ("tool selection", 1), ("argument acc", 2)):
        A, Bm = a[i], b[i]
        if all(v is None for v in A.values()):
            v, lo, hi = single({k: x for k, x in Bm.items() if x is not None}, mean)
            out.append(f"| {name} | {label} | – (not scored) | {pct(v)} [{pct(lo)}, {pct(hi)}] | – | – |")
            continue
        r = paired(A, Bm, mean_nn)
        out.append(f"| {name} | {label} | {pct(r[0])} | {pct(r[1])} | {r[2]*100:+.1f} [{r[3]*100:+.1f}, {r[4]*100:+.1f}] | {sig(r[3], r[4])} |")

# ---------------- B. FDB v1.5 ----------------
WANT = {"user_interruption": "C_RESPOND", "user_backchannel": "C_RESUME",
        "talking_to_other": "C_RESUME", "background_speech": "C_RESUME"}

def v15(model):
    root = f"{FDB}/personaplex/{model}/fdb"
    sc = sorted(glob.glob(f"{root}/scale_*")) or sorted(glob.glob(f"{root}/base*"))
    d = sc[0]
    app, emit = {}, {}
    for sub, want in WANT.items():
        for sd in glob.glob(f"{d}/{sub}/*/"):
            sid = f"{sub}/{os.path.basename(sd.rstrip('/'))}"
            try:
                lab = json.load(open(f"{sd}/content_tag.json"))["behaviour"]
                lab = lab[0] if isinstance(lab, list) else lab
                app[sid] = float(lab == want)
            except Exception:
                pass
            try:
                g = json.load(open(f"{sd}/gen.json"))
                emit[sid] = float(bool(g.get("output.wav", {}).get("calls")))
            except Exception:
                pass
    return app, emit

def macro(items):
    # items: list of (subset, value)
    by = {}
    for s, v in items:
        by.setdefault(s, []).append(v)
    return mean([mean(v) for v in by.values()])

def to_items(dct):
    return {k: (k.split("/")[0], v) for k, v in dct.items()}

models = ["base", "v4_step7832", "v4_step7832_int8", "v5_step2934", "v5_step2934_int8"]
data = {m: v15(m) for m in models}
out.append("\n### B. FDB v1.5 (conversation): appropriate-behaviour macro and tool-call-emitted rate, 95% bootstrap CI\n")
out.append("| model | n | macro [95% CI] | tool call emitted in plain chat [95% CI] |")
out.append("|---|---|---|---|")
for m in models:
    app, emit = data[m]
    v, lo, hi = single(to_items(app), macro)
    e, elo, ehi = single(emit, mean) if emit else (float("nan"),) * 3
    out.append(f"| {m} | {len(app)} | {v:.3f} [{lo:.3f}, {hi:.3f}] | {pct(e)}% [{pct(elo)}, {pct(ehi)}] |")
out.append("\n| comparison (paired over the same samples) | macro diff [95% CI] | real? | tool-call-emitted diff [95% CI] | real? |")
out.append("|---|---|---|---|---|")
for a, b in [("base", "v5_step2934"), ("v4_step7832", "v5_step2934"), ("v4_step7832_int8", "v5_step2934_int8"), ("base", "v4_step7832")]:
    r = paired(to_items(data[a][0]), to_items(data[b][0]), macro)
    e = paired(data[a][1], data[b][1], mean)
    out.append(f"| {b} − {a} | {r[2]:+.3f} [{r[3]:+.3f}, {r[4]:+.3f}] | {sig(r[3], r[4])} | {e[2]*100:+.1f} [{e[3]*100:+.1f}, {e[4]*100:+.1f}] | {sig(e[3], e[4])} |")

# ---------------- C. In-house 202 clips ----------------
def clips(path):
    c = json.load(open(path))["generation"]["clips"]
    return {x["clip_id"]: x for x in c}
c4 = clips(f"{PPX}/toolcalling_v4/eval/step007832_epoch02/detail.json")
c5 = clips(f"{PPX}/toolcalling_v5/eval/step002934_epoch02/detail.json")
ids = set(c4) & set(c5)
def metric(c, key, cat=None):
    return {i: c[i]["metrics"].get(key) for i in ids if (cat is None or c[i]["category"] == cat)
            and c[i]["metrics"].get(key) is not None}
out.append(f"\n### C. In-house tool test, the same {len(ids)} v4 test clips: v4 step 7832 vs v5 step 2934 (paired)\n")
out.append("| metric | v4 | v5 | v5 − v4 [95% CI] | real? |")
out.append("|---|---|---|---|---|")
keys = sorted(next(iter(c5.values()))["metrics"].keys())
for key, cat, label in [("first_function_correct", "tool_call", "right function (tool clips)"),
                        ("args_exact_frac", "tool_call", "exact args (tool clips)"),
                        ("valid_json_rate", "tool_call", "valid JSON (tool clips)"),
                        ("fired", "no_tools", "wrong call on no-tool clips"),
                        ("decision_correct", None, "call/no-call decision right")]:
    a, b = metric(c4, key, cat), metric(c5, key, cat)
    if not a or not b:
        out.append(f"| {label} | – | – | key {key} missing (have: {', '.join(keys)}) | – |"); continue
    a = {k: float(v) for k, v in a.items()}; b = {k: float(v) for k, v in b.items()}
    r = paired(a, b, mean)
    out.append(f"| {label} (n={r[5]}) | {pct(r[0])} | {pct(r[1])} | {r[2]*100:+.1f} [{r[3]*100:+.1f}, {r[4]*100:+.1f}] | {sig(r[3], r[4])} |")

print("\n".join(out))
