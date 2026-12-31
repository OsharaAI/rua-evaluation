"""Paper numbers on the audited in-house test (inhouse_v7 minus parallel + inhouse_v8 new), held-out stratum only.
Same clip loading as dataset/inhouse_v8/merge_eval.py. Writes inhouse_paper.json next to the merged report."""
import json, glob, os, math, collections
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
P = PROJECT_ROOT + "/personaplex-finetuning"; E = f"{P}/eval_outputs"
MODELS = {"bf16": ("inhouse_v7_v6final_bf16", "inhouse_v8new_v6final_bf16"),
          "int8": ("inhouse_v7_v6final_int8_opt", "inhouse_v8new_v6final_int8_opt"),
          "fp8": ("inhouse_v7_v6final_fp8_opt", "inhouse_v8new_v6final_fp8_opt"),
          "gate16": ("inhouse_v7_v6final_step16648", "inhouse_v8new_v6final_step16648"),
          "klvan": ("inhouse_v7_kl_vanilla_step16648", "inhouse_v8new_kl_vanilla_step16648"),
          "nokl": ("inhouse_v7_no_kl_step16648", "inhouse_v8new_no_kl_step16648"),
          "toolonly": ("inhouse_v7_tool_only_step16648", "inhouse_v8new_tool_only_step16648"),
          "densetext": ("inhouse_v7_dense_text_step16648", "inhouse_v8new_dense_text_step16648"),
          "denserand": ("inhouse_v7_dense_randinit_step7832", "inhouse_v8new_dense_randinit_step7832")}
man = {}
for f in ("inhouse_v7/test.jsonl", "inhouse_v8/test_new.jsonl"):
    for l in open(f"{P}/dataset/{f}"):
        r = json.loads(l); man[os.path.basename(r["path"])[:-4]] = r
par = set(json.loads(l)["path"].split("/")[-1][:-4] for l in open(f"{P}/dataset/inhouse_v8/test.jsonl") if json.loads(l).get("parallel"))
def load(d):
    fs = glob.glob(f"{E}/{d}/eval/*/buckets/ALL_data.json"); assert fs, d
    return {c["clip_id"]: c for c in json.load(open(fs[0]))["clips"]}
R = {}
for m, (a, b) in MODELS.items():
    c = {k: v for k, v in load(a).items() if k not in par}; c.update(load(b)); R[m] = c
ids_all = sorted(R["bf16"]); assert all(sorted(R[m]) == ids_all for m in R), "clip sets differ"
held = [i for i in ids_all if man[i]["stratum"] == "unseen"]
NOCALL = {"refusal_no_call", "tools_related_no_call", "tools_declared_unused", "chat_no_tools"}
GROUPS = {"all": lambda b: True, "nocall": lambda b: b in NOCALL, "nocall_excl_refusal": lambda b: b in NOCALL - {"refusal_no_call"},
          "refusal_no_call": lambda b: b == "refusal_no_call", "unseen_tool": lambda b: b == "unseen_tool", "seen_tool": lambda b: b == "seen_tool",
          "clarify_fam": lambda b: b in ("clarify", "clarify_partial", "clarify_second_call"),
          "decline_fam": lambda b: b in ("refusal_after_call", "refusal_no_call"),
          "talk_after_call": lambda b: b == "talk_after_call", "interrupt_on_result": lambda b: b == "interrupt_on_result"}
def v(c, k):
    x = (c.get("metrics") or {}).get(k); return None if x is None else float(x)
def mean(m, ids, k):
    xs = [v(R[m][i], k) for i in ids]; xs = [x for x in xs if x is not None]
    return (round(100 * sum(xs) / len(xs), 1), len(xs)) if xs else (None, 0)
def wilson(p, n):
    p /= 100; z = 1.96; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(100*(c-h), 1), round(100*(c+h), 1)]
def mcn(A, B, ids, k):
    b = c = 0
    for i in ids:
        x, y = v(R[A][i], k), v(R[B][i], k)
        if x is None or y is None: continue
        x, y = x >= .5, y >= .5; b += x and not y; c += y and not x
    n = b + c; p = 1.0 if n == 0 else min(1.0, 2*sum(math.comb(n, j) for j in range(min(b, c)+1)) / 2**n)
    return {"A_only": b, "B_only": c, "p": float(f"{p:.3g}")}
out = {"n_heldout": len(held), "n_all": len(ids_all), "models": {}, "paired": {}}
for m in R:
    d = {}
    for gname, f in GROUPS.items():
        ids = [i for i in held if f(man[i]["bucket"])]
        for k in ("decision_correct", "fired", "first_function_correct", "args_exact_frac"):
            val, n = mean(m, ids, k)
            if val is not None:
                d[f"{gname}.{k}"] = {"v": val, "n": n, **({"ci": wilson(val, n)} if k != "args_exact_frac" else {})}
    out["models"][m] = d
PAIRS = [("bf16", "int8"), ("bf16", "fp8"), ("gate16", "nokl"), ("gate16", "klvan"), ("gate16", "toolonly"),
         ("gate16", "densetext"), ("gate16", "denserand"), ("bf16", "gate16")]
for A, B in PAIRS:
    pr = {}
    for gname, k in [("all", "decision_correct"), ("nocall", "fired"), ("unseen_tool", "first_function_correct"),
                     ("seen_tool", "first_function_correct"), ("unseen_tool", "decision_correct"), ("clarify_fam", "first_function_correct"),
                     ("decline_fam", "decision_correct"), ("all", "first_function_correct")]:
        ids = [i for i in held if GROUPS[gname](man[i]["bucket"])]; pr[f"{gname}.{k}"] = mcn(A, B, ids, k)
    out["paired"][f"{A}:{B}"] = pr
json.dump(out, open(f"{E}/inhouse_v8_merged/inhouse_paper.json", "w"), indent=1)
keys = ["all.decision_correct", "nocall.fired", "nocall_excl_refusal.fired", "refusal_no_call.fired", "unseen_tool.first_function_correct",
        "seen_tool.first_function_correct", "all.args_exact_frac", "clarify_fam.first_function_correct", "decline_fam.decision_correct",
        "talk_after_call.first_function_correct", "interrupt_on_result.first_function_correct"]
print("held-out", len(held), "of", len(ids_all))
print("model     " + " ".join(k.split(".")[0][:9].rjust(9) for k in keys))
for m, d in out["models"].items():
    print(m.ljust(10) + " ".join(str(d.get(k, {}).get("v")).rjust(9) for k in keys))
print("n         " + " ".join(str(out["models"]["bf16"].get(k, {}).get("n")).rjust(9) for k in keys))
for pk, pr in out["paired"].items():
    print(pk, {k: (x["A_only"], x["B_only"], x["p"]) for k, x in pr.items()})
