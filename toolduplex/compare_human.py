"""Human-read subset scoring: PersonaPlex-Tools (bf16, int8), VoiceChat, Duopra on the 200 human
clips, plus the synthetic-audio control on the SAME 200 clip_ids. Same metric defs / groups as
compare_external.py. Writes human_v1/compare_human.{json,md}."""
import json, glob, os, math, sys

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
P = PROJECT_ROOT + "/personaplex-finetuning"
E = P + "/eval_outputs"
H = PROJECT_ROOT + "/human_read_subset"
DS = P + "/dataset"

HUMAN_IDS = set(json.loads(l)["path"].split("/")[-1][:-4]
                for l in open(H + "/human_v1/test_human.jsonl"))

man = {}
for mf in (DS + "/inhouse_v7/test.jsonl", DS + "/inhouse_v8/test_new.jsonl"):
    if os.path.exists(mf):
        for l in open(mf):
            r = json.loads(l)
            man[os.path.basename(r["path"])[:-4]] = r

sys.path.insert(0, PROJECT_ROOT + "/nemotron-voicechat/inhouse")
try:
    from run_inhouse_vc import split_prompt, _score_generation
    HAVE_VC = True
except Exception as e:
    HAVE_VC = False
    print("WARN: run_inhouse_vc import failed; baseline rescoring / LE8-by-tools disabled:", e)


def ntools(cid):
    if not HAVE_VC:
        return 0
    sc = os.path.splitext(man[cid]["path"])[0] + ".json"
    try:
        return len(split_prompt(json.load(open(sc)).get("system", "") or "")[1])
    except Exception:
        return 0


def load_ours(*dirs):
    c = {}
    for d in dirs:
        g = glob.glob(E + "/" + d + "/eval/*/buckets/ALL_data.json")
        if g:
            for cl in json.load(open(g[0]))["clips"]:
                c[cl["clip_id"]] = cl
    return {k: v for k, v in c.items() if k in HUMAN_IDS}


def load_ext(d):
    out = {}
    for f in glob.glob(E + "/" + d + "/clips/*.json"):
        r = json.load(open(f))
        i = r.get("clip_id")
        if i not in HUMAN_IDS:
            continue
        if HAVE_VC and r.get("metrics") is not None:
            r["category"] = man[i]["category"]
            r["metrics"] = _score_generation(r["category"], r["reference_actions"],
                                              r["calls"], r.get("answer", ""), [], [])
        out[i] = r
    return out


NOCALL = {"refusal_no_call", "tools_related_no_call", "tools_declared_unused", "chat_no_tools"}
GROUPS = {"all": lambda b: True, "nocall": lambda b: b in NOCALL,
          "unseen_tool": lambda b: b == "unseen_tool", "seen_tool": lambda b: b == "seen_tool",
          "clarify_fam": lambda b: b in ("clarify", "clarify_partial", "clarify_second_call")}
METRICS = ["all.decision_correct", "nocall.fired", "unseen_tool.first_function_correct",
           "seen_tool.first_function_correct", "all.first_function_correct",
           "all.args_exact_frac", "clarify_fam.first_function_correct"]


def v(c, k):
    m = c.get("metrics") or {}
    x = m.get(k)
    return None if x is None else float(x)


def wilson(p, n):
    p /= 100; z = 1.96; d = 1 + z * z / n
    cc = (p + z * z / (2 * n)) / d
    hh = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (cc - hh), 1), round(100 * (cc + hh), 1)]


def stat(R, m, ids, key):
    g, k = key.split(".")
    xs = [v(R[m][i], k) for i in ids if i in R[m] and GROUPS[g](man[i]["bucket"])]
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    out = {"v": round(100 * sum(xs) / len(xs), 1), "n": len(xs)}
    if k != "args_exact_frac":
        out["ci"] = wilson(out["v"], len(xs))
    return out


def mcn(R, A, B, ids, key):
    g, k = key.split(".")
    b = c = n = 0
    for i in ids:
        if i not in R[A] or i not in R[B] or not GROUPS[g](man[i]["bucket"]):
            continue
        x, y = v(R[A][i], k), v(R[B][i], k)
        if x is None or y is None:
            continue
        n += 1; x, y = x >= .5, y >= .5
        b += x and not y; c += y and not x
    t = b + c
    p = 1.0 if t == 0 else min(1.0, 2 * sum(math.comb(t, j) for j in range(min(b, c) + 1)) / 2 ** t)
    return {"n": n, "A_only": b, "B_only": c, "p": float("%.3g" % p)}


def seen_minus_unseen(R, m, ids):
    s = stat(R, m, ids, "seen_tool.first_function_correct")
    u = stat(R, m, ids, "unseen_tool.first_function_correct")
    return None if not s or not u else round(s["v"] - u["v"], 1)


def build_R(cond):
    if cond == "human":
        d = {"ours_bf16": load_ours("human_v6final_bf16"),
             "ours_int8": load_ours("human_v6final_int8"),
             "voicechat": load_ext("human_voicechat"),
             "duopra": load_ext("human_duopra")}
    else:
        d = {"ours_bf16": load_ours("inhouse_v7_v6final_bf16", "inhouse_v8new_v6final_bf16"),
             "ours_int8": load_ours("inhouse_v7_v6final_int8_opt", "inhouse_v8new_v6final_int8_opt"),
             "voicechat": load_ext("inhouse_voicechat"),
             "duopra": load_ext("inhouse_duopra")}
    return {k: v for k, v in d.items() if v}


ALL = sorted(HUMAN_IDS)
LE8 = [i for i in ALL if ntools(i) <= 8] if HAVE_VC else ALL
PAIR_KEYS = ("decision_correct", "fired", "first_function_correct")
out = []
for cond in ("human", "synthetic"):
    R = build_R(cond)
    out.append("# %s audio - 200-clip human subset" % cond.upper())
    out.append("models present: " + ", ".join("%s:%d" % (m, len(R[m])) for m in R))
    for setname, ids in (("ALL(200)", ALL), ("LE8", LE8)):
        out.append("\n## %s  (%d clips)" % (setname, len(ids)))
        out.append("| metric | " + " | ".join(R) + " |")
        out.append("|---|" + "---|" * len(R))
        for key in METRICS:
            cells = []
            for m in R:
                x = stat(R, m, ids, key)
                cells.append("-" if not x else "%s (n=%d)" % (x["v"], x["n"]))
            out.append("| " + key + " | " + " | ".join(cells) + " |")
        smu = [("-" if seen_minus_unseen(R, m, ids) is None else str(seen_minus_unseen(R, m, ids))) for m in R]
        out.append("| seen-unseen | " + " | ".join(smu) + " |")
        if "ours_bf16" in R:
            for m in R:
                if m == "ours_bf16":
                    continue
                parts = []
                for key in METRICS:
                    if key.split(".")[1] in PAIR_KEYS:
                        mc = mcn(R, "ours_bf16", m, ids, key)
                        parts.append("%s p=%s" % (key.split(".")[1], mc["p"]))
                out.append("paired ours_bf16 vs %s: %s" % (m, "; ".join(parts)))
    out.append("")
open(H + "/human_v1/compare_human.md", "w").write("\n".join(out))
print("\n".join(out))
