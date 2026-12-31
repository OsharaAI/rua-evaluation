"""Task 1: FDB v3 latency measured from the end of the user's speech, ignoring the opening greeting.
FDB's own latency stats drop every clip where the agent spoke before the user finished; PersonaPlex
greets at t~0 in ~99% of clips, so those stats rest on 0-1 clips. Here, per clip:
  greeting      agent's first word starts before the user's first word
  resp_latency  start of the first agent word at/after user_speech_end_rel, minus user_speech_end_rel
  tool_latency  first_tool_call_time - user_speech_end_rel (from FDB's own latency_report; <0 = called early)
Output: markdown table on stdout.
"""
import json, glob, os, random, statistics as st, sys

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
FDB = PROJECT_ROOT + "/full-duplex-bench"
DATA = f"{FDB}/data/fdb_dataset/v3.0"
REP = f"{FDB}/bench_runs/personaplex_v3"
PROVIDERS = ["pp_v5_step2934_domain", "pp_v5_step2934_all12",
             "pp_v5_step2934_opt_int8_domain", "pp_v5_step2934_opt_int8_all12"]
B = 2000
random.seed(0)


def boot_median(xs):
    if len(xs) < 2:
        return None, None
    ms = sorted(st.median(random.choices(xs, k=len(xs))) for _ in range(B))
    return ms[int(0.025 * B)], ms[int(0.975 * B)]


def boot_prop(flags):
    n = len(flags)
    if not n:
        return None, None
    ms = sorted(sum(random.choices(flags, k=n)) / n for _ in range(B))
    return ms[int(0.025 * B)], ms[int(0.975 * B)]


def fmt_med(xs):
    if not xs:
        return "–"
    lo, hi = boot_median(xs)
    return f"{st.median(xs):.2f} [{lo:.2f}, {hi:.2f}]" if lo is not None else f"{st.median(xs):.2f}"


def fmt_prop(flags):
    if not flags:
        return "–"
    lo, hi = boot_prop(flags)
    return f"{100*sum(flags)/len(flags):.0f}% [{100*lo:.0f}, {100*hi:.0f}]"


rows = []
for p in PROVIDERS:
    lat = json.load(open(f"{REP}/{p}/latency_report.json"))
    tool_by_scn = {}
    for s in lat.get("per_scenario", []):
        sid = s.get("scenario_id") or s.get("pid") or s.get("example_id")
        tool_by_scn.setdefault(sid, []).append(s)
    greet, resp, no_reply, tool, early = [], [], [], [], []
    files = glob.glob(f"{DATA}/**/result_{p}.json", recursive=True)
    for f in files:
        d = json.load(open(f))
        end = d.get("user_speech_end_rel")
        a = [c for c in d.get("asr_chunks", []) if c.get("timestamp") and c["timestamp"][0] is not None]
        u = [c for c in d.get("input_asr_chunks", []) if c.get("timestamp") and c["timestamp"][0] is not None]
        if end is None:
            continue
        if a and u:
            greet.append(a[0]["timestamp"][0] < u[0]["timestamp"][0])
        after = [c["timestamp"][0] for c in a if c["timestamp"][0] >= end - 0.05]
        if after and after[0] - end <= 10:
            resp.append(max(0.0, after[0] - end)); no_reply.append(False)
        else:
            no_reply.append(True)
    for s in lat.get("per_scenario", []):
        t, e = s.get("first_tool_call_time"), s.get("user_speech_end_rel")
        if isinstance(t, (int, float)) and isinstance(e, (int, float)):
            tool.append(t - e); early.append(t < e)
    rows.append((p, len(files), fmt_prop(greet), fmt_med(resp), fmt_prop(no_reply),
                 len(tool), fmt_med(tool), fmt_prop(early)))

print("### FDB v3 latency from the end of the user's speech (median [95% bootstrap CI])\n")
print("| provider | clips | greets first | response latency s | no reply within 10 s | clips with a call | tool-call latency s | call before user finished |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
print("\nResponse latency: first agent word at or after the user's last word (greeting ignored). "
      "Tool-call latency: first call minus the user's speech end; negative = called before the user finished.")
