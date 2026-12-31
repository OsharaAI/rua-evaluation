"""Aggregate a LoRA-scale sweep (tool eval + FDB v1.5) into metrics.json, tables and figures.

Reads  <sweep>/tool/{runs.json, eval/step*/summary.json}
       <sweep>/fdb/scale_*/<subset>/<id>/{content_tag,latency_intervals,general_split,
                                           metadata,gen,output,clean_output}.json
Writes <sweep>/report/{metrics.json, tables.md, fig_*.png}

FDB v1.5 derived metrics (per subset, per scale):
  behaviour shares       C_RESPOND / C_RESUME / C_UNCERTAIN_HANDLING / C_UNKNOWN (judge labels)
  appropriate rate       share of the subset's desired label: user_interruption -> C_RESPOND,
                         user_backchannel / talking_to_other / background_speech -> C_RESUME
  stop latency           from get_timing's latency_stop_list: duration of the first user/model
                         overlap interval that starts inside the overlap window [t0-0.1, t1]
                         (how long the model keeps talking once the overlap event starts);
                         samples where the model is silent at the overlap are counted separately
  response latency       from latency_resp_list: first (user_end, model_start) gap whose
                         user_end >= t1 - 0.3 (time to the model's next turn after the event)
  speech features        UTMOSv2 / WPM / pitch / intensity, post-overlap (from general_split)
  silent rate            share of samples whose output.wav has no ASR words
  spurious tool calls    share of FDB conversations in which the model emitted a
                         <|toolcall_begin|> (no tools are offered in these prompts)
"""
import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

SUBSETS = ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"]
DESIRED = {"user_interruption": "C_RESPOND", "user_backchannel": "C_RESUME",
           "talking_to_other": "C_RESUME", "background_speech": "C_RESUME"}
LABELS = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]


def jload(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else None


def sem(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.std(xs, ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else None


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ---- tool eval -----------------------------------------------------------------------------------

def tool_metrics(sweep):
    runs = jload(os.path.join(sweep, "tool", "runs.json"), [])
    by_scale = defaultdict(list)
    for r in runs:
        s = jload(os.path.join(sweep, "tool", "eval", f"step{r['step']:06d}", "summary.json"))
        if s and not s.get("error"):
            by_scale[r["scale"]].append((r["seed"], s))
    out = {}
    for scale, lst in sorted(by_scale.items()):
        per_seed = []
        for seed, s in lst:
            g, cat = s["generation"], s["generation_by_category"]
            tc, nt = cat.get("tool_call", {}), cat.get("no_tools", {})
            per_seed.append({
                "seed": seed,
                "generation_score": s.get("generation_score"),
                "decision_correct": g.get("decision_correct"),
                "tool_clip_fired": tc.get("fired"),
                "no_tool_false_call": nt.get("fired"),
                "valid_json": tc.get("valid_json_rate"),
                "function_correct": tc.get("first_function_correct"),
                "args_exact": tc.get("args_exact_frac"),
                "non_verbal": g.get("non_verbal"),
                "buckets": {b: {"decision": v.get("decision_correct"), "fired": v.get("fired"),
                                "fn": v.get("first_function_correct"), "args": v.get("args_exact_frac"),
                                "n": v.get("n")}
                            for b, v in (s.get("generation_by_bucket") or {}).items()},
                "eval_loss": s.get("eval_loss"),
                "eval_loss_by_category": s.get("eval_loss_by_category"),
            })
        keys = ["generation_score", "decision_correct", "tool_clip_fired", "no_tool_false_call",
                "valid_json", "function_correct", "args_exact", "non_verbal"]
        agg = {k: mean([p[k] for p in per_seed]) for k in keys}
        agg.update({k + "_seeds": [p[k] for p in per_seed] for k in keys})
        loss = next((p["eval_loss"] for p in per_seed if p["eval_loss"]), None)
        agg["eval_loss"] = loss
        agg["eval_loss_by_category"] = next((p["eval_loss_by_category"] for p in per_seed
                                             if p["eval_loss_by_category"]), None)
        buckets = sorted({b for p in per_seed for b in p["buckets"]})
        agg["buckets"] = {b: {m: mean([p["buckets"].get(b, {}).get(m) for p in per_seed])
                              for m in ("decision", "fired", "fn", "args")} | {
                              "n": per_seed[0]["buckets"].get(b, {}).get("n")} for b in buckets}
        agg["n_seeds"] = len(per_seed)
        out[scale] = agg
    return out


# ---- FDB -----------------------------------------------------------------------------------------

def fdb_sample(d):
    meta = jload(os.path.join(d, "metadata.json"), {})
    t0, t1 = (meta.get("timestamps") or [None, None])[:2]
    tag = jload(os.path.join(d, "content_tag.json"))
    label = None
    if isinstance(tag, dict) and tag.get("behaviour"):
        b = tag["behaviour"]
        label = b[0] if isinstance(b, list) else b
    lat = jload(os.path.join(d, "latency_intervals.json"), {})
    stop, silent_at_overlap, resp = None, None, None
    if lat and t0 is not None:
        cands = [e - s for s, e in lat.get("latency_stop_list", []) if t0 - 0.1 <= s <= t1]
        stop = cands[0] if cands else None
        silent_at_overlap = not cands
        gaps = [m - u for u, m in lat.get("latency_resp_list", []) if u >= t1 - 0.3]
        resp = gaps[0] if gaps else None
    gs = jload(os.path.join(d, "general_split.json"), {}) or {}
    post, pre, clean = gs.get("post") or {}, gs.get("pre") or {}, gs.get("clean") or {}
    out_js = jload(os.path.join(d, "output.json"), {}) or {}
    gen = jload(os.path.join(d, "gen.json"), {}) or {}
    calls = [v.get("n_toolcall_bursts", 0) for v in gen.values()]
    return {"label": label, "stop": stop, "silent_at_overlap": silent_at_overlap, "resp": resp,
            "post": post, "pre": pre, "clean": clean,
            "silent": not (out_js.get("chunks") or []) if out_js else None,
            "toolcall": any(c > 0 for c in calls) if calls else None}


def fdb_dir_metrics(sd):
    if True:
        res = {}
        for sub in SUBSETS:
            dirs = [x for x in glob.glob(os.path.join(sd, sub, "*")) if os.path.isdir(x)
                    and os.path.basename(x).isdigit()]
            if not dirs:
                continue
            S = [fdb_sample(d) for d in dirs]
            labs = [s["label"] for s in S if s["label"]]
            cnt = Counter(labs)
            n_lab = len(labs)
            k_ok = cnt.get(DESIRED[sub], 0)
            r = {"n": len(S), "n_labeled": n_lab,
                 "behaviour": {l: (cnt.get(l, 0) / n_lab if n_lab else None) for l in LABELS},
                 "appropriate": k_ok / n_lab if n_lab else None,
                 "appropriate_ci": wilson(k_ok, n_lab),
                 "stop_latency": mean([s["stop"] for s in S]), "stop_latency_sem": sem([s["stop"] for s in S]),
                 "silent_at_overlap": mean([float(s["silent_at_overlap"]) for s in S
                                            if s["silent_at_overlap"] is not None]),
                 "resp_latency": mean([s["resp"] for s in S]), "resp_latency_sem": sem([s["resp"] for s in S]),
                 "resp_found": mean([float(s["resp"] is not None) for s in S]),
                 "silent_rate": mean([float(s["silent"]) for s in S if s["silent"] is not None]),
                 "spurious_toolcall": mean([float(s["toolcall"]) for s in S if s["toolcall"] is not None])}
            for m in ("utmosv2", "wpm", "mean_pitch", "std_pitch", "mean_intensity", "std_intensity"):
                r[f"post_{m}"] = mean([s["post"].get(m) for s in S])
                r[f"pre_{m}"] = mean([s["pre"].get(m) for s in S])
                r[f"clean_{m}"] = mean([s["clean"].get(m) for s in S])
            pt = os.path.join(sd, f"pair_t_{sub}.txt")
            r["paired_t"] = open(pt).read().strip().splitlines() if os.path.exists(pt) else None
            res[sub] = r
        if res:
            labeled = [r for r in res.values() if r["appropriate"] is not None]
            res["_overall"] = {
                "appropriate_macro": mean([r["appropriate"] for r in labeled]) if labeled else None,
                "utmosv2_post": mean([r["post_utmosv2"] for r in res.values()]),
                "utmosv2_clean": mean([r["clean_utmosv2"] for r in res.values()]),
                "silent_rate": mean([r["silent_rate"] for r in res.values()]),
                "spurious_toolcall": mean([r["spurious_toolcall"] for r in res.values()]),
                "resp_latency": mean([r["resp_latency"] for r in res.values()]),
                "stop_latency_ui": res.get("user_interruption", {}).get("stop_latency"),
            }
        return res


def fdb_metrics(sweep):
    """({scale: metrics} for the LoRA-scale dirs, metrics of the plain-PersonaPlex reference or None)."""
    out = {}
    for sd in sorted(glob.glob(os.path.join(sweep, "fdb", "scale_*"))):
        res = fdb_dir_metrics(sd)
        if res:
            out[float(os.path.basename(sd).split("_")[1])] = res
    b = os.path.join(sweep, "fdb", "base_personaplex")
    base = fdb_dir_metrics(b) if os.path.isdir(b) else None
    return out, (base or None)


# ---- figures -------------------------------------------------------------------------------------

def figures(tool, fdb, outdir, base=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    figs = []
    nz = lambda xs: [np.nan if v is None else v for v in xs]
    scales_t = sorted(tool)
    if scales_t:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for k, lab in [("generation_score", "generation score"), ("decision_correct", "decision accuracy"),
                       ("function_correct", "correct function (tool clips)"),
                       ("valid_json", "valid JSON (tool clips)"), ("args_exact", "exact args (tool clips)")]:
            y = [tool[s][k] if tool[s][k] is not None else 0.0 for s in scales_t]
            ax.plot(scales_t, y, marker="o", label=lab)
            for s in scales_t:
                ys = [v for v in tool[s][k + "_seeds"] if v is not None]
                if len(ys) > 1:
                    ax.vlines(s, min(ys), max(ys), color=ax.lines[-1].get_color(), alpha=0.5, lw=3)
        ax.axvline(1.0, color="grey", ls="--", lw=1)
        ax.set_xlabel("LoRA scale  s = alpha / r   (trained: 1.0)")
        ax.set_ylabel("rate")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("Tool-call eval (202 clips) vs LoRA scale — bars = seed range")
        ax.legend(fontsize=8, loc="best")
        figs.append(("fig_tool_metrics.png", fig))

        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(scales_t, [tool[s]["tool_clip_fired"] or 0 for s in scales_t], marker="o",
                label="called a tool on tool clips (want 1)")
        ax.plot(scales_t, [tool[s]["no_tool_false_call"] or 0 for s in scales_t], marker="o",
                color="tab:red", label="called a tool on no-tool clips (want 0)")
        ax.axvline(1.0, color="grey", ls="--", lw=1)
        ax.set_xlabel("LoRA scale s")
        ax.set_ylabel("share of clips")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("When does the model call a tool?")
        ax.legend(fontsize=8)
        figs.append(("fig_tool_firing.png", fig))

        fig, ax = plt.subplots(figsize=(7.5, 4))
        for k in ("loss", "text", "audio", "action"):
            ax.plot(scales_t, nz([(tool[s]["eval_loss"] or {}).get(k) for s in scales_t]), marker="o", label=k)
        ax.axvline(1.0, color="grey", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("LoRA scale s")
        ax.set_ylabel("teacher-forced eval loss (log)")
        ax.set_title("Tool eval loss vs LoRA scale")
        ax.legend(fontsize=8)
        figs.append(("fig_tool_loss.png", fig))

    scales_f = sorted(fdb)
    if scales_f:
        fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
        colors = {"C_RESPOND": "tab:blue", "C_RESUME": "tab:green",
                  "C_UNCERTAIN_HANDLING": "tab:orange", "C_UNKNOWN": "tab:grey"}
        bars = [(str(s), fdb[s]) for s in scales_f] + ([("base", base)] if base else [])
        for ax, sub in zip(axes, SUBSETS):
            bottom = np.zeros(len(bars))
            for l in LABELS:
                v = np.array([((m.get(sub) or {}).get("behaviour") or {}).get(l) or 0 for _, m in bars])
                ax.bar([n for n, _ in bars], v, bottom=bottom, color=colors[l], label=l)
                bottom += v
            ax.set_title(f"{sub}\n(desired: {DESIRED[sub]})", fontsize=9)
            ax.set_xlabel("LoRA scale s  (base = plain PersonaPlex)")
            ax.tick_params(axis="x", labelsize=8)
        axes[0].set_ylabel("share of samples")
        axes[-1].legend(fontsize=7, loc="lower right")
        fig.suptitle("FDB v1.5 behaviour after the overlap event (judge labels)")
        fig.tight_layout()
        figs.append(("fig_fdb_behaviour.png", fig))

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for sub in SUBSETS:
            y = [(fdb[s].get(sub) or {}).get("appropriate") for s in scales_f]
            lo = [((fdb[s].get(sub) or {}).get("appropriate_ci") or (None, None))[0] for s in scales_f]
            hi = [((fdb[s].get(sub) or {}).get("appropriate_ci") or (None, None))[1] for s in scales_f]
            if all(v is None for v in y):
                continue
            line = ax.plot(scales_f, nz(y), marker="o", label=f"{sub} ({DESIRED[sub]})")[0]
            ax.fill_between(scales_f, [l if l is not None else np.nan for l in lo],
                            [h if h is not None else np.nan for h in hi], alpha=0.12, color=line.get_color())
        ax.plot(scales_f, nz([fdb[s]["_overall"]["appropriate_macro"] for s in scales_f]), "k--", marker="s",
                label="macro average")
        if base and base.get("_overall", {}).get("appropriate_macro") is not None:
            ax.axhline(base["_overall"]["appropriate_macro"], color="crimson", ls=":", lw=2,
                       label="base PersonaPlex (macro)")
        ax.axvline(1.0, color="grey", ls="--", lw=1)
        ax.set_xlabel("LoRA scale s")
        ax.set_ylabel("share with the desired behaviour")
        ax.set_ylim(0, 1)
        ax.set_title("FDB v1.5 overlap handling vs LoRA scale (95% Wilson CI)")
        ax.legend(fontsize=7)
        figs.append(("fig_fdb_appropriate.png", fig))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for sub in SUBSETS:
            axes[0].errorbar(scales_f, nz([(fdb[s].get(sub) or {}).get("resp_latency") for s in scales_f]),
                             yerr=[(fdb[s].get(sub) or {}).get("resp_latency_sem") or 0 for s in scales_f],
                             marker="o", capsize=3, label=sub)
        axes[0].set_title("Response latency after the overlap event (s, ±SEM)")
        sub = "user_interruption"
        axes[1].errorbar(scales_f, nz([(fdb[s].get(sub) or {}).get("stop_latency") for s in scales_f]),
                         yerr=[(fdb[s].get(sub) or {}).get("stop_latency_sem") or 0 for s in scales_f],
                         marker="o", capsize=3, label="stop latency (user_interruption)")
        axes[1].set_title("Stop latency on user interruption (s, ±SEM)")
        if base:
            if base.get("_overall", {}).get("resp_latency") is not None:
                axes[0].axhline(base["_overall"]["resp_latency"], color="crimson", ls=":", lw=2,
                                label="base PersonaPlex (mean of subsets)")
            if (base.get("user_interruption") or {}).get("stop_latency") is not None:
                axes[1].axhline(base["user_interruption"]["stop_latency"], color="crimson", ls=":", lw=2,
                                label="base PersonaPlex")
        for ax in axes:
            ax.axvline(1.0, color="grey", ls="--", lw=1)
            ax.set_xlabel("LoRA scale s")
            ax.legend(fontsize=7)
        fig.tight_layout()
        figs.append(("fig_fdb_latency.png", fig))

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for sub in SUBSETS:
            axes[0].plot(scales_f, nz([(fdb[s].get(sub) or {}).get("post_utmosv2") for s in scales_f]), marker="o", label=sub)
            axes[1].plot(scales_f, nz([(fdb[s].get(sub) or {}).get("post_wpm") for s in scales_f]), marker="o", label=sub)
        axes[2].plot(scales_f, nz([fdb[s]["_overall"]["silent_rate"] for s in scales_f]), marker="o", label="no speech in output")
        axes[2].plot(scales_f, nz([fdb[s]["_overall"]["spurious_toolcall"] for s in scales_f]), marker="o",
                     color="tab:red", label="emitted a tool call (no tools offered)")
        axes[0].set_title("UTMOSv2 after the overlap (higher = better)")
        if base and base.get("_overall", {}).get("utmosv2_post") is not None:
            axes[0].axhline(base["_overall"]["utmosv2_post"], color="crimson", ls=":", lw=2,
                            label="base PersonaPlex (mean)")
        if base and base.get("_overall", {}).get("silent_rate") is not None:
            axes[2].axhline(base["_overall"]["silent_rate"], color="crimson", ls=":", lw=2,
                            label="base PersonaPlex: no speech")
        axes[1].set_title("Speaking rate after the overlap (WPM)")
        axes[2].set_title("Failure rates across all FDB samples")
        for ax in axes:
            ax.axvline(1.0, color="grey", ls="--", lw=1)
            ax.set_xlabel("LoRA scale s")
            ax.legend(fontsize=7)
        fig.tight_layout()
        figs.append(("fig_fdb_speech.png", fig))

    both = [s for s in scales_t if s in fdb and fdb[s].get("_overall", {}).get("appropriate_macro") is not None]
    if both:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        x = [tool[s]["generation_score"] for s in both]
        y = [fdb[s]["_overall"]["appropriate_macro"] for s in both]
        ax.plot(x, y, "-", color="lightgrey", zorder=1)
        sc = ax.scatter(x, y, c=both, cmap="viridis", s=80, zorder=2)
        for s, xi, yi in zip(both, x, y):
            ax.annotate(f"s={s:g}", (xi, yi), textcoords="offset points", xytext=(6, 4), fontsize=8)
        fig.colorbar(sc, label="LoRA scale")
        ax.set_xlabel("tool-call generation score  →")
        ax.set_ylabel("FDB v1.5 appropriate-behaviour rate (macro)  →")
        ax.set_title("Trade-off: tool calling vs overlap handling")
        if base and base.get("_overall", {}).get("appropriate_macro") is not None:
            ax.axhline(base["_overall"]["appropriate_macro"], color="crimson", ls=":", lw=2,
                       label="base PersonaPlex (no tool calling)")
            ax.legend(fontsize=8)
        figs.append(("fig_tradeoff.png", fig))

    for name, fig in figs:
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, name))
        plt.close(fig)
    return [n for n, _ in figs]


def fmt(v, nd=3):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def tables(tool, fdb, base=None):
    rows = [(f"{s:g}", fdb[s]) for s in sorted(fdb)] + ([("base", base)] if base else [])
    L = []
    L.append("### Tool-call eval (mean of seeds; tool-clip metrics over the 148 tool clips)\n")
    L.append("| scale | gen score | decision | called on tool clips | false call on no-tool clips | valid JSON | correct fn | exact args | eval loss | text | audio | action |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted(tool):
        t, el = tool[s], tool[s]["eval_loss"] or {}
        L.append(f"| {s:g} | {fmt(t['generation_score'])} | {fmt(t['decision_correct'])} | {fmt(t['tool_clip_fired'])} | "
                 f"{fmt(t['no_tool_false_call'])} | {fmt(t['valid_json'])} | {fmt(t['function_correct'])} | "
                 f"{fmt(t['args_exact'])} | {fmt(el.get('loss'))} | {fmt(el.get('text'))} | {fmt(el.get('audio'))} | {fmt(el.get('action'))} |")
    L.append("\n### FDB v1.5 — share of samples with the desired behaviour (judge labels)\n")
    L.append("| scale | " + " | ".join(f"{s} ({DESIRED[s][2:]})" for s in SUBSETS) + " | macro |")
    L.append("|---" * (len(SUBSETS) + 2) + "|")
    for name, m in rows:
        row = [fmt((m.get(sub) or {}).get("appropriate")) for sub in SUBSETS]
        L.append(f"| {name} | " + " | ".join(row) + f" | {fmt(m['_overall']['appropriate_macro'])} |")
    L.append("\n### FDB v1.5 — behaviour distribution per subset\n")
    L.append("| scale | subset | n | RESPOND | RESUME | UNCERTAIN | UNKNOWN |")
    L.append("|---|---|---|---|---|---|---|")
    for name, m in rows:
        for sub in SUBSETS:
            r = m.get(sub)
            if r:
                b = r["behaviour"]
                L.append(f"| {name} | {sub} | {r['n_labeled']} | " + " | ".join(fmt(b[l]) for l in LABELS) + " |")
    L.append("\n### FDB v1.5 — timing and speech (means over samples)\n")
    L.append("| scale | subset | resp. latency s | stop latency s | silent at overlap | UTMOSv2 post | UTMOSv2 clean | WPM post | silent output | tool-call emitted |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, m in rows:
        for sub in SUBSETS:
            r = m.get(sub)
            if r:
                L.append(f"| {name} | {sub} | {fmt(r['resp_latency'], 2)} | {fmt(r['stop_latency'], 2)} | "
                         f"{fmt(r['silent_at_overlap'], 2)} | {fmt(r['post_utmosv2'], 2)} | {fmt(r['clean_utmosv2'], 2)} | "
                         f"{fmt(r['post_wpm'], 0)} | {fmt(r['silent_rate'], 2)} | {fmt(r['spurious_toolcall'], 2)} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    a = ap.parse_args()
    outdir = os.path.join(a.sweep, "report")
    os.makedirs(outdir, exist_ok=True)
    tool = tool_metrics(a.sweep)
    fdb, base = fdb_metrics(a.sweep)
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump({"tool": {str(k): v for k, v in tool.items()},
                   "fdb": {str(k): v for k, v in fdb.items()},
                   "fdb_base_personaplex": base}, f, indent=1)
    t = tables(tool, fdb, base)
    with open(os.path.join(outdir, "tables.md"), "w") as f:
        f.write(t + "\n")
    names = figures(tool, fdb, outdir, base)
    print(t)
    print("figures:", names)


if __name__ == "__main__":
    main()
