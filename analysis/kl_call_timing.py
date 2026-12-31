import json, statistics as st, random, collections
from math import comb
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
R=PROJECT_ROOT + "/full-duplex-bench/bench_runs/personaplex_v3"
RUNS={"full16648":"pp_v6final_step16648_all12","nokl":"pp_ablation_v6_no_kl_step16648_all12",
      "plain":"pp_ablation_v6_kl_vanilla_step16648_all12","toolonly":"pp_ablation_v6_tool_only_step16648_all12",
      "final":"pp_v6final_adapter_final_all12"}
def keyed(lst,k):
    c=collections.Counter(); out={}
    for s in lst:
        sid=s.get(k) or s.get("example_id"); out[(sid,c[sid])]=s; c[sid]+=1
    return out
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
D={}
for name,p in RUNS.items():
    pr=json.load(open(f"{R}/{p}/pass_rate_report.json"))["scenario_results"]
    la=json.load(open(f"{R}/{p}/latency_report.json"))["per_scenario"]
    P=keyed(pr,"scenario_id"); L=keyed(la,"example_id")
    rows={}
    for k,s in P.items():
        l=L.get(k,{}); t=l.get("first_tool_call_time"); e=l.get("user_speech_end_rel")
        act=s["checks"]["tool_selection"]["actual"]; exp=s["checks"]["tool_selection"]["expected"]
        rows[k]=dict(passed=s["passed"],rb=s["state_rollback"],dis=s["disfluency"],need=s["num_tools"],
            ncall=len(act),nexp=len(exp),
            lat=(t-e) if isinstance(t,(int,float)) and isinstance(e,(int,float)) else None,
            tsel=s["checks"]["tool_selection"]["passed"],
            arg=s["checks"].get("argument_accuracy",{}).get("passed"))
    D[name]=rows
def pct(x): return f"{100*sum(x)/len(x):.1f}% ({sum(x)}/{len(x)})" if x else "-"
for name,rows in D.items():
    v=list(rows.values())
    lats=[r["lat"] for r in v if r["lat"] is not None]
    early=[r for r in v if r["lat"] is not None and r["lat"]<0]
    late=[r for r in v if r["lat"] is not None and r["lat"]>=0]
    sc=[r for r in v if "SELF_CORRECTION" in r["dis"]]
    rb=[r for r in v if r["rb"]]
    multi=[r for r in v if r["need"]>=2]
    print(f"== {name}: pass {pct([r['passed'] for r in v])}; clips with call {len(lats)}; median call-minus-user-end {st.median(lats):.2f}s; called before user finished {pct([r['lat']<0 for r in v if r['lat'] is not None])}")
    print(f"   pass | early call {pct([r['passed'] for r in early])} | call after end {pct([r['passed'] for r in late])} | no call {pct([r['passed'] for r in v if r['lat'] is None])}")
    print(f"   self-correction clips pass {pct([r['passed'] for r in sc])}; rollback clips pass {pct([r['passed'] for r in rb])}; multi-call pass {pct([r['passed'] for r in multi])}; under-calls on multi {pct([r['ncall']<r['nexp'] for r in multi])}")
    print(f"   tool-sel ok {pct([r['tsel'] for r in v])}; args ok given tool ok {pct([bool(r['arg']) for r in v if r['tsel']])}")
# paired early-call and pass
ref=D["full16648"]
for name in ["nokl","plain","toolonly"]:
    o=D[name]; ks=sorted(set(ref)&set(o))
    b=sum(1 for k in ks if o[k]["passed"] and not ref[k]["passed"]); c=sum(1 for k in ks if ref[k]["passed"] and not o[k]["passed"])
    # early-call paired
    ke=[k for k in ks if o[k]["lat"] is not None and ref[k]["lat"] is not None]
    b2=sum(1 for k in ke if ref[k]["lat"]<0 and o[k]["lat"]>=0); c2=sum(1 for k in ke if o[k]["lat"]<0 and ref[k]["lat"]>=0)
    # among clips where ref called early and failed
    ef=[k for k in ke if ref[k]["lat"]<0 and not ref[k]["passed"]]
    rescued=sum(1 for k in ef if o[k]["passed"])
    resc_late=sum(1 for k in ef if o[k]["passed"] and o[k]["lat"]>=0)
    gained=[k for k in ks if o[k]["passed"] and not ref[k]["passed"]]
    g_early=sum(1 for k in gained if ref[k]["lat"] is not None and ref[k]["lat"]<0)
    g_late_o=sum(1 for k in gained if o[k]["lat"] is not None and o[k]["lat"]>=0)
    print(f"-- {name} vs full16648: pass only {name} {b}, only full {c}, p={mcnemar(b,c):.3f}; early->late {b2} vs late->early {c2}, p={mcnemar(b2,c2):.2g} (n={len(ke)})")
    print(f"   of {len(gained)} clips gained: full called early in {g_early}; {name} called after user end in {g_late_o}. Of {len(ef)} early-call failures of full, {name} passes {rescued} ({resc_late} with a late call)")
print("\n#### breakdown")
for name in ["full16648","nokl","plain","toolonly","final"]:
    rows=D[name]
    pr=json.load(open(f"{R}/{RUNS[name]}/pass_rate_report.json"))["scenario_results"]
    P=keyed(pr,"scenario_id")
    sc=[k for k in rows if rows[k]["rb"]]
    lat=[rows[k]["lat"] for k in sc if rows[k]["lat"] is not None]
    unexp=sum(1 for k in rows if P[k]["checks"]["tool_selection"]["unexpected"])
    miss=sum(1 for k in rows if P[k]["checks"]["tool_selection"]["missing"])
    unexp_sc=sum(1 for k in sc if P[k]["checks"]["tool_selection"]["unexpected"])
    argfail_sc=sum(1 for k in sc if P[k]["checks"]["tool_selection"]["passed"] and not P[k]["checks"].get("argument_accuracy",{}).get("passed"))
    single=[k for k in rows if rows[k]["need"]==1]
    print(f"{name}: clips w/ extra (unexpected) tool {unexp}, w/ missing tool {miss}; rollback clips: median call lat {st.median(lat):.2f}s, extra-tool {unexp_sc}/17, arg-fail {argfail_sc}/17; single-call pass {pct([rows[k]['passed'] for k in single])}; mean calls/clip {st.mean(r['ncall'] for r in rows.values()):.2f}")
ref=D["full16648"]
for name in ["nokl","plain","toolonly","final"]:
    o=D[name]; sc=[k for k in ref if ref[k]["rb"] and k in o]
    b=sum(1 for k in sc if o[k]["passed"] and not ref[k]["passed"]); c=sum(1 for k in sc if ref[k]["passed"] and not o[k]["passed"])
    ns=[k for k in ref if not ref[k]["rb"] and k in o]
    b2=sum(1 for k in ns if o[k]["passed"] and not ref[k]["passed"]); c2=sum(1 for k in ns if ref[k]["passed"] and not o[k]["passed"])
    print(f"{name} vs full16648: rollback clips {b} vs {c} p={mcnemar(b,c):.3f}; other 83 clips {b2} vs {c2} p={mcnemar(b2,c2):.3f}")
# example
pr=keyed(json.load(open(f"{R}/{RUNS['full16648']}/pass_rate_report.json"))["scenario_results"],"scenario_id")
po=keyed(json.load(open(f"{R}/{RUNS['nokl']}/pass_rate_report.json"))["scenario_results"],"scenario_id")
for k in [k for k in ref if ref[k]["rb"]][:6]:
    print(k, pr[k]["title"], "| full:", pr[k]["checks"]["tool_selection"]["actual"], pr[k].get("failure_reason","")[:70], f"lat {ref[k]['lat']}", "| nokl:", po[k]["checks"]["tool_selection"]["actual"], po[k]["passed"], f"lat {D['nokl'][k]['lat']}")
print("\n#### early on rollback")
for name in ["full16648","nokl","plain","toolonly","final"]:
    r=D[name]; sc=[k for k in r if r[k]["rb"]]
    e=[r[k]["lat"]<0 for k in sc if r[k]["lat"] is not None]
    ns=[r[k]["lat"]<0 for k in r if not r[k]["rb"] and r[k]["lat"] is not None]
    nl=[r[k]["lat"] for k in r if not r[k]["rb"] and r[k]["lat"] is not None]
    print(f"{name}: rollback early {sum(e)}/{len(e)}; other clips early {sum(ns)}/{len(ns)}, median lat other {st.median(nl):.2f}; other-clips pass {pct([r[k]['passed'] for k in r if not r[k]['rb']])}")
