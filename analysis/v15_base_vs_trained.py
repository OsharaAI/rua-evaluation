import json,glob,os,random
from math import comb
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
FDB=PROJECT_ROOT + "/full-duplex-bench/bench_runs/personaplex"
WANT={"user_interruption":"C_RESPOND","user_backchannel":"C_RESUME","talking_to_other":"C_RESUME","background_speech":"C_RESUME"}
def v15(m):
    root=f"{FDB}/{m}/fdb"; sc=sorted(glob.glob(f"{root}/scale_*")) or sorted(glob.glob(f"{root}/base*"))
    app={}
    for sub,w in WANT.items():
        for sd in glob.glob(f"{sc[0]}/{sub}/*/"):
            try:
                lab=json.load(open(f"{sd}/content_tag.json"))["behaviour"]; lab=lab[0] if isinstance(lab,list) else lab
                app[f"{sub}/{os.path.basename(sd.rstrip('/'))}"]=int(lab==w)
            except Exception: pass
    return app
def mc(b,c):
    n=b+c; k=min(b,c); return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
base=v15("base")
for m in ["v6_final_adapter_final","v6_final_step16648","v6_no_kl_step16648","v6_tool_only_step16648","v6_kl_vanilla_step16648"]:
    o=v15(m); ids=sorted(set(base)&set(o)); print(f"== {m} (n={len(ids)})")
    for sub in WANT:
        s=[i for i in ids if i.startswith(sub)]
        b=sum(o[i] and not base[i] for i in s); c=sum(base[i] and not o[i] for i in s)
        print(f"  {sub}: n={len(s)} base {sum(base[i] for i in s)/len(s):.3f} -> {sum(o[i] for i in s)/len(s):.3f}; gained {b} lost {c} p={mc(b,c):.3g}")
    b=sum(o[i] and not base[i] for i in ids); c=sum(base[i] and not o[i] for i in ids)
    random.seed(0); subs=list(WANT)
    def macro(d,S): return sum(sum(d[i] for i in S if i.startswith(u))/max(1,sum(1 for i in S if i.startswith(u))) for u in subs)/4
    diffs=[]
    for _ in range(2000):
        S=[]
        for u in subs:
            g=[i for i in ids if i.startswith(u)]; S+=random.choices(g,k=len(g))
        diffs.append(macro(o,S)-macro(base,S))
    diffs.sort(); print(f"  macro {macro(base,ids):.3f} -> {macro(o,ids):.3f}, diff CI [{diffs[50]:+.3f}, {diffs[1949]:+.3f}]; pooled gained {b} lost {c} p={mc(b,c):.3g}")
