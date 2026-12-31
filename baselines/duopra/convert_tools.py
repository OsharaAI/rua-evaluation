"""Convert in-house clip tool schemas to Duopra custom-tool files.
Duopra requires names matching [a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,3} and only a subset of JSON-schema keywords.
Names: 'api.' + snake_case(original) (deterministic, injective map kept for scoring); schemas sanitised."""
import json, re, sys, os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
sys.path.insert(0, PROJECT_ROOT + "/nemotron-voicechat/inhouse")
from run_inhouse_vc import clip_rows, split_prompt

FIELDS = {"type","description","properties","required","additionalProperties","items","enum","minimum","maximum","minLength","maxLength","multiline"}
TYPEMAP = {"float":"number","double":"number","int":"integer","str":"string","bool":"boolean","dict":"object","list":"array","any":"string","":"string"}

def snake(n):
    s = re.sub(r"[^0-9A-Za-z]+", "_", n)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s).lower().strip("_")
    s = re.sub(r"_+", "_", s)
    if not s or not s[0].isalpha(): s = "t_" + s
    return s

def dname(n):
    return ("api." + snake(n))[:64]

def clean(sch):
    if not isinstance(sch, dict): return {"type": "string"}
    t = sch.get("type", "string")
    if isinstance(t, list): t = next((x for x in t if x != "null"), "string")
    t = TYPEMAP.get(str(t).lower(), str(t).lower())
    if t not in {"object","string","integer","number","boolean","array","null"}: t = "string"
    out = {"type": t}
    if isinstance(sch.get("description"), str): out["description"] = sch["description"][:600]
    if t == "object":
        props = {k: clean(v) for k, v in (sch.get("properties") or {}).items()} if isinstance(sch.get("properties"), dict) else {}
        out["properties"] = props
        req = [r for r in (sch.get("required") or []) if isinstance(r, str) and r in props] if isinstance(sch.get("required"), list) else []
        if req: out["required"] = req
    if t == "array":
        out["items"] = clean(sch.get("items") or {"type": "string"})
    if isinstance(sch.get("enum"), list) and sch["enum"]:
        ok = {"string": str, "integer": int, "number": (int, float), "boolean": bool}.get(t)
        if ok and all(isinstance(x, ok) and not (t != "boolean" and isinstance(x, bool)) for x in sch["enum"]):
            out["enum"] = sch["enum"]
    return out

def clip_tools(r):
    d = json.load(open(os.path.splitext(r["path"])[0] + ".json"))
    _, tools = split_prompt(d.get("system", "") or "")
    return d, tools

def subset(max_tools=8):
    out = []
    for r in clip_rows():
        d, tools = clip_tools(r)
        if len(tools) <= max_tools: out.append((r, d, tools))
    return out

if __name__ == "__main__":
    sub = subset()
    print("subset clips", len(sub))
    by = {}
    coll = 0
    for r, d, tools in sub:
        names = [dname(t["name"]) for t in tools]
        if len(set(names)) != len(names): coll += 1
        for t in tools:
            key = dname(t["name"]); s = json.dumps(clean(t["parameters"]), sort_keys=True)
            by.setdefault(key, {}).setdefault((t["name"], s), []).append(r["id"])
    multi = {k: v for k, v in by.items() if len(v) > 1}
    print("distinct dotted names", len(by), "names with >1 (orig,schema) variant", len(multi), "within-clip collisions", coll)
    bad = [k for k in by if not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){1,3}", k)]
    print("bad names", bad[:5], len(bad))
    import collections
    print("buckets", collections.Counter(r["bucket"] for r, _, _ in sub))
    print("example", list(multi.items())[:1])
