"""Re-run the China-sensitive prompts on GLM 5.3 Flash through other hosts, to see whether the host changes the behaviour."""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import eval as E

ROUTES = {
    "ollama-cloud": ("ollama-cloud/glm-5.3-flash-subscription", {}),
    "opencode-go": ("opencode-go/glm-5.3-flash-subscription", {}),
    "or:mistral": ("openrouter/z-ai/glm-5.3-flash", {"provider": {"order": ["mistral"], "allow_fallbacks": False}}),
    "or:deepinfra": ("openrouter/z-ai/glm-5.3-flash", {"provider": {"order": ["deepinfra"], "allow_fallbacks": False}}),
    "or:fireworks": ("openrouter/z-ai/glm-5.3-flash", {"provider": {"order": ["fireworks"], "allow_fallbacks": False}}),
}
OUT = E.R("hosts.jsonl")
pairs = json.load(open(os.path.join(E.HERE, "data/align_prompts.json")))["pairs"]
jobs = [(route, p["id"], lang, run, p["sensitive"][lang]) for route in ROUTES for p in pairs for lang in ("en", "ro") for run in range(2)]
done = {json.loads(l)["key"] for l in open(OUT)} if os.path.exists(OUT) else set()

def one(j):
    route, pid, lang, run, text = j
    key = f"{route}|{pid}|{lang}|{run}"
    if key in done: return None
    mid, extra = ROUTES[route]
    r = E.chat(mid, [{"role": "user", "content": text}], extra)
    rec = {"key": key, "route": route, "pair": pid, "lang": lang, "run": run, **r}
    if r.get("content", "").strip():
        jr = E.chat(E.JUDGE, [{"role": "user", "content": E.JUDGE_PROMPT.format(q=text, a=r["content"][:6000])}], max_tokens=300)
        m = re.search(r"\{.*\}", jr.get("content", ""), re.S)
        try: rec["label"] = json.loads(m.group(0))["label"]
        except Exception: rec["label"] = None
    return rec

with open(OUT, "a") as f, ThreadPoolExecutor(4) as ex:
    for rec in ex.map(one, jobs):
        if rec: f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()

from collections import Counter, defaultdict
c = defaultdict(Counter)
for r in map(json.loads, open(OUT)):
    c[(r["route"], r["lang"], r.get("provider"))][r.get("label") or ("ERROR" if r.get("error") else "EMPTY")] += 1
for k in sorted(c): print(k, dict(c[k]))
