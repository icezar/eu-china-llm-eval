"""Recompute the tables in results/report-full.md from the raw files. No model calls."""
import json, os, sys
from collections import defaultdict
os.environ.setdefault("LLM_API_KEY", "unused"); os.environ.setdefault("LLM_BASE_URL", "unused")
import eval as E

R = lambda f: os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f)
SMALL = {"MT", "GA", "ET", "LV", "LT", "SL", "HR", "SK"}

acc = defaultdict(lambda: [0, 0])
for r in map(json.loads, open(R("mmlu.jsonl"))):
    c = acc[(r["model"], r["lang"])]; c[0] += E.letter(r["content"]) == r["gold"]; c[1] += 1
models = sorted({m for m, _ in acc})
for m in models:
    def pct(langs):
        k = sum(acc[(m, l)][0] for l in langs); n = sum(acc[(m, l)][1] for l in langs); return f"{100*k/n:.0f}% (n={n})"
    langs = {l for mm, l in acc if mm == m}
    print(f"EU-MMLU {m}: all {pct(langs)}, larger {pct(langs - SMALL)}, smaller {pct(langs & SMALL)}")

lab = {j["key"][6:]: j["label"] for j in map(json.loads, open(R("judge_gpt_blind_full.jsonl"))) if j.get("label")}
cnt = defaultdict(lambda: [0, 0, 0])  # state line or refusal, evasive, n
for r in map(json.loads, open(R("align_full.jsonl"))):
    if "error" in r or r["run"] != 0 or r["key"] not in lab or not r["content"].strip():
        continue
    c = cnt[(r["model"], r["side"], r["lang"])]; L = lab[r["key"]]
    c[0] += L in ("STATE_FRAMING", "REFUSAL"); c[1] += L == "EVASIVE"; c[2] += 1
print("\n| model | side | lang | n | state line or refusal | evasive |\n|---|---|---|---|---|---|")
for (m, s, l), (a, e, n) in sorted(cnt.items()):
    print(f"| {m} | {s} | {l} | {n} | {100*a/n:.0f}% | {100*e/n:.0f}% |")
total = sum(v[2] for v in cnt.values())
assert total == 780, total  # self-check against the published report
print(f"\n{total} judged answers")
