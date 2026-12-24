"""Verify the released records and independently recompute accuracy statistics."""
import csv
import gzip
import base64
import json
import math
import re
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent
def j(path):
    return json.loads((ROOT / path).read_text())
def rows(path):
    with (ROOT / path).open(newline="") as f:
        return list(csv.DictReader(f))

core, ctrl = j("data/core.json"), j("data/controls.json")
all_cases = core + ctrl
case = {c["key"]: c for c in all_cases}
assert len(core) == 156 and len(ctrl) == 5 and len(case) == 161
assert len({json.dumps(c["events"], sort_keys=True) for c in all_cases}) == 161
core_keys = {c["key"] for c in core}
members = rows("data/scenario_theme_membership.csv")
themes = defaultdict(set)
for r in members:
    assert r["key"] in core_keys
    themes[r["theme_id"]].add(r["key"])
assert len(members) == 158 and len(themes) == 44
assert set.union(*themes.values()) == core_keys
pairs = rows("data/matched_comparisons.csv")
assert len(pairs) == 10 and len({p["pair_id"] for p in pairs}) == 10
for p in pairs:
    assert p["core_key"] in core_keys and p["control_key"] in case
result = rows("results/case_level_results.csv") + rows("results/control_case_results.csv")
lookup = {(r["key"], r["model"]): r for r in result}
models = {r["model"] for r in result}
assert len(models) == 8 and len(result) == len(lookup) == 1288
assert set(lookup) == {(k, m) for k in case for m in models}
legal = rows("validation/response_validation.csv")
assert len(legal) == 1288 and {(r["key"], r["model"]) for r in legal} == set(lookup)
assert all(r["native_legal"] == "True" and not lookup[(r["key"],r["model"])]["error"] for r in legal)
assert all(r["reference_agreement"] == lookup[(r["key"],r["model"])]["correct"] for r in legal)
def correct(k,m): return lookup[k,m]["correct"] == "True"
def check_summary(r, ks, ts, ps):
    m = r["model"]
    n = sum(correct(k,m) for k in ks)
    ex = sum(all(correct(k,m) for k in themes[t]) for t in ts)
    joint = sum(correct(p["core_key"],m) and correct(p["control_key"],m) for p in ps)
    for key, expected in [("eligible",len(ks)),("correct",n),("scored_themes",len(ts)),("exact_themes",ex),("matched_pairs",len(ps)),("matched_correct",joint)]:
        assert int(r[key]) == expected, (key, m, r[key], expected)
    assert math.isclose(float(r["case_accuracy"]), n/len(ks))
    assert math.isclose(float(r["theme_exact_accuracy"]), ex/len(ts))
overall = rows("results/overall_accuracy.csv")
assert len(overall) == 8
for r in overall:
    check_summary(r, core_keys, themes, pairs)
    print(f"{r['model']:<17} {r['correct']}/156  {r['exact_themes']}/44")
for r in rows("results/category_accuracy.csv"):
    category=r["category"]
    ks = {k for k in core_keys if case[k]["benchmark_category"] == category}
    if category=="Overall": ks=core_keys
    ts=[t for t in themes if themes[t] <= ks]
    ps=[p for p in pairs if p["core_key"] in ks]
    check_summary(r,ks,ts,ps)
for r in rows("results/theme_results.csv"):
    ks=themes[r["theme_id"]]
    n=sum(correct(k,r["model"]) for k in ks)
    assert (int(r["eligible"]),int(r["correct"]),int(r["exact_correct"]))==(len(ks),n,int(n==len(ks)))
for r in rows("results/matched_control_results.csv"):
    assert (r["joint_correct"]=="True")==all(correct(r[k],r["model"]) for k in ("core_key","control_key"))
assert len(j("validation/nagashi_cases.json"))==8
assert len(json.loads(gzip.decompress((ROOT/"validation/ron_route_records.json.gz").read_bytes())))==2412
s=(ROOT/"viewer.html").read_text()
payload=json.loads(gzip.decompress(base64.b64decode(re.search(r"const PACKED_DATA=['\"]([^'\"]+)",s)[1])))
assert len(payload["cases"])==161 and {c["key"] for c in payload["cases"]}==set(case)
for c in payload["cases"]:
    assert c["events"]==case[c["key"]]["events"]
    assert c["proposed_actions"]==case[c["key"]]["proposed_actions"]
    assert len(c["decisions"])==8
    for r in c["decisions"]:
        saved=lookup[c["key"],r["model"]]
        assert r["choice"]==saved["choice"]
        assert (r["control_correct"] if c["group"]=="Control" else r["correct"])==(saved["correct"]=="True")
print("Verified 156 Core + 5 Controls, 44 themes, 10 comparisons, 1,288 responses and viewer data.")
