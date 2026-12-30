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

core = all_cases = j("data/core.json")
case = {c["key"]: c for c in all_cases}
assert len(core) == len(case) == 152
assert len({json.dumps(c["events"], sort_keys=True) for c in all_cases}) == 152
for c in all_cases:
    for e in c["events"]:
        if e["type"] == "start_kyoku":
            assert all(isinstance(x,int) and x >= 0 and x % 100 == 0 for x in e["scores"])
            assert sum(e["scores"]) + 1000 * e.get("kyotaku",0) == 100000
core_keys = {c["key"] for c in core}
members = rows("data/scenario_theme_membership.csv")
themes = defaultdict(set)
for r in members:
    assert r["key"] in core_keys
    themes[r["theme_id"]].add(r["key"])
assert len(members) == 154 and len(themes) == 43
assert set.union(*themes.values()) == core_keys
result = rows("results/case_level_results.csv")
lookup = {(r["key"], r["model"]): r for r in result}
models = {r["model"] for r in result}
assert len(models) == 9 and len(result) == len(lookup) == 152 * len(models)
assert set(lookup) == {(k, m) for k in case for m in models}
legal = rows("validation/response_validation.csv")
assert len(legal) == len(result) and {(r["key"], r["model"]) for r in legal} == set(lookup)
assert all(r["native_legal"] == "True" and not lookup[(r["key"],r["model"])]["error"] for r in legal)
assert all(r["reference_agreement"] == lookup[(r["key"],r["model"])]["correct"] for r in legal)
def correct(k,m): return lookup[k,m]["correct"] == "True"
def check_summary(r, ks, ts):
    m = r["model"]
    n = sum(correct(k,m) for k in ks)
    ex = sum(all(correct(k,m) for k in themes[t]) for t in ts)
    for key, expected in [("eligible",len(ks)),("correct",n),("scored_themes",len(ts)),("exact_themes",ex)]:
        assert int(r[key]) == expected, (key, m, r[key], expected)
    assert math.isclose(float(r["case_accuracy"]), n/len(ks))
    assert math.isclose(float(r["theme_exact_accuracy"]), ex/len(ts))
overall = rows("results/overall_accuracy.csv")
assert len(overall) == len(models)
expected = {"Akochan": (145,39), "Mortal Guard ON": (138,32), "Mortal Guard OFF": (95,7),
            "Miai A": (100,11), "Miai B": (102,12), "Miai C": (103,13), "Miai H": (103,13), "Manue": (80,5), "MahJax PPO": (88,5)}
assert {r["model"]: (int(r["correct"]), int(r["exact_themes"])) for r in overall} == expected
for r in overall:
    check_summary(r, core_keys, themes)
    print(f"{r['model']:<17} {r['correct']}/152  {r['exact_themes']}/43")
for r in rows("results/category_accuracy.csv"):
    category=r["category"]
    ks = {k for k in core_keys if case[k]["benchmark_category"] == category}
    if category=="Overall": ks=core_keys
    ts=[t for t in themes if themes[t] <= ks]
    check_summary(r,ks,ts)
for r in rows("results/theme_results.csv"):
    ks=themes[r["theme_id"]]
    n=sum(correct(k,r["model"]) for k in ks)
    assert (int(r["eligible"]),int(r["correct"]),int(r["exact_correct"]))==(len(ks),n,int(n==len(ks)))
cat_rows=rows("results/category_accuracy.csv")
assert len(cat_rows)==4*len(models)
assert sorted({(r["category"], int(r["eligible"])) for r in cat_rows})==[
    ("S01 Score and Rank Awareness",16), ("S02 Fu Awareness",24),
    ("S03 Han Awareness",53), ("S04 Yaku Awareness",59)]
for m in models:
    cr=[r for r in cat_rows if r["model"]==m]
    assert len(cr)==4 and sum(int(r["correct"]) for r in cr)==expected[m][0]
    assert sum(int(r["exact_themes"]) for r in cr)==expected[m][1]
assert len(rows("results/theme_results.csv"))==43*len(models)
win=[r for r in result if r["ron_offer"]=="True"]
assert len(win)==126*len(models)
assert all(sum(json.loads(r["reference"])[0]["type"]=="hora" for r in win if r["model"]==m)==75 for m in models)
for r in rows("results/winning_offer_summary.csv"):
    c,m=r["category"],r["model"]
    rr=[x for x in win if x["model"]==(m if m in models else "Akochan") and (c=="Overall" or x["category"]==c)]
    ref=["Ron" if json.loads(x["reference"])[0]["type"]=="hora" else "Pass" for x in rr]
    ch=[x["choice"] if m in models else m.removeprefix("Always ") for x in rr]
    assert (int(r["eligible"]),int(r["correct"]))==(len(rr),sum(a==b for a,b in zip(ref,ch)))
assert len(j("validation/nagashi_cases.json"))==8
assert len(json.loads(gzip.decompress((ROOT/"validation/ron_route_records.json.gz").read_bytes())))==2268
s=(ROOT/"viewer.html").read_text()
payload=json.loads(gzip.decompress(base64.b64decode(re.search(r"const PACKED_DATA=['\"]([^'\"]+)",s)[1])))
assert len(payload["cases"])==152 and {c["key"] for c in payload["cases"]}==set(case)
for c in payload["cases"]:
    assert c["events"]==case[c["key"]]["events"]
    assert c["proposed_actions"]==case[c["key"]]["proposed_actions"]
    assert len(c["decisions"])==len(models) and {r["model"] for r in c["decisions"]}==models
    for r in c["decisions"]:
        saved=lookup[c["key"],r["model"]]
        assert r["choice"]==saved["choice"]
        assert r["correct"]==(saved["correct"]=="True")
assert not payload["pairs"] and not payload["pair_results"]
assert all(c["group"]=="Core" for c in payload["cases"])
assert all(c["group"]=="Core" for c in all_cases)
assert len(payload["theme_definitions"])==43
for r in payload["category_results"]:
    cr=next(x for x in overall+cat_rows if x["model"]==r["model"] and x["category"]==r["category"])
    assert (r["correct"],r["exact_themes"])==(int(cr["correct"]),int(cr["exact_themes"]))
assert set(payload["models"]) == models
assert payload["official_evaluation"]["responses"] == len(result)
assert len(payload["category_results"]) == 5*len(models)
assert len(payload["theme_results"]) == 43*len(models)
# Independently verify MahJax's stored decision and reference from native
# legal logits, including probability aggregation over equivalent discards.
def sig(a):
    return (a["type"], a.get("pai"), tuple(sorted(a.get("consumed",[]))))
def agrees(a,r):
    if "discard" in r: return a["type"]=="dahai" and a.get("pai")==r["discard"] and not r.get("riichi",False)
    return a["type"]==r["type"] and ("pai" not in r or a.get("pai")==r["pai"]) and ("consumed" not in r or sorted(a.get("consumed",[]))==sorted(r["consumed"]))
raw=j("results/mahjax_ppo_raw.json")
assert len(raw)==len(core) and {r["key"] for r in raw}==core_keys
for r in raw:
    c=case[r["key"]]
    saved=lookup[(r["key"],"MahJax PPO")]
    logits=r["legal_logits"]
    acts=r["legal_actions_by_id"]
    assert set(logits)==set(acts)==set(r["legal_probabilities"])
    assert all(math.isfinite(v) for v in logits.values())
    assert {sig(a) for a in acts.values()}=={sig(a) for a in c["legal_actions"]}
    best=str(r["selected_action_id"])
    assert logits[best]==max(logits.values())
    assert r["choice"]==acts[best]==json.loads(saved["action"])
    assert r["reference"]==c["proposed_actions"]==json.loads(saved["reference"])
    expected_correct=any(agrees(acts[best],a) for a in c["proposed_actions"])
    assert r["correct"]==expected_correct==(saved["correct"]=="True")
    weights={i:math.exp(v-logits[best]) for i,v in logits.items()}
    total=math.fsum(weights.values())
    probs={i:v/total for i,v in weights.items()}
    assert all(math.isclose(probs[i],r["legal_probabilities"][i],rel_tol=1e-5,abs_tol=1e-7) for i in probs)
    ref=math.fsum(v for i,v in probs.items() if any(agrees(acts[i],a) for a in c["proposed_actions"]))
    sel=math.fsum(v for i,v in probs.items() if sig(acts[i])==sig(acts[best]))
    assert math.isclose(ref,float(saved["reference_probability"])) and math.isclose(sel,float(saved["selected_probability"]))
mahjax_ron=[r for r in win if r["model"]=="MahJax PPO"]
assert len(mahjax_ron)==126 and all(r["choice"]=="Ron" for r in mahjax_ron)
assert sum(r["correct"]=="True" for r in mahjax_ron)==75
print(f"Verified 152 scenarios, 43 themes, {len(result):,} responses and viewer data.")
