"""Refresh MahJax PPO rows and embedded viewer data from saved inference.

Run with the pinned RiichiEnv dependency. Existing response rows, scenarios,
references and historical viewer data are preserved. Re-running is idempotent.
"""
import base64
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from riichienv import RiichiEnv

ROOT = Path(__file__).resolve().parents[2]
MODEL = "MahJax PPO"

def read_csv(path):
    with (ROOT/path).open(newline="") as f:
        reader=csv.DictReader(f)
        return reader.fieldnames, list(reader)

def write_csv(path, fields, rows):
    with (ROOT/path).open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def read_json(path):
    return json.loads((ROOT/path).read_text())

def compact(v):
    return json.dumps(v,ensure_ascii=False,separators=(",",":"))

def action_signature(a):
    return (a["type"],a.get("pai"),tuple(sorted(a.get("consumed",[]))))

def agrees(a,r):
    if "discard" in r:
        return a["type"]=="dahai" and a.get("pai")==r["discard"] and not r.get("riichi",False)
    return a["type"]==r["type"] and all(a.get(k)==r[k] for k in ["pai"] if k in r) and ("consumed" not in r or sorted(a.get("consumed",[]))==sorted(r["consumed"]))

def label(a):
    if a["type"]=="dahai": return "Discard "+a["pai"]
    return {"none":"Pass","hora":"Ron","pon":"Pon","chi":"Chi","daiminkan":"Open kan","ryukyoku":"Abortive draw"}[a["type"]]

def mean(values):
    return math.fsum(values)/len(values)

def main():
    cases=read_json("data/core.json")
    raw=read_json("results/mahjax_ppo_raw.json")
    by_key={r["key"]:r for r in raw}
    assert len(cases)==len(by_key)==len(raw)==152
    assert set(by_key)=={c["key"] for c in cases}
    _, memberships=read_csv("data/scenario_theme_membership.csv")
    themes=defaultdict(set)
    for r in memberships: themes[r["theme_id"]].add(r["key"])
    category_keys=defaultdict(set)
    entries={}; validation={}; decisions={}
    for c in cases:
        k=c["key"]; r=by_key[k]
        assert not r.get("error") and r["reference"]==c["proposed_actions"]
        assert r["category"]==c["benchmark_category"] and set(r["theme_ids"])==set(c["theme_ids"])
        acts=r["legal_actions_by_id"]; logits=r["legal_logits"]
        assert set(acts)==set(logits)==set(r["legal_probabilities"])
        assert {action_signature(a) for a in acts.values()}=={action_signature(a) for a in c["legal_actions"]}
        assert all(math.isfinite(v) for v in logits.values())
        best=str(r["selected_action_id"])
        assert logits[best]==max(logits.values()) and acts[best]==r["choice"]
        # Recompute masked softmax in float64, then collapse duplicate native
        # discard actions into the corresponding benchmark action probability.
        w={i:math.exp(v-logits[best]) for i,v in logits.items()}
        total=math.fsum(w.values())
        probs={i:v/total for i,v in w.items()}
        assert all(math.isclose(probs[i],r["legal_probabilities"][i],rel_tol=1e-5,abs_tol=1e-7) for i in probs)
        action=r["choice"]
        selected=math.fsum(p for i,p in probs.items() if action_signature(acts[i])==action_signature(action))
        reference=math.fsum(p for i,p in probs.items() if any(agrees(acts[i],a) for a in c["proposed_actions"]))
        correct=any(agrees(action,a) for a in c["proposed_actions"])
        assert correct==r["correct"]
        # Independently replay the published public history in RiichiEnv and
        # confirm the complete benchmark mask and selected response. The
        # start_game metadata uses this benchmark's numeric player ID; the
        # simulator requires only start_kyoku and subsequent events.
        native=RiichiEnv()
        for evt in c["events"][1:]:
            obs=native.observe_event(evt,0)
        assert obs is not None,k
        legal={repr(a) for a in obs.legal_actions()}
        assert {repr(obs.select_action_from_mjai(a)) for a in c["legal_actions"]}==legal,k
        assert repr(obs.select_action_from_mjai(action)) in legal,k
        status="correct" if correct else "incorrect"
        category=c["benchmark_category"]
        category_keys[category].add(k)
        ron_offer=any(a["type"]=="hora" for a in c["legal_actions"]) and c["events"][-1]["type"]=="dahai"
        entries[k]=dict(key=k,id=c["id"],category=category,theme_id=c["theme_id"],model=MODEL,group=c["group"],
            action=compact(action),choice=label(action),riichi=False,error="",grading_status=status,correct=correct,
            reference=compact(c["proposed_actions"]),ron_offer=ron_offer,reference_probability=reference,selected_probability=selected)
        validation[k]=dict(key=k,id=c["id"],model=MODEL,group=c["group"],action=compact(action),riichi=False,
            native_legal=True,reference_agreement=correct,grading_status=status)
        decisions[k]=dict(model=MODEL,action=action,choice=label(action),riichi=False,error=None,correct=correct,grading_status=status,
            native_scores=[dict(choice=label(acts[i]),kind="policy logit",value=logits[i],probability=probs[i],action_id=int(i),phase="decision") for i in sorted(logits,key=int)],
            reference_probability=reference,selected_probability=selected)

    def summary(category,keys):
        ts=[t for t in themes if themes[t]<=keys]
        n=sum(entries[k]["correct"] for k in keys)
        ex=sum(all(entries[k]["correct"] for k in themes[t]) for t in ts)
        ref=mean([entries[k]["reference_probability"] for k in sorted(keys)])
        return dict(category=category,model=MODEL,eligible=len(keys),correct=n,case_accuracy=n/len(keys),
            theme_memberships=sum(len(themes[t]) for t in ts),scored_themes=len(ts),exact_themes=ex,
            theme_exact_accuracy=ex/len(ts),mean_reference_probability=ref,case_accuracy_percent=100*n/len(keys),
            theme_exact_accuracy_percent=100*ex/len(ts),mean_reference_probability_percent=100*ref)

    overall=summary("Overall",set(entries))
    cats=[summary(cat,keys) for cat,keys in sorted(category_keys.items())]
    theme_rows=[]
    for t,keys in sorted(themes.items()):
        n=sum(entries[k]["correct"] for k in keys)
        ref=mean([entries[k]["reference_probability"] for k in sorted(keys)])
        theme_rows.append(dict(category=entries[next(iter(keys))]["category"],theme_id=t,model=MODEL,eligible=len(keys),
            correct=n,case_accuracy=n/len(keys),exact_correct=int(n==len(keys)),mean_reference_probability=ref,
            case_accuracy_percent=100*n/len(keys),mean_reference_probability_percent=100*ref))
    win_rows=[]
    for category,keys in [("Overall",set(entries)),*sorted(category_keys.items())]:
        vals=[entries[k] for k in keys if entries[k]["ron_offer"]]
        n=sum(r["correct"] for r in vals)
        wins=sum(r["choice"]=="Ron" for r in vals)
        passes=sum(r["choice"]=="Pass" for r in vals)
        wrong_win=sum(r["choice"]=="Ron" and not r["correct"] for r in vals)
        wrong_pass=sum(r["choice"]=="Pass" and not r["correct"] for r in vals)
        assert wins+passes==len(vals)
        win_rows.append(dict(category=category,model=MODEL,eligible=len(vals),correct=n,accuracy_percent=100*n/len(vals),
            selected_ron=wins,selected_pass=passes,insufficient_ron_accepted=wrong_win,sufficient_ron_declined=wrong_pass))
    assert (overall["correct"],overall["exact_themes"])==(88,5)
    assert (win_rows[0]["eligible"],win_rows[0]["selected_ron"],win_rows[0]["insufficient_ron_accepted"])==(126,126,51)

    # Preserve historical rows. Replace only this model's rows, grouping
    # case responses in their existing scenario order.
    for path,new in [("results/case_level_results.csv",list(entries.values())),("validation/response_validation.csv",list(validation.values())),
        ("results/overall_accuracy.csv",[overall]),("results/category_accuracy.csv",cats),("results/theme_results.csv",theme_rows),("results/winning_offer_summary.csv",win_rows)]:
        fields,old=read_csv(path)
        old=[r for r in old if r["model"]!=MODEL]
        if path in ("results/case_level_results.csv","validation/response_validation.csv"):
            grouped=defaultdict(list)
            for r in old: grouped[r["key"]].append(r)
            fresh={r["key"]:r for r in new}
            rows=[r for c in cases for r in [*grouped[c["key"]],fresh[c["key"]]]]
        else:
            rows=old+new
        write_csv(path,fields,rows)

    view=ROOT/"viewer.html"
    html=view.read_text()
    match=re.search(r"const PACKED_DATA=['\"]([^'\"]+)",html)
    assert match
    payload=json.loads(gzip.decompress(base64.b64decode(match[1])))
    payload["models"]=[m for m in payload["models"] if m!=MODEL]+[MODEL]
    payload["category_results"]=[r for r in payload["category_results"] if r["model"]!=MODEL]+[overall,*cats]
    payload["theme_results"]=[r for r in payload["theme_results"] if r["model"]!=MODEL]+[
        dict(r,theme=r["theme_id"].split(" / ",1)[1],valid=r["eligible"],illegal=0,engine_errors=0,missing=0) for r in theme_rows]
    for c in payload["cases"]:
        c["decisions"]=[r for r in c["decisions"] if r["model"]!=MODEL]+[decisions[c["key"]]]
        c["counts"]=dict(Counter(r["grading_status"] for r in c["decisions"]))
    payload["official_evaluation"]["responses"]=len(entries)*len(payload["models"])
    encoded=base64.b64encode(gzip.compress(compact(payload).encode(),mtime=0)).decode()
    html=html[:match.start(1)]+encoded+html[match.end(1):]
    html=html.replace("8 configurations · 1,216 valid responses.","9 configurations · 1,368 valid responses. MahJax PPO uses a replay observation adapter; see the ")
    # Link to the reproducibility details on the same published site.
    html=html.replace("see the </p>",'see the <a href="https://github.com/Takumi-Kijima/MahjongStrategicBenchmark/tree/main/reproduction/mahjax">evaluation notes</a>.</p>')
    html=html.replace("All 8 configurations","All 9 configurations")
    html=html.replace('esc(model||"All 13 configurations")+\' · \'+','esc(model||("All "+DATA.models.length+" configurations"))+\' · \'+')
    html=html.replace("approved eight configurations","approved nine configurations")
    view.write_text(html)
    print(f"Integrated {MODEL}: {overall['correct']}/152; {overall['exact_themes']}/43; 152/152 independent RiichiEnv legal masks and selections.")

if __name__=="__main__":
    main()
