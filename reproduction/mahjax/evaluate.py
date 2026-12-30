import argparse, json, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
import mahjax
from mahjax.common.hand import Hand
from mahjax.mahjong_4p.state import EnvState, PlayerStateArrays, RoundState

A=mahjax.Action
env=mahjax.make('red_4p',round_mode='half')
TILES=[str(i)+s for s in 'mps' for i in range(1,10)]+list('ESWNPFC')+['5mr','5pr','5sr']
T={s:i for i,s in enumerate(TILES)}
def tile(t): return T[t]
def typ(t): return (t-34)*9+4 if t>=34 else t
def counts(h): return np.bincount([typ(t) for t in h],minlength=34).astype(np.int8)
def tcounts(h): return np.bincount(h,minlength=37).astype(np.int8)
def meld_code(action,t,src):
    return (int(t>=34)<<15)|(src<<13)|(typ(t)<<7)|action
def call_action(e):
    k=e['type']; t=tile(e['pai']); cons=[tile(p) for p in e['consumed']]
    red=any(x>=34 for x in cons)
    if k=='pon': return A.PON_RED if red else A.PON
    if k=='daiminkan': return A.OPEN_KAN
    if k=='chi': return A.CHI_L+2*(typ(t)-min(map(typ,cons+[t])))+int(red)
    raise ValueError(e)
wait_fn=jax.jit(jax.vmap(Hand.can_ron,in_axes=(None,0)))
@lru_cache(None)
def wait_cached(ct):
    return np.asarray(wait_fn(jnp.asarray(ct,dtype=jnp.int8),jnp.arange(34)))
def waits(h): return wait_cached(tuple(counts(h)))
def j(a): return jnp.asarray(a)
def arr(a,d): return np.asarray(a,dtype=d)
def build(c, strict=True):
    start=c['events'][1]; focus=c['events'][0]['id']; assert focus==0
    h=[tile(t) for t in start['tehais'][focus]]
    cache=waits(h)
    rivers=[[] for _ in range(4)]; melds=[[] for _ in range(4)]; history=[]
    concealed=np.ones(4,bool); riichi=np.zeros(4,bool); ippatsu=np.zeros(4,bool); reach_pending=np.zeros(4,bool)
    score=np.array(start['scores'],np.int32)//100
    sticks=start['kyotaku']; doras=[tile(start['dora_marker'])]
    draw=-1; target=-1; last_player=-1; temporary=False; permanent=False
    wall=70; kan_count=0
    # Own waits are cached on discard / rinshan, not on ordinary draw or immediate post-call.
    for idx,e in enumerate(c['events'][2:],2):
        k=e['type']; p=e.get('actor',-1)
        if k=='tsumo':
            wall-=1 # Each replacement draw uses the same total of available tiles (one moved to dead wall).
            target=-1
            draw=tile(e['pai']) if p==focus else -1
            if p==focus:
                cache=waits(h)
                h.append(draw)
                if not riichi[focus]: temporary=False
        elif k=='dahai':
            t=tile(e['pai']); is_tsumo=bool(e['tsumogiri'])
            history.append([p,t,int(is_tsumo)])
            river_code=t|(int(reach_pending[p])<<6)|(int(is_tsumo)<<8)
            rivers[p].append(river_code)
            if p==focus:
                h.remove(t); cache=waits(h)
            elif cache[typ(t)] and idx!=len(c['events'])-1:
                temporary=True
                if riichi[focus]: permanent=True
            ippatsu[p]=False
            draw=-1; target=t; last_player=p
        elif k in ('pon','chi','daiminkan'):
            t=tile(e['pai']); src=(e['target']-p)%4; action=call_action(e)
            assert rivers[e['target']] and (rivers[e['target']][-1]&63)==t
            mt=1 if k=='pon' else 2 if k=='daiminkan' else 3+(action-A.CHI_L)//2
            rivers[e['target']][-1] |= (1<<7)|(src<<9)|(mt<<11)
            melds[p].append(meld_code(action,t,src))
            history.append([p,action,-1]); concealed[p]=False; ippatsu[:]=False
            if p==focus:
                for s in e['consumed']: h.remove(tile(s))
                if not riichi[focus]: temporary=False
            if k=='daiminkan': kan_count+=1
            draw=-1; target=-1
        elif k=='ankan':
            ts=[tile(t) for t in e['consumed']]; t=typ(ts[0]); assert all(typ(x)==t for x in ts)
            melds[p].append(meld_code(37+t,t,0)); history.append([p,37+t,-1]); ippatsu[:]=False
            if p==focus:
                for v in ts: h.remove(v)
            kan_count+=1; draw=-1; target=-1
        elif k=='dora': doras.append(tile(e['dora_marker']))
        elif k=='reach': history.append([p,A.RIICHI,-1]); reach_pending[p]=True
        elif k=='reach_accepted':
            assert reach_pending[p] and not riichi[p]; reach_pending[p]=False; riichi[p]=True; ippatsu[p]=True
            score[p]-=10; sticks+=1
        else: raise ValueError(e)
    assert wall==c.get('live_wall_count',wall), (c['key'],wall,c['live_wall_count'])
    assert all(len(v)<=24 for v in rivers) and all(len(v)<=4 for v in melds)
    assert len(h)==(14 if c['events'][-1]['type']=='tsumo' else 13)-3*len(melds[focus]),(c['key'],h,melds[focus])
    assert len(doras)<=5
    discarding=c['events'][-1]['type']=='tsumo'
    def action_ids(a):
        k=a['type']
        if k=='none': return [A.PASS]
        if k=='hora': return [A.TSUMO if discarding else A.RON]
        if k=='ryukyoku': return [A.KYUUSHU]
        if k=='dahai':
            t=tile(a['pai']); assert h.count(t)
            return ([A.TSUMOGIRI] if t==draw else [])+([t] if t!=draw or h.count(t)>=2 else [])
        if k in ('pon','chi','daiminkan'): return [call_action(a)]
        raise ValueError(a)
    action_map={}
    for a in c['legal_actions']:
        for n in action_ids(a):
            if n in action_map: assert action_map[n]==a,(c['key'],n,action_map[n],a)
            action_map[n]=a
    legal=np.zeros(87,bool); legal[list(action_map)]=True
    # Native env legal_mask for the focus is supplied by benchmark. Check its discard
    # options against the reconstructed own hand and ensure Ron is consistent with waits.
    if discarding:
        assert {tile(a['pai']) for a in c['legal_actions'] if a['type']=='dahai'}==set(h)
    if legal[A.RON]:
        assert cache[typ(target)],(c['key'],h,target)
        assert not temporary and not permanent,(c['key'],'temp furiten')
    furiten_discard=any(cache[typ(code&63)] for code in rivers[focus])
    if legal[A.RON]: assert not furiten_discard,(c['key'],'discard furiten')
    # Final discard with no legal Ron and a matching wait creates temporary furiten in MahJax.
    if not discarding and cache[typ(target)] and not legal[A.RON]: temporary=True
    r=np.full((4,24),65535,np.uint16)
    m=np.full((4,4),65535,np.uint16)
    for p in range(4): r[p,:len(rivers[p])]=rivers[p]; m[p,:len(melds[p])]=melds[p]
    hist=np.full((3,200),-1,np.int8)
    if history: hist[:,:len(history)]=np.asarray(history,np.int8).T
    hand=np.zeros((4,34),np.int8); hand[focus]=counts(h)
    hand37=np.zeros((4,37),np.int8); hand37[focus]=tcounts(h)
    can=np.zeros((4,34),bool); can[focus]=cache
    masks=np.zeros((4,87),bool); masks[focus]=legal
    fbd=np.zeros(4,bool); fbd[focus]=furiten_discard
    fbp=np.zeros(4,bool); fbp[focus]=temporary or permanent
    dealer=start['oya']; wind='ESWN'.index(start['bakaze'])
    p=PlayerStateArrays(hand=j(hand),hand_with_red=j(hand37),can_win=j(can),legal_action_mask=j(masks),melds=j(m),river=j(r),riichi=j(riichi),ippatsu=j(ippatsu),is_hand_concealed=j(concealed),furiten_by_discard=j(fbd),furiten_by_pass=j(fbp))
    rs=RoundState(action_history=j(hist),round_step=j(np.int32(len(history))),round=j(np.int8(wind*4+start['kyoku']-1)),round_limit=j(np.int8(7)),honba=j(np.int32(start['honba'])),kyotaku=j(np.int8(sticks)),score=j(score),dealer=j(np.int8(dealer)),seat_wind=j(arr((np.arange(4)-dealer)%4,np.int8)),dora_indicators=j(arr(doras+[-1]*(5-len(doras)),np.int8)),last_draw=j(np.int8(draw)),last_player=j(np.int8(last_player)),target=j(np.int8(target)),next_deck_ix=j(np.int32(13+wall)),last_deck_ix=j(np.int8(14)))
    state=EnvState(current_player=j(np.int8(focus)),players=p,round_state=rs,legal_action_mask=j(legal))
    return state, action_map, h

def signature(a):
    # References may omit actor and may use different order of consumed tiles.
    return (a['type'],a.get('pai'),tuple(sorted(a.get('consumed',[]))))
def agrees(a,r):
    if 'discard' in r: return a['type']=='dahai' and a.get('pai')==r['discard'] and not r.get('riichi',False)
    if a['type']!=r['type']: return False
    return all(a.get(k)==r[k] for k in ['pai'] if k in r) and ('consumed' not in r or sorted(a.get('consumed',[]))==sorted(r['consumed']))
def main():
    parser=argparse.ArgumentParser(description="Evaluate the released MahJax PPO checkpoint on the fixed strategic benchmark.")
    parser.add_argument("--core", type=Path, default=Path(__file__).resolve().parents[2]/"data/core.json")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    for path, expected in [(args.core, "a48a14c24ef5afb89847d2304bc45db89bc230743ef92dc52a9f48fb11bc8c95"),
                           (args.checkpoint_dir/"red_4p_ppo_v0.msgpack", "f6b032d86c7120c735aaaa0c465fbdc8b23ab1a506d2f37d1946af9e60cdc47b")]:
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=expected: raise ValueError(f"SHA-256 mismatch: {path}: {actual}")
    cases=json.loads(args.core.read_text()); rows=[]; valid=[]
    for i,c in enumerate(cases):
        try:
            s,am,h=build(c)
            valid.append((c,s,am,h))
        except Exception as e:
            rows.append({'key':c['key'],'error':repr(e)})
            print('BUILD ERROR',c['key'],repr(e),flush=True)
    print('Built',len(valid),'of',len(cases),'wait cache',wait_cached.cache_info(),flush=True)
    model=mahjax.make_baseline_model('red_4p_ppo_v0',download_dir=str(args.checkpoint_dir))
    print('Model loaded',flush=True)
    # Compile observation + inference once for single-state CPU execution.
    @jax.jit
    def predict(s):
        obs=env.observe(s)
        logits,value=model(obs)
        return logits,value,obs['tiles_seen'],obs['wall_remaining'],obs['can_win']
    for i,(c,s,am,h) in enumerate(valid):
        try:
            logits,value,seen,wall,can=predict(s)
            logits=np.asarray(logits); seen=np.asarray(seen)
            assert np.all(np.isfinite(logits))
            assert (seen>=0).all() and (seen<=4).all(),seen
            assert int(wall)==c.get('live_wall_count',int(wall))
            ids=list(am); a=max(ids,key=lambda x:float(logits[x])); response=am[a]
            correct=any(agrees(response,r) for r in c['proposed_actions'])
            probs=np.exp(logits[ids]-max(logits[ids])); probs=probs/probs.sum()
            rows.append({'key':c['key'],'category':c['benchmark_category'],'theme_ids':c['theme_ids'],'choice':response,'reference':c['proposed_actions'],'correct':correct,'logit':float(logits[a]),'value':float(value),'legal_logits':{str(k):float(logits[k]) for k in ids},'selected_action_id':a,'legal_actions_by_id':{str(k):v for k,v in am.items()},'legal_probabilities':{str(k):float(p) for k,p in zip(ids,probs)}})
        except Exception as e:
            rows.append({'key':c['key'],'error':repr(e)})
            print('PRED ERROR',c['key'],repr(e),flush=True)
        if i%10==0: print('progress',i+1,'/',len(valid),flush=True)
        if i%10==0 or i==len(valid)-1: args.output.write_text(json.dumps(rows,indent=2)+'\n')
    print('RESULT',Counter(r.get('correct','ERROR') for r in rows),flush=True)
    if len(rows)!=len(cases) or any('error' in r for r in rows): raise RuntimeError('Incomplete evaluation; do not publish partial results')
    for cat in sorted(set(r.get('category','ERROR') for r in rows)):
        print(cat,Counter(r.get('correct','ERROR') for r in rows if r.get('category','ERROR')==cat))
    themes=defaultdict(list)
    for r in rows:
        for theme in r.get('theme_ids',[]):themes[theme].append(r['correct'])
    print('themes exact',sum(all(v) for v in themes.values()),len(themes),flush=True)

if __name__=='__main__':main()
