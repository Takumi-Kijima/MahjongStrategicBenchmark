"""Compare reconstructed observations/masks to actual MahJax decision states.

Randomized, call-biased native trajectories; only consider single decision
states representable by the benchmark adapter. This is a sampled test, not
an exhaustive proof for every archived hand or for unsupported action types.
"""
import argparse
from collections import Counter

import jax
import numpy as np
import mahjax
from mahjax.ui import mjai
from mahjax.ui.rules import rules_for

from evaluate import env, A, build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument("--checkpoint-dir", help="Use the released greedy PPO instead of the call-biased random policy.")
    args=parser.parse_args()
    policy=None
    if args.checkpoint_dir:
        model=mahjax.make_baseline_model("red_4p_ppo_v0", download_dir=args.checkpoint_dir)
        @jax.jit
        def policy(state):
            logits,_=model(env.observe(state))
            return jax.numpy.argmax(jax.numpy.where(state.legal_action_mask, logits, -jax.numpy.inf))
    rules=rules_for("red_4p")
    init=jax.jit(env.init)
    step=jax.jit(env.step)
    observe=jax.jit(env.observe)
    counts=Counter()
    differences=Counter()
    coverage=Counter()
    for seed in range(args.seed,args.seed+args.games):
        key=jax.random.PRNGKey(seed)
        key,k=jax.random.split(key)
        state=init(k)
        state.current_player.block_until_ready()
        events=[{"type":"start_game","id":0}]+mjai.start_kyoku_events(rules,state)
        rng=np.random.default_rng(seed)
        game_counts=Counter()
        for i in range(160):
            legal=list(map(int,np.flatnonzero(np.asarray(state.legal_action_mask))))
            p=int(state.current_player)
            eligible=(p==0 and events[-1]["type"] in ("tsumo","dahai")
                and not bool(state.players.riichi[0])
                and not any(a in [A.RIICHI,A.TSUMO] or 37<=a<71 for a in legal)
                and not any(e["type"]=="kakan" for e in events))
            if eligible:
                ev=[]
                for a in legal:
                    if a<37 or a==A.TSUMOGIRI:
                        ev.append({"type":"dahai","actor":0,"pai":mjai.tile_to_mjai(a if a<37 else int(state.round_state.last_draw))})
                    elif a==A.PASS: ev.append({"type":"none","actor":0})
                    elif a==A.RON: ev.append({"type":"hora","actor":0})
                    elif a==A.KYUUSHU: ev.append({"type":"ryukyoku","actor":0})
                    elif A.PON<=a<=A.CHI_R_RED:
                        v=mjai._call_event(rules,state,a,0)
                        v.pop("target",None)
                        ev.append(v)
                    else: raise RuntimeError(a)
                c={"key":f"test-{seed}-{i}","events":events,"legal_actions":ev,
                   "live_wall_count":int(observe(state)["wall_remaining"])}
                game_counts["attempted"]+=1
                coverage[events[-1]["type"]]+=1
                for typ in ("ankan","daiminkan","pon","chi","reach_accepted"):
                    if any(e["type"]==typ for e in events): coverage["after_"+typ]+=1
                if A.RON in legal: coverage["ron_offer"]+=1
                if A.KYUUSHU in legal: coverage["kyuushu_offer"]+=1
                try:
                    reconstructed,am,_=build(c)
                    original=observe(state)
                    new=observe(reconstructed)
                    ds=[k for k in original if not np.array_equal(original[k],new[k])]
                    if set(am)!=set(legal): ds.append("legal_mask")
                    if ds:
                        differences.update(ds)
                        print("mismatch",seed,i,ds,flush=True)
                    else: game_counts["exact"]+=1
                except Exception as e:
                    print("error",seed,i,repr(e),flush=True)
                    game_counts["errors"]+=1
            if A.RON in legal or A.TSUMO in legal or A.KYUUSHU in legal: break
            calls=[a for a in legal if A.PON<=a<=A.CHI_R_RED or 37<=a<71]
            a=int(policy(state)) if policy is not None else int(rng.choice(calls if calls else legal))
            key,k=jax.random.split(key)
            next_state=step(state,a,k)
            next_state.current_player.block_until_ready()
            # A dealer repeat can reset the hand without advancing the round
            # number. Never append a new round to the previous round's MJAI history.
            if (bool(next_state.terminated) or bool(next_state.round_state.terminated_round)
                or int(next_state.round_state.round)!=int(state.round_state.round)
                or int(next_state.round_state.round_step)<int(state.round_state.round_step)
                or int(next_state.round_state.next_deck_ix)>int(state.round_state.next_deck_ix)): break
            events+=mjai.encode_step(rules,state,a,next_state)
            state=next_state
        counts.update(game_counts)
        print("seed",seed,dict(game_counts),flush=True)
    print("validation",dict(counts),"differences",dict(differences),flush=True)
    print("coverage",dict(coverage),flush=True)
    if counts["attempted"]==0 or counts["exact"]!=counts["attempted"]: raise SystemExit(1)

if __name__=="__main__": main()
