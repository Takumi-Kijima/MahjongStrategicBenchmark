# MahJax PPO reproducibility

We evaluate the released four-player red-five PPO policy, `red_4p_ppo_v0`, from [MahJax](https://github.com/nissymori/mahjax) ([paper](https://arxiv.org/abs/2605.20577), [model card / checkpoint](https://huggingface.co/nissymorimori/mahjax-baselines)). The [authors' PPO example](https://github.com/nissymori/mahjax/blob/main/examples/ppo/README.md) reports training from scratch by pure self-play (~18 million East–South games, 16 hours on eight A100s), and reports direct play against Mortal-S42. This comparison is reported in the repository, not assumed to be a result of the paper.

## Protocol

- Python 3.12, MahJax 0.4.1, JAX 0.12.2 (CPU), Flax 0.12.12, RiichiEnv 0.4.11.
- Official unmodified weights. The SHA-256 of the checkpoint and the fixed 152-scenario dataset are pinned in `checksums.txt` and checked in `evaluate.py`. The checkpoint is downloaded from the authors, not duplicated in this repository.
- Reconstruct the focal player's visible state from each partial MJAI history, then call the native `env.observe` and `make_baseline_model`. Opponents' concealed hands and the actual wall are not reconstructed. There is no rollout, retraining, reference-action input to the policy, or extra winning guard.
- Use the benchmark's legal action list to mask native logits. Duplicate native discard choices (tedashi and tsumogiri for the same tile) are mapped back to a benchmark action. Choose by greedy argmax over legal native IDs. Report probability of the mapped action (sum over equivalent legal IDs); reference probability sums the probability of acceptable reference actions. These probabilities are not estimates of win probability.
- The [native observation implementation](https://github.com/nissymori/mahjax/blob/v0.4.1/mahjax/mahjong_4p/observation.py#L313-L320) and [PPO features](https://github.com/nissymori/mahjax/blob/v0.4.1/mahjax/baselines/ppo_feature.py#L127-L138) include all four scores, round information, honba and riichi deposits. The PPO training reward is raw score change plus the authors' placement bonuses, not Tenhou dan points; some benchmark reference decisions may differ from an agent's own optimal reward-maximizing choice.

## Reproduce the decisions

From the repository root, using a separate Python 3.12 environment:

```bash
python3.12 -m venv .venv-mahjax
source .venv-mahjax/bin/activate
pip install -r reproduction/mahjax/requirements.txt
mkdir -p /tmp/mahjax-checkpoint
curl -fL https://huggingface.co/nissymorimori/mahjax-baselines/resolve/main/red_4p_ppo_v0.msgpack \
  -o /tmp/mahjax-checkpoint/red_4p_ppo_v0.msgpack
python reproduction/mahjax/evaluate.py --checkpoint-dir /tmp/mahjax-checkpoint \
  --output results/mahjax_ppo_raw.json
python reproduction/mahjax/integrate.py
python verify.py
```

Saved raw logits, action mappings and probabilities: [results/mahjax_ppo_raw.json](../../results/mahjax_ppo_raw.json). The integration script preserves the existing model results and benchmark references, independently replays each scenario in RiichiEnv, regenerates MahJax's summary rows, and updates the embedded viewer.

## Validation and caveats

- All 152 histories reconstructed successfully. Derived wall counts agree for the 148 cases with explicit wall counts; the remaining four are derived from history.
- Independently replayed all 152 scenarios in RiichiEnv 0.4.11: the complete published legal action sets and all 152 MahJax selections agree with the replay engine.
- Sampled native MahJax states: 249/249 exact native observation-field and mapped legal-mask matches in 16 call-biased random trajectories; 148/148 exact matches in 12 greedy PPO trajectories, including two Ron offers. The final validation script stops at round resets, including dealer repeats. The two suites cover supported decisions after calls (including kans) and after riichi acceptance.
- The public-history adapter is specifically for the published scenario format, not a general MJAI agent. These sampled native-state tests do not establish exact observation fidelity for every possible rare Mahjong state or every unsupported history/action type (e.g. kakan and riichi declaration subnodes). The legal list for the benchmark is supplied externally; RiichiEnv legality validation is not a claim of independently reconstructing the MahJax simulator's hidden state.

```bash
python reproduction/mahjax/validate_adapter.py --games 16 --seed 117
python reproduction/mahjax/validate_adapter.py --games 12 --seed 201 \
  --checkpoint-dir /tmp/mahjax-checkpoint
```

See [evaluation log](evaluation.log), [random validation log](validation_random.log), and [PPO validation log](validation_policy.log).

## Results

88/152 correct decisions (57.9%); 5/43 exact themes (11.6%). On the 126 legal Ron offers, the model chose Ron every time: 75 reference-Ron and 51 reference-Pass decisions. Both the original pilot and an independent rerun using the pinned files produced the same 152 choices and grades.
