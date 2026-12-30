# Mahjong Strategic Decision Benchmark

A diagnostic benchmark for identifying strategic weaknesses in strong Riichi Mahjong AI that conventional performance measures, such as average placement, may overlook.

The benchmark contains **152 scenarios across 43 diagnostic themes**, focusing on the final round, where hand value, score differences, and placement objectives play a particularly important role.

## Interactive Replay Viewer

**[Open the Replay Viewer](https://takumi-kijima.github.io/MahjongStrategicBenchmark/viewer.html)**

Explore all 152 scenarios, including hands, discard histories, scores, reference actions, and decisions made by nine AI configurations.

No installation is required.

## Benchmark

| Category | Scenarios | Themes |
|---|---:|---:|
| Score and Rank Awareness | 16 | 4 |
| Fu Awareness | 24 | 7 |
| Han Awareness | 53 | 11 |
| Yaku Awareness | 59 | 21 |
| **Total** | **152** | **43** |

The scenarios evaluate whether agents appropriately account for scoring rules, hand value, and final placement when deciding whether to win, pass, call, or pursue a more valuable hand.

## Results

| Agent | Case Accuracy | Theme Exact Accuracy |
|---|---:|---:|
| Akochan | 95.4% | 90.7% |
| Mortal (Guard ON) | 90.8% | 74.4% |
| Mortal (Guard OFF) | 62.5% | 16.3% |
| Miai A | 65.8% | 25.6% |
| Miai B | 67.1% | 27.9% |
| Miai C | 67.8% | 30.2% |
| Miai H | 67.8% | 30.2% |
| MahJax PPO | 57.9% | 11.6% |
| Manue | 52.6% | 11.6% |

- Case Accuracy: Percentage of individual scenarios answered correctly.
- Theme Exact Accuracy: Percentage of diagnostic themes in which every scenario is answered correctly.

Evaluation follows Tenhou's East–South rules with red fives and without kiriage mangan. We evaluate Akochan, Mortal-S42 v4, Miai 2612, Manue 0.0.2, and MahJax PPO (MahJax 0.4.1, official `red_4p_ppo_v0` checkpoint). Mortal is evaluated with and without its winning guard.

Miai A, B, and C share the same checkpoint but use different placement bonuses:

| Configuration | 1st | 2nd | 3rd | 4th |
|---|---:|---:|---:|---:|
| A | 45 | 0 | −15 | −30 |
| B | 45 | 15 | −15 | −45 |
| C / H | 30 | 15 | 0 | −45 |

H uses a separate checkpoint with the same placement bonuses as C. All four configurations include a raw-score adjustment.

MahJax PPO is trained from scratch via self-play, without human replays. Its authors report approximately 18 million East–South games in 16 hours on eight A100 GPUs, and stronger aggregate results than Mortal-S42 in their [20,000-game-per-condition comparison](https://github.com/nissymori/mahjax/blob/main/examples/ppo/README.md#evaluation-results). We use greedy inference without a separate winning guard. Its training objective combines raw score change with placement bonuses (+35,000 / +5,000 / −15,000 / −25,000), not Tenhou dan points. The benchmark references need not be optimal under every training objective. See [evaluation protocol and verification](reproduction/mahjax/README.md) for the public-history observation adapter and its validation.

## Selected Findings

- MahJax PPO accepts all 126 legal Ron offers: 75 agree with the reference, whereas 51 are reference-Pass scenarios. It therefore makes no correct Ron-declining decision on this set, despite receiving score, honba and riichi-deposit information ([input features](https://github.com/nissymori/mahjax/blob/v0.4.1/mahjax/baselines/ppo_feature.py#L127-L138)). This is a benchmark-specific observation, not a claim about its behavior in all games.
- All four Miai configurations decline a 1,300-point win when trailing third place by 1,200 points, and a 1,600-point win when trailing by 1,500 points. In both scenarios, second place is far out of reach, and accepting the win immediately secures third place. MahJax PPO accepts both offers, contrasting with Miai's erroneous refusals under the benchmark reference.
- All four Miai configurations accept a 70-fu, three-han win but decline an 80-fu, three-han win under identical score distributions. Both hands pay 8,000 points.
- In five scenarios comparing a red five with a guaranteed sanshoku, discarding the red five preserves the same waits and immediate discard safety while enabling a placement-improving win. Retaining it leaves the player unable to escape fourth through an ordinary win at the current hand value. All four Miai configurations retain the red five in three of these scenarios, and Manue does so in all five.
- Three of the eight Nagashi Mangan scenarios are missed by every evaluated configuration. One requires breaking tenpai to preserve Nagashi Mangan, while the other two require calling pon to prevent an opponent's Nagashi Mangan. MahJax PPO is the only evaluated configuration that correctly calls pon in the remaining previously unanimously missed scenario (nagashi-C1).
- Mortal (Guard ON) answers all 53 Han Awareness scenarios correctly but only 17 of the 24 Fu Awareness scenarios.

## Data and Reproducibility

- [Data](data/) — Scenario histories, reference actions, and diagnostic themes.
- [Results](results/) — Individual agent responses, action probabilities, and aggregate results.
- [Validation](validation/) — Replay and scoring verification.
- [MahJax reproduction](reproduction/mahjax/) — Pinned checkpoint, inference adapter, native-observation tests, and result integration.
- [Offline Viewer](viewer.html) — Self-contained HTML replay viewer.

Run `python3 verify.py` to verify the dataset and reproduce the aggregate results from the recorded agent responses.

## Credits

Evaluated agents: [Akochan](https://github.com/critter-mj/akochan), [Mortal](https://github.com/Equim-chan/Mortal), [Miai / Mikiri](https://github.com/nanomena/mikiri), [Manue](https://github.com/gimite/mjai-manue), and [MahJax](https://github.com/nissymori/mahjax) ([paper](https://arxiv.org/abs/2605.20577), [checkpoint](https://huggingface.co/nissymorimori/mahjax-baselines)).

Scenario validation uses [RiichiEnv](https://github.com/smly/RiichiEnv) 0.4.11. See [third-party notices](licenses/THIRD_PARTY_NOTICES.md) for software and artwork credits.
