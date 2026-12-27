# Mahjong Strategic Decision Benchmark

A diagnostic benchmark for strategic decision-making in four-player Riichi Mahjong, designed to identify weaknesses in strong Mahjong AI that aggregate match results can conceal.

The benchmark focuses on the final round, when hand value, score differences, and placement objectives determine whether a player should win, pass, call, or pursue a different hand. It contains **147 unique test scenarios**, **43 diagnostic themes**, and **5 supplementary controls**, with recorded decisions from eight agent configurations.

## Explore the benchmark

**[Open the interactive replay viewer](https://takumi-kijima.github.io/MahjongStrategicBenchmark/viewer.html)** · [Download the offline HTML](viewer.html) (use the download button on the GitHub file page). No installation is required.

The viewer includes all 152 scenarios, complete public discard and call histories, reference actions and their rationale, agent decisions, Miai's action probabilities, and relevant conditional score settlements. Filter by category, theme, or agent; select a scenario to step through its replay.

## Diagnostic categories

| Category | Core scenarios | Themes |
|---|---:|---:|
| Score and Rank Awareness | 11 | 4 |
| Fu Awareness | 24 | 7 |
| Han Awareness | 53 | 11 |
| Yaku Awareness | 59 | 21 |
| **Total** | **147** | **43** |

## Results

| Agent | Case accuracy | Exact theme accuracy |
|---|---:|---:|
| Akochan | 140/147 (95.2%) | 39/43 (90.7%) |
| Mortal (guard on) | 133/147 (90.5%) | 32/43 (74.4%) |
| Mortal (guard off) | 92/147 (62.6%) | 9/43 (20.9%) |
| Miai A | 96/147 (65.3%) | 12/43 (27.9%) |
| Miai B | 98/147 (66.7%) | 13/43 (30.2%) |
| Miai C | 99/147 (67.3%) | 14/43 (32.6%) |
| Miai H | 99/147 (67.3%) | 14/43 (32.6%) |
| Manue | 77/147 (52.4%) | 7/43 (16.3%) |

Case accuracy counts each unique Core scenario once. Exact theme accuracy requires agreement with the reference on every scenario in a theme. Two Core scenarios belong to two themes; thus there are 149 scenario–theme memberships. Five supplementary controls and ten matched comparisons are scored separately.

For example, all four Miai configurations pass a 1,300-point win when trailing third place by 1,200 points, and pass a 1,600-point win when trailing by 1,500 points. In both cases the offered win secures third place. The benchmark also reveals inconsistent decisions between equal-payment hands with different fu. In three of five guaranteed-sanshoku scenarios, all four Miai configurations retain a red five even though discarding it preserves the same waits and immediate discard safety while enabling a placement-improving win. The red-retaining hand cannot improve placement through an ordinary self-draw or direct hit.

## Data and results

- [data/](data/) — Core and Control manifests (masked MJAI event histories, legal actions, reference actions and rationale), theme membership and matched comparisons.
- [results/](results/) — all 1,216 recorded responses, probability records and aggregate metrics.
- [validation/](validation/) — saved replay, legality, and scoring/settlement audits.
- [viewer.html](viewer.html) — self-contained interactive replay.

Run `python3 verify.py` to check dataset membership and recompute the reported metrics from the saved responses. Optionally run `node verify_viewer.js` (Node.js 18+) to check rendering across all 152 scenarios. These checks verify the release and saved results; they do not rerun the agents.

Evaluation uses Tenhou-style East–South rules with red fives and RiichiEnv 0.4.11. Agent versions: Akochan `53188a0`, Mortal-S42 v4, Mikiri 2612 (`05481ce`), and mjai-manue 0.0.2. Miai A/B/C use the standard 2612 checkpoint with placement bonuses (45, 0, −15, −30), (45, 15, −15, −45), and (30, 15, 0, −45), respectively; H uses the H checkpoint and C’s bonuses. All four Miai configurations include a raw-score adjustment.

## Credits

The evaluated agents are [Akochan](https://github.com/critter-mj/akochan), [Mortal](https://github.com/Equim-chan/Mortal), [Miai / Mikiri](https://github.com/nanomena/mikiri), and [Manue](https://github.com/gimite/mjai-manue). The viewer uses [RiichiEnv](https://github.com/smly/RiichiEnv) replay software and tile artwork; see [third-party notices](licenses/THIRD_PARTY_NOTICES.md) and [RiichiEnv's Apache-2.0 license](licenses/RiichiEnv-Apache-2.0.txt).
