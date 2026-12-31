# Results

English | [中文](RESULTS.zh.md)

All numbers: Ascension 10, the official game code of version 0.115.0 run without graphics by our host, the network always takes its best action, percent ± 1 standard error. A game that ends without a win for any reason counts as lost.

## Final evaluation

The seeds were never used before. Two checkpoints were played, and the rule for choosing between them was written down first; the released one is update 67,219.

| Players | Line-ups | Games | Win rate |
|---|---|---|---|
| 2 | 21 | 48,384 | **95.61 ± 0.09** |
| 3 | 56 | 6,048 | **99.82 ± 0.06** |
| 4 | 126 | 6,048 | **99.98 ± 0.02** |

Because the better of two checkpoints was taken on these same games, the two-player number may be a little too high (the other one had 95.25). The games of [team play](TEAMPLAY.md) are an independent check on other seeds: 95.73 ± 0.16 % in 16,800 two-player games, 5,589 of 5,600 with three players and 5,040 of 5,040 with four.

95 % intervals (Wilson): 95.42–95.79, 99.67–99.90 and 99.91–100.00.

All these games were played on the batched GPU path of the actors. The reference class `src/spiral_policy.py` chose the same action in 1,042 of 1,092 decisions, the others being near ties ([details](INTERFACE.md#many-games-at-once)); its own win rate was not measured.

Two-player line-ups, 2,304 games each, worst first:

| Line-up | Win rate |
|---|---|
| FOOL+FOOL | 84.8 ± 0.7 |
| DEFECT+FOOL | 88.8 ± 0.7 |
| FOOL+SILENT | 92.2 ± 0.6 |
| DEFECT+DEFECT | 93.5 ± 0.5 |
| FOOL+REGENT | 93.5 ± 0.5 |
| FOOL+NECROBINDER | 93.8 ± 0.5 |
| FOOL+IRONCLAD | 94.0 ± 0.5 |
| NECROBINDER+NECROBINDER | 97.0 ± 0.4 |
| IRONCLAD+IRONCLAD | 97.0 ± 0.4 |
| DEFECT+REGENT | 97.0 ± 0.4 |
| DEFECT+NECROBINDER | 97.2 ± 0.3 |
| NECROBINDER+SILENT | 97.3 ± 0.3 |
| DEFECT+SILENT | 97.3 ± 0.3 |
| IRONCLAD+SILENT | 97.4 ± 0.3 |
| DEFECT+IRONCLAD | 97.7 ± 0.3 |
| REGENT+REGENT | 97.7 ± 0.3 |
| IRONCLAD+NECROBINDER | 97.8 ± 0.3 |
| REGENT+SILENT | 97.8 ± 0.3 |
| NECROBINDER+REGENT | 98.5 ± 0.3 |
| IRONCLAD+REGENT | 98.7 ± 0.2 |
| SILENT+SILENT | 98.7 ± 0.2 |

Fool is the weak spot: 91.2 % with at least one Fool, 97.4 % without. Every game with its seed is in [final-eval.csv](final-eval.csv), and `examples/play.py --list` plays them again. Seven games have the result `floor_cap`: they were stopped after too many decisions on one floor and count as lost; `play.py` has no such limit. Card choices and more about line-ups: [team play](TEAMPLAY.md).

## Compared with other public networks

**Co-op.** We searched GitHub, arXiv and the web on 31 December 2026. These public networks report co-op win rates at Ascension 10, without search except where the note says that it is not stated:

| Network | 2 players | 3 players | 4 players | Parameters | Measured in |
|---|---|---|---|---|---|
| **CoSpiral** | **95.6** (48,384 games) | **99.8** (6,048) | **99.98** (6,048) | 19 M | the game's own code, 0.115.0 |
| [Anthony's Bane](https://github.com/waaadreamer/anthony-bane) v4.2 | 93.9\* (5,376) | – | – | 140 M | a C++ simulator of 0.115.0 rewritten by its author, not the official game |
| [sts2-ai](https://github.com/lithegreat/sts2-ai) 0.4.0 | 70.6 (160) | 90.0 (100) | 98.6 (140) | 19 M, spirenet-universal trained further | SpireNet's host |
| [spirenet-universal](https://github.com/plebrother/spirenet-universal) | 62.4 (4,200) | – | 95.0 (6,300) | 19 M | SpireNet's host, 0.114.0 |
| [BotTheSpire](https://github.com/andrew-erlanger/BotTheSpire) | 46.9 (32) | 81.2 (32) | 92.2 (64) | 19 M | headless, version not stated; trained for four players, the numbers for two and three are its author's tests without training on them |

\* Anthony's Bane only: reported by its author and measured in a simulator that the author rewrote, not on the official game. CoSpiral is measured on the official game code. The place is our reading of its code; its report does not name one, nor whether search was used with two players. A rewritten simulator can differ from the game, and a network can come to rely on such differences, so we would expect less than 93.9 on the official game. That is an expectation: we have not run it.

**These are the authors' own numbers, not one common test.** Hosts, game versions, line-ups and the number of games differ. The table shows the latest release of each project. CoSpiral has the highest number with two and three players. With four, two earlier releases of sts2-ai report 140 wins in 140 games, which cannot be told apart from our 99.98 %. The nearest one with two players is Anthony's Bane: 1.7 points behind, in its author's simulator (\*). It is higher than ours in 2 of 21 line-ups and equal in one, all within the error. [TowerPair](https://github.com/ginka-j/TowerPair) also has networks trained for two players, but we found its win rates only in videos.

![Two-player win rate of three networks for each line-up](img/public-comparison.en.png)

CoSpiral: 2,304 games per line-up. Anthony's Bane: 256, its own report. spirenet-universal: 200, its own report. Data: [two-player-line-ups-public.csv](experiments/two-player-line-ups-public.csv).

**Only game version 0.115.0** (for sts2-ai we infer it). Win rates in percent, with wins and games for the small tests:

| Network | 2 players | 3 players | 4 players | Who measured |
|---|---|---|---|---|
| **CoSpiral** | **95.6** (48,384 games) | **99.8** (6,048) | **99.98** (6,048) | we |
| sts2-ai 0.4.0 | 70.6 (113 / 160) | 90.0 (90 / 100) | 98.6 (138 / 140) | [its author](https://github.com/lithegreat/sts2-ai/releases) |
| sts2-ai 0.3.5 | 65.6 (105 / 160) | 95.0 (95 / 100) | 98.6 (138 / 140) | its author |
| sts2-ai 0.3.4 | 65.6 (105 / 160) | 93.0 (93 / 100) | 100 (140 / 140) | its author |
| sts2-ai 0.3.1 | 60.6 (97 / 160) | 91.0 (91 / 100) | 100 (140 / 140) | its author |
| spirenet-universal | 62.2 (373 / 600) | 87.3 (227 / 260) | 97.3 (642 / 660) | we |
| spirenet-universal | 59.2 (161 / 272) | 91.1 (41 / 45) | 95.2 (60 / 63) | [the author of sts2-ai](https://github.com/lithegreat/sts2-ai-research/blob/main/docs/SPIRENET_COOP.md) |
| Anthony's Bane v4.2 | 93.9\* (5,050 / 5,376) | – | – | its author, in the author's simulator\* |

The release notes of sts2-ai do not name the game version of these tests; the mod needs 0.115.0, and its research notes name a 0.115.0 host. Two parties measured spirenet-universal independently, and the numbers agree within their errors.

**Played against each other on the same games.** We ran the released weights of spirenet-universal on our host. On the same 600 two-player games CoSpiral won 577 and spirenet-universal 373, a difference of 34.0 ± 2.0 points. 210 games were won only by CoSpiral, 6 only by spirenet-universal ([every game](experiments/same-600-games.csv)). With other games, spirenet-universal won 87.3 ± 2.1 % with three players (260 games) and 97.3 ± 0.6 % with four (660). We have not run the other networks.

**Is the comparison with spirenet-universal fair?**

- *Game version.* spirenet-universal was trained on 0.114.0 and played here on 0.115.0, with its own card table and its own input. This seems to cost it little: it won 62.2 % here and 62.4 % in its own report. On 600 solo games with the same seeds it won 369 here and 359 there. Its page warns that Fool changed in 0.115.0, but line-ups with a Fool did not suffer either: 39.5 % here and 39.1 % in its report, the others 71.3 % and 71.8 %.
- *Training.* Ours had far more of it: about 7.2 billion decisions trained on, against 0.36 billion. This compares two released networks, not two methods.
- *The 600 games* are the ones we followed during training. The final evaluation used fresh seeds and gave a very similar number.
- *Broken games* count as lost for both. For spirenet-universal that was 3 of the 600 here, and 3.1 % of the four-player games in its own report. This explains part of the gap between its 95.0 % and our 97.3 %.
- Different programs ran the two networks, on the same host.

**Solo.** Do not use our network there. During training its solo play fell from about 90 % to a low near 80 % and ended at about 84 to 85 % ([why](EXPERIMENTS.md#8-why-we-dropped-solo-games)). Public networks for solo play, some with one network per character and some with one for all six:

| Network | Solo win rate, Ascension 10 | Source |
|---|---|---|
| [SpireNet v2.2](https://github.com/YuuLuo/spirenet), one per character | 91.8 on average | its release page, and the same on our host |
| [Anthony's Bane](https://github.com/waaadreamer/anthony-bane) v4.1, one network with 140 M parameters | 88.9 without search, 90.3 with search | its author, in the author's simulator, not the official game |
| [spirenet-universal](https://github.com/plebrother/spirenet-universal), one network | 67.7 | its own report, 0.114.0 |
| [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) | 62 to 77 without search, 68 to 80 with search, by character | its report, older game versions |

Solo and co-op win rates cannot be compared with each other: they are different games.

## What limits these numbers

- They were measured with one host. If that host differs from the real game somewhere, the network may have adapted to it. Graphics, files and timing are patched out and the host answers the game's prompts. We have not compared it with the normal game window or tested with real players.
- The network sees all hands. In co-op this is information the team may share ([why](ALGORITHM.md#why-not-one-decider-per-player)), but it is not a partner for a player who keeps their hand to themselves.
- Ascension 10 only.

## How much training

| Main run | Amount |
|---|---|
| Decisions played | **10.0 billion** |
| of these trained on (estimated from 76 log entries) | about 7.2 billion; the rest were near-certain and thinned out ([settings](ALGORITHM.md#ppo-settings)) |
| Complete games played | **about 6.4 million** |
| of these with 1 / 2 / 3 / 4 players | 1.23 / 4.44 / 0.35 / 0.35 million |
| Updates | 67,219, most of them of 155,648 decisions |

Two-player play was close to its final level after about 5.2 billion decisions (about 94 %); the rest added about one more point. Three and four players were at about 99.6 % or more from about 4 billion decisions on.

Not counted here: our first run, whose network taught this one team play (1.0 billion decisions up to that point), and the training of SpireNet's solo models.

## Throughput

**The learner reaches 38 % MFU** (model FLOPs utilization: the floating point operations the network needs, divided by what the GPU could do at its dense BF16 peak). Measured in a benchmark of the whole learner on one GPU, with recorded training decisions.

**On one GPU model, MFU rose about 7 times.** Before: our first version in live training. After: a benchmark of the present learner. The two sides were not measured the same way: the first version ran on several GPUs, the benchmark on one, and a running training also waits for data, so part of the gain may come from that. The gain also includes the larger network, which does more useful work per decision.

These are separate measurements on different GPU models and must not be combined. We do not name the models, so readers cannot check the two numbers. The actors are not included.

Where it comes from, each part measured on its own, before and after:

| Part | Gain | How |
|---|---|---|
| Data sent from actor to learner | about 20 times smaller | packed sparse rows, compressed (`src/packrows.py`, `src/rowwire.py`) |
| Decoding a row in the learner | about 40 times faster | C (`native/`) |
| Merging the records of several seats | about 10 times faster | C, same result on all 223 test decisions |
| Network shape, trunk only | 4.4 times the parameters in 2.1 times the time | 512 × 4 instead of 192 × 6 ([experiment 7](EXPERIMENTS.md#7-network-shape)) |
| Transformer trunk, training | 18 % less time per decision | no padding, fused attention and SwiGLU kernels with a hand-written backward pass, no biases (`src/fused_trunk.py`) |
| Whole learner step | another 17 % less time per decision | sparse input layer (`src/frontv2.py`) |

Batches use a few fixed shapes, so that the GPU work can be recorded once and replayed (`src/spire/trainstep.py`); we did not measure that part alone. The gains in the table cannot be multiplied: they concern different parts.
