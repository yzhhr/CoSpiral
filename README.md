# CoSpiral

English | [中文](README.zh.md)

**One neural network plays the whole team in co-op Slay the Spire 2. At the highest difficulty it wins 95.6 % of its games with two players, 99.8 % with three and 99.98 % with four.**

No tree search, all six characters, 19 million parameters. It sees the hands and draw piles of the whole team, but not the hidden draw order. Trained with reinforcement learning: 10 billion decisions played, about 7 billion of them learned from. Tested on 60,480 games of the official game code. Released with [weights](weights/), training code and [experiments](docs/EXPERIMENTS.md), the failed ones too.

## Win rate

| Win rate, %, Ascension 10 | 2 players | 3 players | 4 players |
|---|---|---|---|
| **CoSpiral (ours)** | **95.6** | **99.8** | **99.98** |
| [Anthony's Bane](https://github.com/waaadreamer/anthony-bane) | 93.9\* | – | – |
| [sts2-ai](https://github.com/lithegreat/sts2-ai) | 70.6 | 90.0 | 98.6 |
| [spirenet-universal](https://github.com/plebrother/spirenet-universal) | 62.4 | – | 95.0 |
| [BotTheSpire](https://github.com/andrew-erlanger/BotTheSpire) | 46.9 | 81.2 | 92.2 |

**CoSpiral is measured on the official game**: the original game code, version 0.115.0, run without graphics.

\* Anthony's Bane only: measured in a simulator that its author rewrote in C++, not on the official game.

Numbers of the other networks are their authors' own, from separate tests (31 December 2026). [How we measure, and what the comparison does not show](#results).

## Win rate over training

![Win rate by number of players over both PPO runs](docs/img/training.en.png)

Grey: a smaller network learned to play in a team and then taught a larger one. White: the main run of the larger network. [How to read this chart](#reading-the-training-chart).

## Contents

| Section | What you find there | More |
|---|---|---|
| [Results](#results) | all numbers, how we measure, comparison | [results](docs/RESULTS.md), [team play](docs/TEAMPLAY.md) |
| [Training](#training) | method, scale, the four steps | [how it was trained](docs/ALGORITHM.md) |
| [What we learned](#what-we-learned-from-experiments) | findings, also from failures | [experiments](docs/EXPERIMENTS.md) |
| [Using the GPU well](#using-the-gpu-well) | the learner reaches 38 % MFU | [throughput](docs/RESULTS.md#throughput) |
| [Using the weights](#using-the-weights) | run it, repeat our results, connect a game | [interface](docs/INTERFACE.md), [columns](docs/COLUMNS.md) |
| [Installing](#installing) | requirements and four commands | |
| [What is where](#what-is-where) | map of the code | |
| [Licence and credits](#licence-and-credits) | MIT; built on SpireNet | [notice](NOTICE.md) |

## Results

Ascension 10, game version 0.115.0:

| Players | First run, start → end | Main run, start | **Main run, end** | 95 % interval | Games |
|---|---|---|---|---|---|
| 2 | 21 → 72 % | 69 % | **95.6 %** | 95.4 – 95.8 | 48,384 |
| 3 | 30 → 89 % | 91 % | **99.8 %** | 99.7 – 99.9 | 6,048 |
| 4 | 53 → 91 % | 97 % | **99.98 %** | 99.9 – 100 | 6,048 |

Fresh seeds, every line-up equally often, the network always takes its best action. The better of two checkpoints was chosen on these games; 16,800 other 2-player games gave 95.7 ± 0.2 % (one standard error). The other columns are rougher and come from other seeds: 300 to 600 games for the start of the main run. The first run was followed on very few games. Its start was measured on 40 to 56 games. Its end with two players is its last network, the teacher, on 210 games (152 won, ± 3 points; a slightly earlier checkpoint won 141 of the same games). With three and four players it is the average of the last nine checkpoints on the same 24 games; read the start and these two as ± 5 to 10 points. Played on the official game code, which a program of ours (the host, not public) runs without graphics; not tested with real players in the normal game window. More in [results](docs/RESULTS.md).

### Compared with other public networks

Win rates in percent at Ascension 10, as each author reports them (31 December 2026), without search unless noted:

| Network | 2 players | 3 players | 4 players | Parameters | Measured in |
|---|---|---|---|---|---|
| **CoSpiral** | **95.6** | **99.8** | **99.98** | **19 M** | **the official game**, 0.115.0 |
| [Anthony's Bane](https://github.com/waaadreamer/anthony-bane) v4.2 | 93.9\* | – | – | 140 M | a C++ simulator of 0.115.0 rewritten by its author, not the official game |
| [sts2-ai](https://github.com/lithegreat/sts2-ai) 0.4.0 | 70.6 | 90.0 | 98.6 | 19 M | SpireNet's host, probably 0.115.0 |
| [spirenet-universal](https://github.com/plebrother/spirenet-universal) | 62.4 | – | 95.0 | 19 M | SpireNet's host, 0.114.0 |
| [BotTheSpire](https://github.com/andrew-erlanger/BotTheSpire) | 46.9 | 81.2 | 92.2 | 19 M | headless, version not stated; trained for four players |

\* Anthony's Bane only: reported by its author and measured in a simulator that the author rewrote, not on the official game. The place is our reading of its code; its report does not name one, nor whether search was used with two players. A rewritten simulator can differ from the game, and a network can come to rely on such differences, so we would expect less than 93.9 on the official game. That is an expectation: we have not run it.

**How we measure:** on the official game, version 0.115.0. Our host runs the game's own code without graphics, not a rewritten simulator. Graphics, files and timing are patched out and the host answers the game's prompts; it has not been compared with the normal game window. Every line-up is played equally often, Fool included, on fresh seeds that no earlier evaluation had used. Every game that does not end in a win counts as lost, also broken ones. All 60,480 games are [listed with their seeds](docs/final-eval.csv).

**What the table does not show:** these are separate tests, not one common one. With four players an earlier sts2-ai release reports 140 wins in 140 games. Head to head on the same 600 two-player games (the ones we followed during training), CoSpiral won **96 %** and spirenet-universal 62 %. [All numbers on 0.115.0, solo play and how fair this is](docs/RESULTS.md#compared-with-other-public-networks).

![Two-player win rate of three networks for each line-up](docs/img/public-comparison.en.png)

Blue: CoSpiral, on the official game. Orange: Anthony's Bane, in its author's simulator\*. Grey: spirenet-universal. Orange and grey are the authors' own numbers.

**How it plays:** which cards it takes, how strong each line-up is and who does what in a fight, from 27,440 games, with the data as CSV: [team play](docs/TEAMPLAY.md).

## Training

| Item | Value |
|---|---|
| Method | PPO on complete games, no search in training or play |
| Played for training | **10 billion decisions, about 6.4 million complete games**; about 72 % of the decisions were trained on, the rest were near-certain ones that are thinned out |
| Network | transformer, 4 layers, width 512, SwiGLU, 19.1 M parameters |
| Learner | **38 % MFU** in a benchmark on one GPU (model FLOPs utilization: the network's own arithmetic as a share of the GPU's peak); [how it was measured](docs/RESULTS.md#throughput) |

**How it goes**

1. **First run.** A smaller network learns solo play from SpireNet's six models, then PPO on games with 1 to 4 players teaches it to play in a team (1.0 billion decisions).
2. **A larger network takes over.** It learns from recorded games: team play from the first run's network, solo play from SpireNet's models.
3. **Value first.** Only the value output learns, until its error is small.
4. **PPO, main run.** Actors play many games at once and send finished pieces to the learner; the learner sends new weights back. 67,219 updates, most of them of 155,648 decisions.

**What we chose without a controlled test**

- **One controller for the team.** One probability over the legal actions of all seats, instead of one player at a time ([why not one decider per player?](docs/ALGORITHM.md#why-not-one-decider-per-player)).
- **Advantages normalised per number of players.** Otherwise games with a small spread drown among the others.
- **Progress rewards that fade out**, so that in the end winning counts.
- **More games where it still loses.** Three and four players were nearly always won early; the games then moved to two players.

The reasons for the network size, for mixing all player counts at first and for dropping solo games later are in [three decisions and why](docs/EXPERIMENTS.md#three-decisions-and-why).

### Reading the training chart

Win rate over both PPO runs. **Grey: the first run**, with a smaller network (192 × 6), up to the state that became the teacher for team games. It began with solo knowledge only, learned from SpireNet's models. **White: the main run**, with a new and larger network (512 × 4) that had first learned from this teacher and from SpireNet's solo models. The two parts used different sets of games, so the step between them is not a gain: on the same 210 two-player games the teacher won 152 and the start of the main run 146. The grey two-player line ends lower, near 64 %, because it averages checkpoints on another small set of 32 games. The axis is stretched towards 100 %, because three and four players lose only a few games in a thousand at the end. Neither run starts from random weights. Dots are single evaluations on a fixed set of games (8 to 32 games in the first run, small also at the start of the main run), lines are averages over up to nine of them (17 in the first run), diamonds are the final test on fresh seeds. In the dotted stretch of the first run nothing was evaluated. The dashed lines mark changes of the setup; several things changed in one run, so a rise after a line does not prove its cause. Data: [training-curve.csv](docs/training-curve.csv).

## What we learned from experiments

| Finding | Evidence |
|---|---|
| **Late in training, a PPO update is almost all noise.** Two updates from separate games share 0.40 ± 0.10 % of their direction (measured at one checkpoint), and this is not because decisions of one game resemble each other | [1](docs/EXPERIMENTS.md#1-one-ppo-update-is-almost-all-noise) |
| **The value error is mostly luck.** 83 ± 4 % of it comes from different endings of the same position; more games or a separate value network did not measurably help, with the network below the value output frozen | [2](docs/EXPERIMENTS.md#2-the-value-output-is-limited-by-luck-not-by-data) |
| **Gradient statistics at fixed weights misled us once.** A setting that promised 1.48 times the progress showed none in two tests of 20 real updates | [4](docs/EXPERIMENTS.md#4-gradients-at-fixed-weights-misled-us-once) |
| **Before-and-after comparisons can flatter a change.** Cutting the entropy bonus and putting it back were both followed by the same rise | [5](docs/EXPERIMENTS.md#5-changes-to-the-main-run) |
| **Solo play fell in the mix.** It lost about 10 points while team play rose; one character trained alone regained most of its loss. We could not settle the cause, and dropped solo games because the goal was co-op | [8](docs/EXPERIMENTS.md#8-why-we-dropped-solo-games) |
| **Healthy curves can hide a broken run.** The value output drifted while the usual checks looked better | [10](docs/EXPERIMENTS.md#10-a-failure-the-usual-curves-did-not-show) |

![Correlation of the gradients of two decisions in one game](docs/img/gradient-correlation.en.png)

Neighbouring decisions of a game give the value output nearly the same gradient, and the policy an unrelated one.

## Using the GPU well

A small transformer on structured game data keeps a GPU busy with thousands of tiny operations instead of the network itself.

- **The learner reaches 38 % MFU**, measured in a benchmark on one GPU.
- **On one GPU model we raised the MFU about 7 times**, from live training of our first version to a benchmark of the present learner, larger network included.

These are two measurements on different GPU models, so they cannot be combined.

The present network was also trained to a higher win rate than the first one: with two players 95.6 %, against 72 ± 3 % for the last network of the first run, on other and fewer games ([table](#results)). It is larger, learned from the first one and trained for far more decisions, so this is not the effect of the learner alone.

**The two ideas we consider most important: we rewrote the many small GPU kernels as a few large ones, and we made the network wider.** Together they turn wasted time into useful work: the GPU spends its time on the network's own arithmetic. We compared several widths and depths; 512 × 4 is the size we chose ([why](docs/EXPERIMENTS.md#three-decisions-and-why)).

| Idea | In short |
|---|---|
| **Rewritten kernels** | tokens of all decisions lie in one flat list without padding; attention and SwiGLU each run as few large GPU kernels, with a hand-written backward pass |
| **A wide, short network** | 512 × 4 has 4.4 times the trunk parameters of 192 × 6 for about twice the time: GPUs like few large matrix products |
| **A simple input layer** | one linear layer per token type instead of many small modules |
| **Fixed calculations moved to the actors** | the learner only runs what is trained; the data arrives as sparse rows, about 20 times smaller |
| **Recorded GPU graphs** | a few fixed batch shapes, each recorded once and replayed, so Python does not start every operation |
| **C instead of Python for the row data** | decoding a row is about 40 times faster |
| **One inference server per GPU** | it serves all games of that GPU in large batches |

Learning rate, reward weights and more can also be changed while training runs.

All settings, what we tried without success, and how to start learner and actors: [how it was trained](docs/ALGORITHM.md). The learner part by part: [results](docs/RESULTS.md#throughput).

**To train yourself you need a game host and start weights.** Neither is included, but the host can be [built from public code](docs/INTERFACE.md#building-the-host-from-public-code). The code is complete, but it was not run again from this repository.

## Using the weights

The network does not read the game directly. It expects a frame of many tables with exact columns, id numbers and calculated values, and every one of them has to match. That is too much for this page:

1. [Interface](docs/INTERFACE.md): what you have to provide, in order, and how to check it.
2. [Columns](docs/COLUMNS.md): the full reference of every table, column and flag.

**To repeat our results** you need a host, the program that runs the game without graphics. We cannot publish ours, but [11 steps](docs/INTERFACE.md#building-the-host-from-public-code) turn two public repositories into one that sends the same frames. We tested it: 101,651 answers in 117 co-op games were identical byte by byte, except for a time measurement and one unseeded number. The seeds of all 60,480 final games are in [final-eval.csv](docs/final-eval.csv), and `examples/play.py` can play them. It uses the simple reference code; our win rates come from the batched GPU path, which chose the same action in 1,042 of 1,092 decisions, the others being near ties. The win rate of the reference code itself was not measured.

**Connecting it to the real game** needs a program of your own that reads the game and sends the frame. The two pages above are meant to be enough to write one; [this section](docs/INTERFACE.md#connecting-the-real-game) says in which order. We do not publish ours, because it is built on the game's code.

The code to start from is `src/spiral_policy.py` (a frame in, an action out), `examples/play.py` (whole games) and `examples/minimal_host.py` (the other side, in one short file). [Test messages](docs/INTERFACE.md#test-messages) with the expected score of every action let you check your own code number by number, without the game.

- **It sees the whole team.** The hands and draw piles of all seats are inputs. It is a team controller, not a partner that knows only its own cards.
- **Not for single-player.** [SpireNet](https://github.com/YuuLuo/spirenet) has better specialists.

## Installing

Linux, x86-64 with AVX2, Python 3.11 or newer, gcc, git-lfs. Training also needs CUDA and Triton. Tested with Python 3.13, PyTorch 2.11, NumPy 2.4 and safetensors 0.8.

```bash
git lfs pull                          # the weights, 77 MB
pip install -r requirements.txt
python tools/build_native.py          # compiles the C libraries
python tests/test_no_game.py          # weights, interface and whole made-up games against stored answers
```

**The hand-written GPU kernels have their own test**, `python tests/test_kernels_gpu.py`: it compares their outputs and gradients with plain PyTorch. It needs an NVIDIA GPU and Triton (`pip install triton`; it is not in `requirements.txt`) and is not run automatically. It passed on one GPU; it does not test training on several.

## What is where

| Place | Whose work | Content |
|---|---|---|
| `src/*.py`, `src/rldist/`, `native/` | mostly ours, about 13,000 lines | input layer, trunk, per-seat records, learner step, distributed learner and actors, C helpers |
| `src/spire/` | SpireNet and spire-advisor, about 83,000 lines, with our changes | tokenizer, network modules, PPO learner, actor loop |
| `actor/` | the same modules as they ran on the actors | 20 of the files also exist in `src/` in a slightly different version. We kept both because this is what was trained; `tools/build_actor.py` makes one tree |
| `configs/` | | training settings, id tables, card removal ratings |
| `weights/` | ours | the network for 2 to 4 players |
| `docs/` | ours | [training](docs/ALGORITHM.md), [experiments](docs/EXPERIMENTS.md), [results](docs/RESULTS.md), [team play](docs/TEAMPLAY.md) with its data in `docs/teamplay/`, [interface](docs/INTERFACE.md), [columns](docs/COLUMNS.md) |

**To read our code, start with** `src/frontv2.py` (input layer), `src/fused_trunk.py` and `src/fk_triton.py` (trunk and its kernels), `src/perseat.py` (several seats in one input), `src/packrows.py` with `native/libpackrows.c` (sparse rows), `src/advnorm.py` and `src/criticlam.py` (advantages and value targets), `src/rldist/learner_node.py` (distributed learner).

## Licence and credits

Copyright 2026 [yzhhr](https://github.com/yzhhr). MIT, see `LICENSE`; what it does not cover is in [NOTICE](NOTICE.md). Tokenizer, feature modules, learner and actor loop started from [SpireNet v2.2](https://github.com/YuuLuo/spirenet) and [spire-advisor](https://github.com/YuuLuo/spire-advisor), MIT, Copyright (c) 2026 YuuLuo (`LICENSE.SpireNet`). The start weights were distilled from SpireNet's published models and an earlier network of ours.

If this helps your work, a citation ([CITATION.cff](CITATION.cff)) or a link to this repository is welcome.

This is a fan project. It is not made, endorsed or supported by Mega Crit. It contains no game files; you need your own copy of the game.
