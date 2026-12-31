# Experiments behind the design

English | [中文](EXPERIMENTS.zh.md)

What we tested, what came out, and what we did with it, including the tests that failed. ± is one standard error everywhere, computed over whole games. It does not include the luck of a training run: most training comparisons here have one run per side.

| Question | Answer | Kind of evidence |
|---|---|---|
| [1. Is one PPO update signal or noise?](#1-one-ppo-update-is-almost-all-noise) | almost all noise | direct measurement |
| [2. Is the value output limited by data or size?](#2-the-value-output-is-limited-by-luck-not-by-data) | by neither that we could see; mostly by luck | controlled, offline |
| [3. Does the value loss disturb the policy?](#3-the-value-loss-moves-the-policy) | it moves it; harm not shown | controlled, 20 updates |
| [4. Can gradients at fixed weights choose settings?](#4-gradients-at-fixed-weights-misled-us-once) | not in the one case we tested | prediction, then test |
| [5. Did changes to the main run help?](#5-changes-to-the-main-run) | one of six passed its bar | before and after, no control run |
| [6. Are larger steps better late in training?](#6-larger-steps-were-worse-on-solo-fool) | no on solo Fool, one run per side; not tested in the main run | two runs, one difference |
| [7. Which network shape?](#7-network-shape) | 512 × 4 | controlled imitation |
| [8. Why no solo games?](#8-why-we-dropped-solo-games) | they got worse in the mix, cause not settled; alone, most of it came back | main run, a separate run, gradients, imitation |
| [9. One network for all 2-player line-ups?](#9-one-network-for-all-2-player-line-ups) | yes; in two tested line-ups the others helped | controlled imitation |
| [10. What did the usual curves miss?](#10-a-failure-the-usual-curves-did-not-show) | a drifting value output | incident |

**Scale.** The main run played 10 billion decisions, about 6.4 million games. The gradient studies use 5.6 and 6.1 million decisions, the separate solo runs 0.6 to 0.8 billion each, and a win rate is measured on 1,200 to 6,000 games unless stated.

"Update N" is a checkpoint of the main run, see the [training curve](../README.md#win-rate-over-training). The numbers behind the figures are in `docs/experiments/`. The analysis code and the raw data of the experiments are not included, only these summary tables.

## Three decisions and why

**1. A network of 512 × 4, 19 million parameters.** We wanted the strongest network that still costs little per decision, because PPO needs very many decisions.

- *Smaller was worse.* 192 × 6 lost 3.4 ± 1.1 points to it in the same imitation test. 512 × 4 has 4.4 times its parameters for about twice the time ([7](#7-network-shape)).
- *Deeper had to pay for itself.* 384 × 8, with about as many parameters, was 1.5 ± 0.8 points better, below 2 standard errors, for 1.5 times the trunk time. We preferred more decisions to more layers. The noise we measured later fits that choice: a policy update needs far more decisions than it has ([1](#1-one-ppo-update-is-almost-all-noise)).
- *We saw no sign later that size was the limit.* The network copies a teacher closely on games it has seen ([8](#8-why-we-dropped-solo-games)), and a separate value network did not help ([2](#2-the-value-output-is-limited-by-luck-not-by-data)).
- *Against it:* we tested no clearly larger network, and the test was imitation on one solo character, not PPO on team games. A larger one might end higher. [Anthony's Bane](https://github.com/waaadreamer/anthony-bane) later reported 88.9 % solo for all six characters with one network of 140 million parameters, so one network can play solo well. We did not test whether size was our limit there.

**2. Start by mixing everything, 1 to 4 players and all characters.** One network is simpler to train and to use, and cards, enemies and rules are the same for any number of players. At first it worked:

| After 0.71 billion decisions (update 4,575), against the start of PPO on the same seeds | Change in win rate, points |
|---|---|
| solo, 40 % of the training games (1,200 test games) | −1.1 ± 1.1 |
| 2 players (600 test games) | **+12.8 ± 2.1** |

- *One network can hold both.* In an imitation test with one teacher for everything, the full mix copied solo Fool as closely as training on solo Fool alone (KL 0.0005 ± 0.0003 higher).

- *Against it:* solo play did not hold by itself. An extra loss kept it close to the imitation network. When that loss had faded out for a while, solo play was down 4.7 ± 1.2 points at update 1,927; with the loss back, it recovered. The learning rate was also higher for part of that time, so the loss is not the only possible cause. So the early success shows that mixing is possible with such a loss, not that it is free.
- For 2 to 4 players the mix was good as long as it lasted, 7.1 billion decisions: 3 and 4 players were above 99.5 % by then.

**3. Later, drop solo games.** Co-op was the goal, and SpireNet's public specialists already play solo better. So at update 4,581 we removed the extra loss and halved the share of solo games. The loss needs a second network pass and pulls the policy back towards the imitation network. Solo play then fell by about 10 points. We did not put the loss back: at best it had held solo play near its starting level, below the specialists. After 7.1 billion decisions we took solo games out entirely.

- *There was little to win.* The specialists win 91.8 % of solo games; our network later had 84.4 %.
- *Solo play did not hold in the mix, and training alone did not fix it.* In the mix it came back only part of the way, to about 85 %. A run on solo Fool alone ended 1 to 3 points below where PPO had started. A run from the starting network, finished after the decision, agrees: 0.78 billion solo decisions gave no clear gain (+1.6 ± 0.9, [6](#6-larger-steps-were-worse-on-solo-fool)).
- *The gradients gave no reason to expect a quick recovery.* One character's solo games are about 2 % of an update, and their own effect on its solo play is close to zero ([8](#8-why-we-dropped-solo-games)). A larger share might have helped, at the cost of team games; we did not test that.
- *Against it:* we do not know why solo play fell, and we cannot show that dropping it helped the team.

## 1. One PPO update is almost all noise

**Setup.** Weights of update 27,869, frozen; 50 updates' worth of games (5.6 million decisions). We compared the policy gradients of updates made from separate games, as scaled by Adam.

**Result.** Two such updates share only **0.40 ± 0.10 %** of their direction. Signal and noise would be equal at about 26 million decisions; one update trains the policy on about 110,000.

The obvious suspect is that decisions of one game are not independent. For the policy that is wrong:

![Correlation of the gradients of two decisions in one game](img/gradient-correlation.en.png)

Gradients of neighbouring decisions correlate at 0.93 ± 0.08 for the value and at 0.003 ± 0.004 for the policy (160 games, 5,132 decisions). A game has one ending, so for the value a whole game is worth only about 4 independent examples. For the policy every decision counts.

**By number of players.** The same recording, split. Players were mixed 20 / 56 / 12 / 12 % by games. "Shared" is the cosine between the gradients of two updates made from separate games, noise included; at 50 % signal and noise are equal. ± comes from leaving out groups of games. This is one checkpoint, late in training.

| Players | Decisions measured | In one update | Policy: shared by two updates of 105,000 decisions | Policy: decisions until signal = noise | Value: decisions until signal = noise |
|---|---|---|---|---|---|
| 1 | 0.50 million | 10,000 | 0.66 ± 0.84 % | not measurable, over 4 million | 0.1 million |
| 2 | 2.82 million | 56,000 | 0.40 ± 0.20 % | about 26 million, over 13 million | 0.06 million |
| 3 | 1.04 million | 21,000 | 1.15 ± 0.42 % | about 9 million, over 5 million | 0.3 million |
| 4 | 1.26 million | 25,000 | 0.61 ± 0.44 % | about 17 million, over 7 million | 0.8 million |
| all | 5.61 million | 112,000 | 0.40 ± 0.10 % | about 26 million, over 17 million | 0.12 million |

"Over" is the bound at 2 standard errors. Three things follow for 2 players:

- **The policy needs hundreds of updates to show a direction.** Signal adds up with the number of updates, noise only with its square root. At 56,000 decisions per update the two are level after about 470 updates, with 2-player games only after about 240. The 2-player signal is only 2 standard errors above zero, so the lower bounds are 235 and 120 updates, and there is no upper bound. All this assumes that the direction stays the same meanwhile.
- **The value has far less of this problem.** About half of its gradient in one update is signal, although a whole game counts as only about 4 examples.
- **Single line-ups are out of reach.** With 98,000 to 162,000 decisions for each of the 21 line-ups, only one had a policy signal above 2 standard errors.

**Do player counts pull against each other?** With the noise taken out, the cosine between the policy gradients of different player counts is +0.64 ± 0.41: no sign of a conflict, but too uncertain to exclude one. For the value it is +0.13 ± 0.02, so they have little in common there. 2-player games are 50 % of the decisions and make up 80 % of the value gradient (its projection on the whole, scaled by Adam), solo games 9 % and 4 %.

**What we did.** We dropped plans to spread each batch over more games, since for the policy there is no correlation to break. We made the steps smaller instead (5 and 6).

## 2. The value output is limited by luck, not by data

**More games.** New value outputs were trained on the frozen network of update 27,869 with 125 to 4,279 games, and scored on 558 other games (296 with 2 players).

![Value error on unseen games against the number of training games](img/value-error-vs-games.en.png)

From 2,000 games on there is no measurable gain (+0.0000 ± 0.0007). With the same number of decisions, more games beat more decisions per game: 500 × 4 has an error 0.0046 ± 0.0015 lower than 125 × 16.

**A separate value network.** None of 12 variants beat the shared one by 2 standard errors; the best had 1.4 ± 1.5 % and 1.9 ± 1.6 % less error (two seeds). Eight passes over the data ended 36 % worse.

**How much is luck?** We restored positions from 60 two-player games (update 20,168) and played each on 16 or 32 times. **83 ± 4 %** of the squared error comes from different endings of the same position.

**What we did.** We kept one shared network and one pass over the data.

**Limit.** The network below the value output was frozen, so this does not say what more data does for the whole network.

## 3. The value loss moves the policy

**Setup.** 20 real updates from update 27,869, two seeds per variant, judged on 747 other games.

| Value gradient into the shared layers | Policy change (KL) | Policy objective, against the setting in use | Value error |
|---|---|---|---|
| as in use (loss weight 0.1) | 0.0045 | – | 0.116 |
| cut off, together with the one for HP | 0.0025 | −0.90 ± 0.67 | 0.0027 ± 0.0011 higher |
| 3 times as large | 0.0067 | +0.73 ± 0.34 | no change (± 0.0004) |
| 5 times as large | 0.0085 | +1.06 ± 0.50 | no change (± 0.0006) |
| only the value loss, no policy loss | 0.036 | −3.1 ± 3.2 | no change (± 0.0005) |

Policy objective in units of 1e-4, mean of three independent estimates.

The value loss alone changes the policy by 14 times the KL of training without its gradient in the shared layers. The two gradients are almost at right angles (cosine −0.015 ± 0.007): the value does not pull against the policy, it pushes it sideways.

**What we did.** We kept the weight at 0.1 and did not cut the gradient, because the value got worse and the policy no better. The gain at 3 and 5 times is not to be trusted: 15 variants were tried, an earlier test had the opposite sign, and the policy also takes larger steps there.

## 4. Gradients at fixed weights misled us once

A cheap way to tune PPO is to freeze the weights, measure signal and noise of the gradient under each setting, and take the best. We tried it on the credit given to map decisions (a shorter horizon) and to fights (half weight).

| | Promised or measured |
|---|---|
| At fixed weights | **1.48 ± 0.09 times** the progress per update |
| In 20 real updates, first test | −0.80 ± 0.37 (objective, 1e-4) |
| In 20 real updates, repeated on a newer checkpoint | +0.18 ± 0.32 |

The promise had also passed a check fixed in advance. It assumes steps of equal length and weights that do not move, and neither holds in training.

**What we did.** We dropped the setting, and with it every other gain that rested on this measure alone, among them a limit on large advantages that promised 13 to 17 %.

## 5. Changes to the main run

Each change was judged by the 2-player win rate of checkpoints before and after it: at least two on each side, 4,000 games each on seeds not used before. A gain needed 2.3 standard errors.

![Change in 2-player win rate after each change](img/changes-to-the-run.en.png)

- **No control run.** Every number is "the change plus 300 to 600 million more decisions".
- **Look at the first two rows.** The entropy bonus was cut to a quarter and later put back, and the win rate rose by the same amount both times. That is what slow progress looks like when it is mistaken for the effect of a change.
- **Muon** passed (+0.84 ± 0.30), but with six tests and no Adam run beside it, this is a hint. It also caused two sudden policy jumps that tripped its safety stop, so the run ended on Adam.
- **Two changes were not clean.** While the Fool line-ups were doubled, the optimizer went back to Adam; the run with reward weights as an input also went back to uniform line-ups.

**One checkpoint per side misled us.** After the entropy cut, deaths in acts 1 and 2 seemed to rise by 4.1 standard errors, and we undid it. Against two checkpoints per side, the rise was gone (−0.10 ± 0.20 points). The single checkpoint we had compared with was just a lucky one. Since then: two per side, chosen before their games are played.

Earlier, a cut of the learning rate to a third and more 1- and 2-player games came together and were followed by +1.43 ± 0.51 points over 640 million decisions (4,000 games, one checkpoint per side).

## 6. Larger steps were worse on solo Fool

**Setup.** Two runs on single-player Fool from the same state, with one difference: a learning rate of 5e-6 or 1.5e-5. 2,000 games per point on the same seeds, mean of current and averaged weights.

| Decisions after the start | 1.5e-5 minus 5e-6, points |
|---|---|
| 50 million | −1.50 ± 0.78 |
| 100 million | −3.07 ± 0.83 |
| 200 million | −1.43 ± 0.85 |
| end, about 775 million | −3.08 ± 0.84 |

The bar set beforehand, 2 standard errors at both 100 and 200 million, was missed at 200. Every point has the same sign. Neither run clearly beat the network it started from (+1.57 ± 0.91 and −1.50 ± 0.96 at the end).

**What we did.** The main run stayed at 5e-6.

**Limit.** One run per side, one character, solo play. We did not test it in the main run.

## 7. Network shape

**Setup.** With an earlier card table (wrong facts for some Fool and Necrobinder cards). Networks of different shape imitated the same teacher on the same data, single-player Ironclad. 2,000 games each.

| Trunk (width × layers) | Trunk parameters | Win rate, % | Trunk training time |
|---|---|---|---|
| 192 × 6 | 3.0 M | 86.2 ± 0.8 | 1 |
| 512 × 4, GELU | 13.3 M | 88.8 ± 0.7 | 2.0 |
| **512 × 4, SwiGLU** | 13.2 M | 89.6 ± 0.7 | 2.1 |
| 384 × 8 (SpireNet's shape) | 15.0 M | 91.1 ± 0.6 | 3.2 |

**What we did.** We took 512 × 4 with SwiGLU: 4.4 times the parameters of 192 × 6 for about twice the time. With our simplified input layer it won 89.7 %, so that layer cost nothing we could measure.

**Limits.** 384 × 8 may be a little stronger (+1.5 ± 0.8 points); we chose the one that costs less per decision. SwiGLU over GELU is not shown (+0.9 ± 0.9). Each shape was trained once.

## 8. Why we dropped solo games

The plan was one network for 1 to 4 players. Solo games were part of the training for the first 7.1 billion decisions, then we took them out.

![Solo win rate in mixed training, and of a run on solo games only](img/solo.en.png)

Left: 300 games per dot, always the same seeds, line = average of up to nine. The dashed start, 90.3 %, is the imitation network on these seeds, with the earlier card table. Right: 2,000 games per point, error bars ± 1 standard error.

**Solo play got worse while team play got better.** For Fool, Necrobinder, Silent and Ironclad, 1,200 games per checkpoint, solo wins fell from 86.7 % at update 4,575 to 76.8 % at update 12,942 (−9.8 ± 1.4 points). In the same time 2-player wins rose. Later solo play came back part of the way, to about 85 %, but never to where it started.

**Trained alone, it regained most of it.** We took the network of update 13,649 and trained it on nothing but solo Fool, the weakest character.

| Fool, solo | Decisions since the split | of these solo Fool | Win rate, % |
|---|---|---|---|
| at the split | – | – | 71.4 ± 1.0 |
| solo Fool only | 0.6 billion | all | 80.6 ± 0.8 |
| left in the mix, update 29,706 | 2.1 billion | about 40 million | 70.5 ± 1.0 |
| the network PPO started from | – | – | 81.4 ± 0.9 |
| SpireNet's Fool specialist, 500 of the seeds | – | – | 86.6 ± 1.5 |

A direct comparison on 2,000 shared seeds, with the solo run at 0.65 billion, gave +8.0 ± 1.2 points over the mix, and still 3.0 ± 1.1 points less than the network PPO had started from. On the 500 seeds the specialist played, the solo run had 81.0 ± 1.6 %. So PPO on solo games won back most of what the mix had lost, and did not come near the specialist. **But this is not proof that the mix itself does harm:** the solo run had about 15 times as much solo Fool. It also had a fresh optimizer, a short start in which only the value was trained, a learning rate of 1.5e-5 (the mix later went to 5e-6), its own times for lowering the value weight, and the earlier card table for its first 0.6 billion decisions, while the mix changed tables soon after the split.

**What happens inside an update.** We measured how much one update should change the solo Fool objective, to first order, and which games that comes from. Solo Fool was recorded in excess (1.6 of 6.1 million decisions at update 29,706, 1.4 of 5.2 million at update 10,010) and weighted back to its real share.

| Effect of one update on solo Fool (objective, 1e-4) | Update 10,010, during the fall | Update 29,706, long after it |
|---|---|---|
| its own decisions, all terms | −0.01 ± 0.02 | +0.02 ± 0.01 |
| other games: policy loss | +0.52 ± 0.28 | +0.39 ± 0.07 |
| other games: value loss | **−3.87 ± 1.99** | −0.01 ± 0.17 |
| other games: entropy bonus | −0.45 ± 0.03 | −0.17 ± 0.03 |
| other games, total | **−3.80 ± 2.08** | +0.21 ± 0.21 |
| weight of the value loss | 0.5 | 0.1 |

"Other games" are team games and the solo games of the other five characters.

- **Solo Fool hardly steers its own play.** It is 2.3 % of the decisions of an update (at 29,706), and the policy loss of the other games alone moves it more than its own decisions do. The noise of the others is 5.7 times its own, about what their number alone gives, and its own signal is far below its own noise.
- **Late in training there is no clear conflict.** The policy loss of the other games even helps.
- **During the fall the sum leans towards harm,** nearly all from the value loss of the other games, whose weight was then five times as large. It is 1.8 standard errors: a hint, not a finding. [Section 4](#4-gradients-at-fixed-weights-misled-us-once) says how far to trust such numbers.

So we cannot tell which it was: solo play drowned in the noise of a large majority, or pushed aside by the value gradient of the other games. No experiment of ours separates the two. The trigger is open as well: just before the fall, at update 4,581, the share of solo games was halved **and** a loss that held solo play close to the imitation network was removed.

**Putting it back by imitation fell short too.** After PPO we tried to put SpireNet's six solo specialists and our team network into one network.

| Network | Solo, % | 2 players, % |
|---|---|---|
| six SpireNet specialists | 91.8 | – |
| team network, before | 84.4 ± 0.5 | 95.3 ± 0.3 |
| one network for both | 89.9 ± 0.4 | 95.4 ± 0.3 |

Team play survived, but 1.8 ± 0.5 points of solo play were missing. What we tried against that:

| Attempt | Change in solo wins, points |
|---|---|
| more weight on costly mistakes | −0.1 ± 0.4 |
| a second round of games played by the student itself | +0.5 ± 0.5 |
| the whole network for one character (Fool, Regent) | +0.5 ± 0.6 |

The seeds of both tables were also used to choose between networks; there was no final test on fresh ones. The last row, two characters only, suggests that sharing is not the main limit of this imitation. Size does not look like the limit either: tuned on one character, the network copies its teacher closely on games it has trained on and much less well on new ones. That is overfitting; a missing input could look the same.

| Tuned on | Distance to the teacher (KL), trained games | New games |
|---|---|---|
| Fool | 0.009 | 0.038 |
| Regent | 0.006 | 0.027 |

**What we did.** We dropped solo play. SpireNet already plays it better, 30 % of our games went into it, and the goal was co-op. Training with 2-player games only was followed by +0.44 ± 0.30 points there, which is below our bar (section 5), and 3- and 4-player games were dropped at the same time. So we cannot claim that dropping solo games made the team stronger.

**Limits.** One run per case, and only Fool was trained alone. Win rates up to 2.1 billion decisions and the solo run were measured with an earlier card table; replayed with the final one, the solo run had 80.1 % and the start of PPO 82.0 %. The specialist's 86.6 % covers 500 of the 2,000 seeds.

## 9. One network for all 2-player line-ups

In the two line-ups we tested, company helped. Distance to the teacher on unseen games of two line-ups, with the same data of their own and different company:

| Trained on | Fool + Fool | Regent + Silent |
|---|---|---|
| that line-up alone | 0.0112 | 0.0081 |
| and 5 line-ups without a shared character | 0.0075 | 0.0074 |
| and 5 line-ups with a shared character | 0.0061 | 0.0060 |
| all 21 line-ups | 0.0063 | 0.0051 |

**What we did.** One network for all line-ups of 2 to 4 players.

**Limit.** The row with all 21 also has more data in total, and each cell is one run. All 21 against the line-up alone: −0.0048 ± 0.0006 and −0.0030 ± 0.0003. All 2-player labels came from one network of the same shape, so a conflict between line-ups could hardly show. Whether their PPO gradients conflict stayed open: the noise of section 1 hides it.

## 10. A failure the usual curves did not show

**A drifting value output.** While only the value was training and the policy was frozen, predicted values rose by 0.10 (solo) and 0.22 (2 players), although nothing about the play had changed. Explained variance rose too, so the usual check looked better. The cause: targets built from the network's own predictions, which kept most of its error. Since then the value learns from returns that were really played, and we check it against complete games.

## Is there room left?

We took 120 two-player games that the network of update 20,168 had lost and played each seed 32 more times with some randomness. It won 58.0 ± 2.3 % of them, against 87.2 ± 1.3 % on seeds it had won before. Most losses were therefore not decided by the seed. This does not show that training could find those wins.
