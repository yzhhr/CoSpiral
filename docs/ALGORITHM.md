# How it was trained

English | [中文](ALGORITHM.zh.md)

PPO on complete games, in two runs. The first started from a smaller network that had learned solo play from SpireNet's published models; its network then taught the larger one of the main run. There is no search, neither in training nor in play.

## Decision and network

- **One controller for the team.** Input: everything the team can see. Output: one probability for every legal action of every seat. The network is therefore never asked "what does seat 2 do", but "what happens next in the team".
- **Input.** A frame becomes a set of tokens: seats, cards, creatures, potions, relics, map nodes, options, actions. Numbers and calculated features are written into fixed columns; ids look up learned vectors. All of this has no trained part except one linear layer per token type (`src/frontv2.py`), so the actors prepare it and send the learner sparse rows (`src/packrows.py`).
- **Per-seat records.** When several seats may act in combat, each gets the calculated values of its own hand (`src/perseat.py`).
- **Trunk.** 4 transformer layers, width 512, 8 heads, SwiGLU, 19.1 M parameters in total (`src/archs.py`, `src/fused_trunk.py`).
- **Value.** 51 bins from −0.5 to 2.5, trained as a classification with a smoothed target (HL-Gauss).

Wide and short was chosen after a test: students of one teacher won 89.7 % with 512 × 4 and 86.2 % with 192 × 6 (2,000 games each, ± 0.8). The wide trunk has 4.4 times the parameters for about twice the time ([experiment 7](EXPERIMENTS.md#7-network-shape)).

## Why not one decider per player?

**Because co-op has no secrets between teammates.** They want the same thing and may tell each other everything, hands and plans included. The game itself works this way: every player's machine holds the full combat state of the whole team, with all hands and piles, and the game compares checksums of it to keep the machines in step. Separate deciders with partial views would solve a harder problem than the rules require. One controller stands for a team that shares everything and agrees on every move. Human teams talk less than that, so our win rates are those of a coordinated team, not of one network player among humans. What stays unknown is what no player knows, above all the order of the draw piles; the network only gets the places of cards that players can know, for example a card just put on top.

**Why no queue of cards?** In the real game players can play cards while earlier ones are still being carried out. We leave this out: the network decides only when nothing is pending. A team can always wait until the queue is empty, so this costs a little time, but no option we know of.

## Phases

0. **First run.** A network of 192 × 6 learns solo play from the six SpireNet v2.2 specialists, then plays PPO on games with 1 to 4 players. After 12,958 updates and 1.0 billion decisions it wins 72 ± 3 % with 2 players (152 of 210 games) and about 89 / 91 % with 3 / 4 players (average of the last nine checkpoints on few games, ± 5 to 10 points), and becomes the teacher for team games. The settings below are those of the main run.
1. **Learning from teachers.** The 512 × 4 network learns from recorded games: team games of the first run's network, solo games of the six specialists.
2. **Value first.** For the first updates only the value output learns, on returns that were really played, until its error is small (`src/heldstep.py`, `src/critband.py`).
3. **PPO, main run.** 67,219 updates, 10.0 billion decisions played, about 7.2 billion of them trained on, about 6.4 million complete games.

## PPO settings

In brackets: the values at the end. `configs/train/rl_config.json` holds the starting values. Several were changed while the run was going (`src/hotctl.py`), so the table and the file differ in places.

| Setting | Value |
|---|---|
| Decisions per update, minibatch, passes | 155,648 (the setting for most of the run), 16,384, 1 |
| Learning rate (Adam) | 3e-5, soon 1.5e-5 (5e-6) |
| Clip, gradient clip, weight decay | 0.2, 1.0, 1e-4 |
| Discount, GAE λ for the policy | 1.0, 0.99 |
| Value target | λ = 1: the return really played, as far as known |
| Value loss weight | 0.5 (0.1) |
| Entropy bonus | 0.0028 (0.0018); for card rewards, shops, rests and bundles 0.03 (0.02) |
| Temperature of the actors in combat | 0.68 |
| Oldest data allowed | 60 updates (90); typically about 10 |
| Rewards | win 1, death −0.1, floor 0.01, elite 0.02, boss 0.1, HP coefficient 0.1; floor, elite and boss faded to 13 % |
| Confident decisions | If the most likely action has a probability of 0.9 or more, the decision is trained on with a chance of 20 %; decisions of kinds 1, 5, 6, 7 and 8 all stay. No weight makes up for it, so confident situations count less. Before update 14,918 the probability of the action taken was used, which over-represents rare actions |

## What we changed on the way

- **Advantages normalised per number of players** (`src/advnorm.py`). Two-player and four-player games have very different spreads; together the smaller one drowns.
- **Value target from played returns** (`src/criticlam.py`). When the value output learned from its own predictions, it drifted by character and floor while the usual curves looked fine.
- **Fading out the progress rewards** (`src/shaping.py`), so that in the end winning counts.
- **More two-player games.** The shares of 1/2/3/4 players went from 40/36/12/12 to 20/56/12/12, 30/64/3/3 and at the end two-player only. Three and four players were at about 99.6 % or more from about 4 billion decisions on.
- **The right card table.** The training started with facts of game 0.114 while playing 0.115; corrected at update 14,825.

These statements come from one long run in which settings changed on the way. Take them as experience, not as proof. What we did test, with numbers, is in [experiments](EXPERIMENTS.md).

**Tried without a clear gain:** a lower entropy bonus; reward weights as a network input (+0.09 ± 0.27 points); Fool line-ups twice as often (+0.27 ± 0.27, with a change of optimizer at the same time); one network for solo and team play by distillation (about 2 points behind the solo specialists). A phase with the Muon optimizer gained 0.84 ± 0.30 points, but no Adam run was made beside it.

## Data flow

- **Learner:** one process, with a copy of the network on every GPU (`src/rldist/learner_node.py`, `src/rlv2.py`, `src/rowflat.py`). With several GPUs, `src/multicard.py` gives each the same amount of work, `src/replica_shard.py` adds up gradients and hands out parameters without a central GPU, and `src/pipe.py` fills the next batch while a GPU still computes.
- **Actors:** each GPU runs many games at once; a server process collects the decisions of all its actors into batches (`actor/rldist/inferd.py`, `twostep.py`, `rowact.py`).
- Actors connect to the learner over TCP and send finished pieces of up to 1,280 decisions; the learner sends new weights back (`src/rldist/wire.py`, `remote.py`).
- What the optimisation of all this brought is in [RESULTS](RESULTS.md#throughput).
- Settings such as learning rate or reward weights can be changed while running (`src/hotctl.py`).

## Training yourself

The code of learner and actors is complete, but it is research code, and **it was not run again from this repository**, and that includes a start on several GPUs. You also need: a host that is fast and stable enough for hundreds of games in parallel, start weights (`weights/start.pt` in the settings; not included), CUDA and Triton, and your own scripts for starting jobs. **Run it only on a trusted network:** learner and actors exchange Python pickles over TCP without a password, so anyone who can reach the port can run code on the machine. The entry points are `python -m rldist.learner_node --run-dir RUN_DIR` with `src/` on the path and `python -m rldist.agent --run-dir RUN_DIR` in the tree made by `tools/build_actor.py`. RUN_DIR holds `rl_config.json` and `rl.json` from `configs/train/`.
