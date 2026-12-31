# Connecting the network

English | [中文](INTERFACE.zh.md)

What the network needs from your side, in the order you will need it. The meaning of every single column is in [COLUMNS](COLUMNS.md).

## What you must provide

| Item | Where it comes from |
|---|---|
| **A host**: a program that runs the game, sends a frame at every decision and takes back an action number | yours to build: from public code in 11 steps, see [below](#building-the-host-from-public-code) |
| **Card table** `catalog.json` | built from your own game, see below |
| **Text tables** `texts.json` | the game's English localization as one JSON file, `{"tables": {"events": {...}, "powers": {...}, ...}}`. SpireNet's `host/tools/prepare_game_dir.py` writes such a file from an installation |
| Id list `configs/vocab.json` | included (names only, the same content as SpireNet's) |

`Policy` stops with an error if one of these is missing or belongs to another game version. It compares the hash of the id list, the hash of the card table, and a fingerprint of all feature tables computed from them. Do not switch this check off for real play: the network would run and simply play worse.

## Building the host from public code

We cannot publish our host, but you can build one that sends the same frames. It takes two public repositories, your own copy of the game, about 90 changed or added lines and new version numbers.

**We tested this recipe.** A host built this way and ours played the same 117 co-op games with the same actions. All 101,651 answers (305,357 frames) were identical byte by byte. Two things were left out of the comparison: the time measurement `HOST_US`, and one number in the event `TRIAL` that the game draws without a seed. Not tested: Windows, single-player, and step 2 on a fresh installation of 0.115.0 (we used game files prepared earlier).

Sources: [spirenet](https://github.com/YuuLuo/spirenet) at `192d5c6`, [spire-advisor](https://github.com/YuuLuo/spire-advisor) at `e4e55d5`, .NET SDK 9.0.

1. **Join the two.** Copy `host/` of spirenet. Copy the four folders in `mod/HostSrc` of spire-advisor (`SpireHost.Core`, `.Driver`, `.Driver.Combat`, `.Obs`) over it. They contain the Calc5 and Calc6 tables.
2. **Pin game version 0.115.0** in `GameAssemblies.cs`, `Bootstraps.cs`, `HeadlessPatches.cs`, `tools/prepare_game_dir.py` and `make-publicized`: version `v0.115.0`, commit `5b7e59a8`, `sts2.dll` SHA-256 `395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0`, text bundle SHA-256 `8032728c0cbe221caa4208aabb7773d76cced0a9ad1981beb87661beae56cf3f`.
3. **Follow two renames of the game.** In `VeteranProfile.cs` wins and losses are now under `StandardStats`, and `NumberOfRuns` is `GetTotalNumberOfRuns()`. One test sets `_triggeredThisTurn`, which is now `_triggeredCompletions`.
4. **Keep the id list of 0.114.0** (`ObsRuntime.cs`). Do not export a new `vocab.json` for the host. Accept the old list for the new `sts2.dll`, and allow exactly three names it does not know: `Melody` (`enum:StaticHoverTip`), `CalculatedBlockGains` and `TunePower` (`var_name`). They are sent as 1, "unknown name", as in training.
5. **Accept the flags** (`ProtocolServer.cs`): Calc5Truth and Calc6Truth belong to the allowed reset flags.
6. **Add a calculated seat to the encoder.** One field, normally −1, and a helper that returns this field, otherwise the acting seat, otherwise 0. Use the helper instead of the acting seat in `CalcCombat` (also where the end-of-turn block is stored), `EncodeFoeCalc5` (`Calc5.cs`, line 1060), the one such line in `Calc6.cs` (3550), `EncodePubRun` (`PublicV2.cs`, 416), and the last such line of `PublicV2.cs` (1089). Do **not** use it in `EncodePubFoePassive` and `Cards.cs`.
7. **Send the per-seat frames** (`ProtocolServer.Decide`). If there is more than one seat and `ActingSeat` is below 0: for each seat 0 to n−1 set the field, encode the decision, copy the bytes. Then set the field to −1 and encode the team frame **last**. Send the team frame followed by the copies as one message. Our `examples/play.py` sets `SPIREHOST_PER_SEAT_CALC=1`, so a host can use that as the switch.
8. **Keep open card prompts up to date** (`CardSelection.cs`, the largest change, 64 lines, and the easiest to get wrong). In co-op an effect of a teammate can change a hand or pile while a prompt is open. The public host then ends the game with an error. Instead, build the list of candidates again just before asking:
   - A hand prompt without a selectable card, or after the fight: answer with an empty selection.
   - A pile prompt in which every remaining card is already picked: finish with these.
   - Otherwise show the new list, keep the picks that still exist and drop the others. If the maximum is already reached, ask for a confirmation instead of finishing.

   ```
   before each question of an open prompt:
       now = the cards the prompt would offer in the present state
       if prompt is from hand and (now is empty or the fight is over): answer with nothing; stop
       if prompt is from a pile and every card of now is picked:      answer with the picks; stop
       if now differs from the list shown before:
           picks = the picks that are still in now;  list = now
           if number of picks == maximum: offer CONFIRM (do not finish by itself)
       ask
   ```
9. **Build** with the scripts of `host/README.md`.
10. **Make the card table**, see "Card table" below.
11. **Check it:** run `check_frame` on some games, then the points under "Check your adapter".

## The conversation

Binary messages, little-endian 32-bit words. The network side sends RESET once per game and then one STEP per decision; the host answers each with OBS, or TERMINAL at the end of the game, or ERROR. `src/spire/proto.py` holds the reader, the writer and a strict checker (`check_frame`), `src/spire/host.py` starts a host process and talks over stdin and stdout. Each message on the pipe has a length in front; `src/spire/proto.py` shows the exact form.

RESET carries the seed, one character id per seat, Ascension 10 and the **flags 134216475**. The flags decide which tables are present; use exactly this value. `Policy.reset_flags` returns it.

## A decision

1. The host sends the **team frame**: view mode TEAM, everything the whole team can see. The table ACTIONS lists every legal action of every seat, one row each.
2. If several seats may act in combat, the host adds one frame per seat (next section).
3. `Game.act` returns a row number of ACTIONS. Send it back in STEP.

There is one choice over the actions of **all** seats together. The network thus also decides who acts next.

Some rows are left out before the choice; the next section lists them. This needs a memory of the run, so use one `Game` object per run and pass it every decision in order.

Undoing "end turn" was never offered in training. Leave reset bit 7 off, as the flags above do.

## Exact input and output

**Input of one decision**

| What | Exactly |
|---|---|
| `team_frame` | the bytes of one OBS frame, all 32 tables present, view TEAM, `RESET` flags 134216475. No length in front |
| `seat_frames` | `{seat: bytes}`, one frame of the same form per seat, when `KIND` is COMBAT and ACTIONS has rows of more than one seat (`ACTING_SEAT` is then −1). Otherwise empty |
| memory | only what `Game` keeps for the current room: menu states seen, actions left out because of them, and how many card rewards were left on the reward screen. The network itself has no memory, everything it knows is in the frame |

**Output of one decision**

| What | Exactly |
|---|---|
| `game.scores` | one number per row of ACTIONS, in the same order: the logits before softmax. −∞ for rows left out. In training, actions were drawn with the probabilities softmax(scores) |
| the chosen row | the largest score, the first one if equal. All our win rates use this, without randomness and without search |
| `game.value` | one number, the mean of 51 bins from −0.5 to 2.5: the expected reward from here on. A win counts 1 and small progress rewards are added, so it is not a probability of winning |

**Rows left out** (`game.guard.active_bans`, code: `src/spire/cycle.py`). At most 6, and never all of them:

- In menus outside combat: an action that led back to a state already seen in this room, when that state appears again.
- CANCEL when a card is being upgraded or enchanted; also confirming a useful enchantment for several cards before the full number is chosen.
- On the reward screen: cards, while a relic that improves added cards is unclaimed; gold, while a relic that gains from gold is unclaimed (not with `ECTOPLASM`); throwing away or taking potions, while all potion slots are full and `POTION_BELT` can still be taken.
- Card reward: sacrifice, if reroll is possible; skip, if this is the only card reward left and sacrifice or reroll is possible. Rest site: leaving with `MINIATURE_TENT` while a free option is still open.
- Throwing away a potion. When one seat acts: only where that is never better, for example while a slot is still free. When several seats may act in combat: always. This is the only rule that also works in combat. If there are more than 6 such rows, the rest stay allowed.

The network chooses freely which card to remove from the deck. `configs/removal-ratings.json` is loaded because it was a teaching aid early in training; it does not change the answer.

**Precision.** On a CPU the reference class uses float32, on a GPU bfloat16 as in training. The same frame gives the same scores within 0.02 on a CPU (tolerance of our test; repeated runs on ours differ by 0.0001). bfloat16 is coarser, and two actions with nearly equal scores can change places.

## Test messages

`tests/vectors/` lets you check your side without the game and without us:

| File | Content |
|---|---|
| `messages.bin.gz` | 51 messages of a host, as they go over the pipe: three runs with 2, 3 and 4 players, all 12 kinds of decision, removing a card, and TERMINAL. 78 frames, all 32 tables, with per-seat frames |
| `card-table.json.gz` | the card table that belongs to them |
| `expected.json` | for each message: SHA-256 without the length in front (first 16 digits), kind, value, every score, the rows left out, the chosen row |

Facts and numbers in them are random, so the choices make no sense. Every rule that `check_frame` tests holds; most relations between two calculated values do not, because these are random too. If you write your own reader, tokenizer or network code, it must give the numbers of `expected.json`.

```bash
python tests/test_no_game.py                                      # everything below in about 15 seconds
python examples/minimal_host.py                                   # the smallest host: the whole conversation in one short file, serving these messages
python tools/show_frame.py --message 1 --table SEATS ACTIONS TURN # a frame with all column names; --seat 0 for a per-seat frame
python tools/show_frame.py MINE --diff OTHER                      # two frames compared value by value
```

`src/scripts/fake_spirehost.py` is a larger stand-in that makes up endless random games. The training code uses it for trial runs.

## Per-seat frames

This is the part that is easiest to get wrong, and a mistake gives no error message.

- **When:** a co-op decision in combat in which several seats may act at the same time, that is `ACTING_SEAT` −1. Dead seats get a frame too. In no other decision.
- **What:** the same decision, the same rows in the same order, encoded once per seat. Only the calculated values differ: they are computed as if this seat were the one to act, from its own hand, energy and powers.
- **How:** `act(team_frame, {seat: bytes})`. If your host follows our convention, the frames are appended to the team frame in seat order, each with its own length in the header; `rldist.seatview.split_payload` separates them.
- **Check:** `policy.missing_seat_frames` counts acting seats without such a frame. It must stay 0. Without them the network still answers, but the calculated values describe one seat only.

Inside, one record is built per acting seat and all are merged into one input, in which every seat keeps its own calculated values (`src/perseat.py`).

## Card table

`catalog.json` contains text of the game, so it is not included. Build it once from two exports of your own:

```bash
python3 tools/make_card_table.py EXPORT_0.114 EXPORT_0.115 catalog.json
```

Each folder holds `catalog.json` and `vocab.json` as a SpireNet-type host exports them. For 0.115.0, run the host built above with `--export-vocab DIR --merge vocab/vocab.json`; it must report only the three unknown names of step 4. The host itself keeps the old `vocab.json`. For 0.114.0, the table in the public spire-advisor repository has exactly the right content. The result must have the hash **1873713806**; the tool writes nothing otherwise. The strange mixture has a simple reason: the network was trained with the 0.114 table in which the 35 cards and 9 powers changed by 0.115.0 were replaced.

## Check your adapter

1. `python tests/test_no_game.py`: installation and weights, without your host. It checks the bytes of all commands, the test messages above and whole runs through `examples/minimal_host.py`, and that wrong per-seat frames do not go unnoticed.
2. Run `spire.proto.check_frame` on frames of your host. It checks sizes, pointers, sort order and hashes.
3. Load `Policy` with your card and text tables and the check left on. It stops if their hashes are not the ones the network was trained with.
4. Check the calculated values as described in the next section, before you trust a win rate.
5. Play some hundred games of our final evaluation, whose seeds are published: `python examples/play.py --host my_host.toml --texts texts.json --players 2 --list docs/final-eval.csv --games 200`. Each line also shows our result for that game. Single games can end differently, because near ties are rounded differently, but two-player games should be won about 95 % of the time. Far less means that some input is wrong, most likely the per-seat values.

## Check the calculated values

`check_frame` does not see a wrong damage or block number, and the network plays on with it. These tests need no reference data.

**By hand.** Build these positions in a fight without relics and powers. The numbers follow from the definitions in [COLUMNS](COLUMNS.md#calculated-tables).

| Position of the seat | Expected in its frame |
|---|---|
| 50 HP, 5 block, one enemy showing 6 × 2, no cards | TURN: `INCOMING` 12, `HP_LOSS_NOW` 7, `BLOCK_REACHABLE` 0, `HP_LOSS_MIN` 7 |
| the same with two cards of 5 block for 1 energy, 1 energy left | `BLOCK_REACHABLE` 5, `HP_LOSS_MIN` 2 |
| the same with 2 energy | `BLOCK_REACHABLE` 10, `HP_LOSS_MIN` 0; `HP_LOSS_NOW` still 7 |
| 7 HP instead of 50, no cards | flags `LETHAL_NOW` and `LETHAL_UNAVOIDABLE` |
| enemy with 10 HP and 4 block, two attacks of 6 for 1 energy, 2 energy | FOE: `TO_KILL` 14, `DMG_REACHABLE` 12, `KILL` not set |
| the same enemy with 2 block | `TO_KILL` 12, `KILL` set |

**Two seats.** Give seat 0 two attacks of 6 for 1 energy and 2 energy, and seat 1 no cards. Each per-seat frame must have exactly one TURN row, that of its own seat. FOE `DMG_REACHABLE` must be 12 in the frame of seat 0 and 0 in the frame of seat 1. If a frame has a TURN row for both seats, it is a copy of the team frame.

**By playing.** Log these over some games and look at every mismatch:

- Play an attack: the enemy's HP + block falls by the damage shown in VARS for that target, times the hits.
- End the turn with all seats: each seat loses `HP_LOSS_NOW`, unless `UNKNOWN_INCOMING` is set, something random happens or a teammate changes the fight.
- Follow a hand for which `KILL` is set: the enemy dies.

## Connecting the real game

Everything above also holds for the real game; the host is then a program that reads the running game and clicks for you. We have not published one and have not tested the network there. A sensible order:

1. **Read the game.** [spire-advisor](https://github.com/YuuLuo/spire-advisor) is a public mod that builds frames of this format from the running game, version 0.115.0 and the same reset flags, but only for one player. It shows how much work this step is.
2. **All seats.** Write one row per player into SEATS and the cards, potions, relics and creatures of all of them, as [COLUMNS](COLUMNS.md) describes. The network needs every hand and draw pile. In a co-op game every player's machine holds them for the whole team, because the game keeps the full combat state in step.
3. **Actions of all seats** in one ACTIONS table, then the per-seat frames.
4. **Calculated values** last, because they are the largest part, with the checks above.
5. **Wait until the game is at rest** before each frame: no running animation, no open effect of a teammate.

**With human teammates** the network may choose an action for a seat it does not control. It was trained to control all seats, and we have not tried anything else. The simplest use is as an adviser for the whole team: show the best actions with their seat, and let each player decide. Sending only the actions of your own seat is possible in the format, but in training that happened only when the others had ended their turn, so expect it to play worse.

Use it in games with friends who agree to it.

## Many games at once

The reference class handles one decision at a time. For many games use the batched GPU path of the training actors: `actor/rldist/inferd.py` (server), `twostep.py` (per-seat records) and `rowact.py` (network). It needs CUDA and Triton. Both paths compute the same thing; rounding can change the choice when two actions score almost the same. On 1,092 recorded decisions of the GPU path, the reference class chose the same action 1,042 times; in the other 50, its two scores were less than 0.04 apart.
