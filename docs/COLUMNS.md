# Frame reference

English | [中文](COLUMNS.zh.md)

What every number in a frame means. Write your own host or adapter from this page, then run `spire.proto.check_frame` on its output. How to connect the network is described in [INTERFACE](INTERFACE.md).

It describes the frames the network was trained on: schema version 1, reset flags **134216475**, view `TEAM`. Names, order and limits are those of `src/spire/schema.py`; the rules at the end are those of `src/spire/proto.py`; `src/spire/synth.py` makes valid artificial frames to compare with. The page was compared with 193,042 frames of real games with 2 to 4 players: rows, order, ranges, and those rules that can be recomputed from the frame. Not everything can: the searches behind the calculated tables were checked mostly by reading the code.

**Conventions**

- Every value is a signed 32-bit little-endian integer. There are no strings and no floats. Fractions are truncated toward zero unless stated otherwise.
- "Row" always means a 0-based row of a table in the same frame. −1 means "no row".
- "id (`x`)" means the position of the name in `categories.x.entries` of `configs/vocab.json`. 0 is always "nothing", 1 is "unknown name". Example: id (`card`).
- Game enumerations are sent as ids too, with the category `enum:...`, by name and not by the game's own number. The three exceptions are marked "raw number".
- "0/1" is no/yes. "Seat" is the 0-based player position.
- Column "None" gives the value for "missing or does not apply". "–" means there is always a value.
- Percentages of chance are in 1/10000.

## Messages

Both directions: a length (unsigned 32 bit) followed by that many bytes. A command has at most 131072 bytes. One OBS answer may hold several frames one after another; `FRAME_BYTES` in each header gives its length.

| Command | Words (32 bit each) |
|---|---|
| RESET, 64 bytes | 0: magic 0x4D435053; 1: 1; 2: number of seats 1–4; 3: view (`ViewMode`, use 0); 4: view seat (use −1); 5: ascension 0–20 (multiplayer is limited to 10); 6–9: character of seat 0–3, id (`character`), 0 for unused seats; 10: 1 = seed given, 0 = the host picks one; 11, 12: low and high half of the seed; 13: reset flags; 14: decision limit, 0 = host default (100000); 15: 0 |
| STEP, 16 bytes | 0: magic; 1: 2; 2: `STEP_ID` of the OBS being answered; 3: row of the ACTIONS table |
| QUIT, 8 bytes | 0: magic; 1: 3 |

The seed is the game's seed text read as a number: 12 characters in base 34, most significant first, digits `0–9` then `A–Z` without I and O (write O as 0 and I as 1). It must be smaller than 34¹².

| Sent | Answer |
|---|---|
| RESET | OBS. If refused (undefined flag bit, unknown character, bad seed, ...): ERROR 3 and no episode |
| STEP, correct | the next OBS, or TERMINAL when the episode has ended |
| STEP with a wrong `STEP_ID` | ERROR 2, then the pending OBS again |
| STEP with a row outside ACTIONS | ERROR 1, then the pending OBS again |
| damaged message while an OBS is pending | ERROR 3, then the pending OBS again |
| STEP without an episode | ERROR 3 |
| RESET while an OBS is pending | the old episode is dropped without TERMINAL; OBS of the new one |
| QUIT or end of input | the host ends |

An OBS sent again after an ERROR contains only the team frame, without the per-seat frames. An ERROR frame is 640 bytes: 16 empty tables, no additional tables, `GLOBAL[0]` = `ErrorCode`, all other GLOBAL words 0. A TERMINAL frame shows the final state with `KIND` 13, `ACTING_SEAT` −1, no actions and no rows belonging to a screen; if the state can no longer be read, all tables are empty.

`MsgType`: 1 `OBS`, 2 `TERMINAL`, 3 `ERROR`.

`CmdType`: 1 `RESET`, 2 `STEP`, 3 `QUIT`.

`ErrorCode`: 1 `BAD_INDEX`, 2 `STALE_STEP`, 3 `BAD_MESSAGE`.

`ViewMode`: 0 `TEAM`, 1 `SEAT`.

## Frame layout

| Byte | Content |
|---|---|
| 0 | header, 16 words |
| 64 | GLOBAL, 64 words |
| 320 | directory of tables 0–15: 5 words each: table number, rows, columns, byte offset of the data, hash of the data |
| 640 | data of tables 0–15 in this order, row by row, without gaps |
| after that | tables 16–31 in this order; each is one 5-word directory entry immediately followed by its data (offset = position of the entry + 20) |

All 32 tables are always present, also when they have no rows. The offset of an empty base table is where its data would start. The hash is FNV-1a, 32 bit (start 2166136261, prime 16777619), over the data bytes, stored as a signed number; for an empty table −2128831035.

If a table has more rows than allowed, the surplus is cut, rows that depended on it are dropped and the flag `OVERFLOW` is set. Do not play on such a frame.

| No. | Table | Columns | Most rows |
|---|---|---|---|
| 0 | SEATS | 32 | 4 |
| 1 | CARDS | 25 | 1024 |
| 2 | VARS | 8 | 4096 |
| 3 | CREATURES | 16 | 32 |
| 4 | POWERS | 10 | 256 |
| 5 | INTENTS | 10 | 64 |
| 6 | RELICS | 9 | 160 |
| 7 | POTIONS | 7 | 48 |
| 8 | ORBS | 5 | 40 |
| 9 | ARROWS | 3 | 16 |
| 10 | MAP_NODES | 6 | 96 |
| 11 | MAP_EDGES | 2 | 192 |
| 12 | OPTIONS | 14 | 256 |
| 13 | REFS | 6 | 256 |
| 14 | CELLS | 6 | 121 |
| 15 | ACTIONS | 7 | 1024 |
| 16 | FORECAST | 17 | 256 |
| 17 | TURN | 11 | 4 |
| 18 | FOE | 5 | 32 |
| 19 | ROUTE | 12 | 96 |
| 20 | STRUCT_REF | 7 | 128 |
| 21 | PUB_RUN | 12 | 1 |
| 22 | PUB_CARD_META | 13 | 128 |
| 23 | PUB_FOE_PASSIVE | 5 | 32 |
| 24 | PUB_CARD_ROW_EXTRA | 6 | 128 |
| 25 | PUB_MAP_NODE_ODDS | 7 | 96 |
| 26 | PUB_PARENT_MENU | 8 | 64 |
| 27 | POT_CALC | 17 | 48 |
| 28 | CARD_X_CALC | 8 | 64 |
| 29 | FOE_CALC5 | 11 | 32 |
| 30 | FOE_CALC6 | 14 | 32 |
| 31 | TURN_CALC6 | 20 | 4 |

### Header

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `MAGIC` | 0x424F5053 | – | Marks a frame. |
| 1 | `SCHEMA_VERSION` | 1 | – | Version of this format. |
| 2 | `MSG_TYPE` | `MsgType` | – | Kind of message. |
| 3 | `VOCAB_HASH` | hash | – | Hash of `configs/vocab.json`, see below. |
| 4 | `CATALOG_HASH` | 1873713806 | – | Hash of the card table, see below. |
| 5 | `EPISODE_ID` | ≥1 | 0 | Goes up by one with every accepted RESET. |
| 6 | `STEP_ID` | ≥0 | – | Number of decisions answered so far in this episode; in TERMINAL the total. |
| 7 | `FRAME_BYTES` | bytes | – | Length of this frame. |
| 8 | `N_TABLES` | 32 | – | Number of tables; 16 in ERROR. |
| 9 | `GLOBAL_LEN` | 64 | – | Words in GLOBAL. |
| 10 | `FLAGS` | `FrameFlag` | 0 | Flags of the frame. |
| 11 | `RESULT` | `Result` | 0 | Result of the episode, only in TERMINAL. |
| 12 | `N_ACTIONS` | ≥0 | 0 | Rows of ACTIONS. |
| 13 | `AUTO_STEPS` | ≥0 | 0 | Decisions the host carried out itself since the previous OBS. |
| 14 | `HOST_US` | µs | 0 | Time spent building the frame; information only. |
| 15 | `RESERVED` | 0 | 0 | Unused. |

A table hash (`VOCAB_HASH`, `CATALOG_HASH`) is the first 4 bytes of the SHA-256 of the JSON file, read as a signed little-endian number. The JSON is first written with sorted keys, without spaces, non-ASCII characters unescaped, in UTF-8.

`FrameFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `TERMINAL` | This is the last frame of the episode. |
| 1 | 2 | `OVERFLOW` | A table was cut; discard the episode. |
| 2 | 4 | `ELIDED` | Never set. |
| 3 | 8 | `HAS_MAP` | MAP_NODES has rows. |
| 4 | 16 | `DECK_IN_COMBAT` | The deck is listed during combat; never with these reset flags. |
| 5 | 32 | `TEAM_VIEW` | View is `TEAM`; always set. |
| 6 | 64 | `UPGRADE_PREVIEW` | There is at least one card row in zone `PREVIEW`. |
| 7 | 128 | `TARGET_PREVIEW` | There is at least one VARS row for a particular target. |

`Result`: 0 `IN_PROGRESS`, 1 `WIN`, 2 `LOSS`, 3 `ABORTED`.

## Reset flags

134216475 sets the bits marked "on". Bits 14–24 do not add columns; they make the calculated tables more exact, and the network was trained with all of them. Their effect is already contained in the definitions below.

| Bit | Name | On | Effect |
|---|---|---|---|
| 0 | `AUTO_SINGLE` | on | A decision with one legal action is carried out by the host and counted in `AUTO_STEPS`. Gold rewards are taken automatically as well, except while an owned relic makes the order matter. |
| 1 | `MAP_IN_COMBAT` | on | Map tables are also filled during combat. |
| 2 | `DECK_IN_COMBAT` | – | The deck is also listed during combat. |
| 3 | `UPGRADE_PREVIEWS` | on | Adds `PREVIEW` card rows to upgrade, enchant and fixed-transform choices. |
| 4 | `TARGET_PREVIEWS` | on | Adds VARS rows for each possible target. Required by the calculated tables. |
| 5 | `ELIDE_UNCHANGED` | – | Accepted, no effect. |
| 6 | – | – | Asks every seat for team votes. When off, one seat is asked and the host votes for all. |
| 7 | – | – | Offers `UNDO_END_TURN`. |
| 8 | `FORECAST` | on | Adds table 16. |
| 9 | `CALC` | on | Adds tables 17–19. |
| 10 | `HIDDEN` | – | Reveals the hidden draw order. Not used. |
| 11 | `KNOWN_DRAW_POSITIONS` | on | Lists draw-pile cards whose position the players know with that position. |
| 12 | `STRUCTURED_REFS` | on | Adds table 20. |
| 13 | `PUBLIC_INPUTS_V2` | on | Adds tables 21–26 and `TRIGGER_ARMED`; several corrections to the calculation (disintegration, poison before doom, enchantment block, duplication, thorns, orbs). |
| 14 | `CALC_TAINTED` | on | Counts the damage that playing tainted skills adds to enemy attacks. |
| 15 | `CALC_WITHERING_PRESENCE` | on | Counts the hand damage of `WITHERING_PRESENCE_POWER` when its countdown runs out. |
| 16 | `CALC_STEAM_ERUPTION` | on | Models `STEAM_ERUPTION_POWER` in forecast, guards and explosive deaths. |
| 17 | `CALC_FOOL_DOUBLE_BLOCK` | on | `CHO_LIMBS` and `CHO_FIRM` give their block twice. |
| 18 | `CALC_FOOL_STRETCH_ONCE` | on | The bonus of `STRETCH_POWER` counts once. |
| 19 | `CALC_REPLAY_POWERS` | on | Models extra plays from `ECHO_FORM_POWER`, `BURST_POWER`, `ONE_TWO_PUNCH_POWER`, `KI_VERSE_POWER` and `THROWING_AXE`. |
| 20 | `CALC_ONCE_MODIFIERS` | on | Bonuses for the next card only are counted once: `UNMOVABLE_POWER`, `VAMBRACE`, `PAELS_LEGION`, `LETHALITY_POWER`, `VIGOR_POWER`, `GIGANTIFICATION_POWER`, `PEN_NIB`, `AIM_POWER`, `QUIETUS_POWER`. |
| 21 | `CALC_BLOCK_AND_LETHAL_GUARDS` | on | `INTANGIBLE_POWER` limits a hit before block; `SHADOWMELD_POWER` multiplies end-of-turn block; `ESCAPE_PLAN` gives block only if a skill is certain to be drawn. |
| 22 | `CALC_NECRO_REGENT_TRUTH` | on | Own doom, missing Osty, sacrifice cards, `DEATHS_DOOR`, `VOID_FORM_POWER`, `PARTICLE_WALL`, `HEAVENLY_DRILL`, `CHEMICAL_X`. |
| 23 | `CALC_CLASS_TRUTH_MISC` | on | Conditions of `EVIL_EYE`, `SECOND_WIND`, `DISMANTLE`, `SPITE`, `PACTS_END`, `FLAME_BARRIER`, `NAIL`, `THE_MOON`, `JUDGEMENT`, `KNIFE_TRAP`, `NORMALITY`, `MEMENTO_MORI`, cards that cost HP, `CONSUMING_SHADOW_POWER`, and `EXTRA_TURN_POWER` (enemy turn is skipped). |
| 24 | `CALC4_TRUTH` | on | `SANDPIT_POWER` death, end-of-turn area damage, more relics in `TRIGGER_ARMED`, event relics in table 20. |
| 25 | `CALC5_TRUTH` | on | Adds tables 27–29, GLOBAL 62–63 and the damage limit of `SLIPPERY_POWER`. |
| 26 | `CALC6_TRUTH` | on | Adds tables 30–31, `HAND_FLAGS` bits 4–7, the bound-card limit, orb and summon search, and `LOCKED` on shop potions without a free slot. |
| 27 | `CALC6R6_TRUTH` | – | Adds tables 32 and 33. Not used. |

**Not used by this network:** HDRAW (needs bit 10), CALC6R6_RUN and FOE_CALC6R6 (need bit 27). Do not send them.

## Per-seat frames

These extra frames follow the team frame in the same message when all three hold: `ACTING_SEAT` is −1 (several seats may act), there is more than one seat, and the host was started with the environment variable `SPIREHOST_PER_SEAT_CALC=1`. `ACTING_SEAT` is −1 only in combat when at least two seats have a legal action. The message then holds 1 + number of seats frames: team frame, seat 0, seat 1, ... Dead or finished seats get a frame too.

Each per-seat frame is a complete OBS frame with the same `EPISODE_ID`, `STEP_ID`, ACTIONS and rows, and `ACTING_SEAT` remains −1. Only the values below are computed again, for that seat's own hand, energy, powers and relics:

| Table | Team frame | Frame of seat s |
|---|---|---|
| TURN, TURN_CALC6 | one row for each living seat that has not ended its turn (if there is none: each living seat) | one row: seat s |
| FOE, FOE_CALC5, FOE_CALC6 | for the first seat of that list only | for seat s |
| POT_CALC | a row for every seat's potions, but full values only for the first seat of the list | same rows, full values only for the potions of seat s |
| CARDS `HAND_FLAGS` bits 4–7 | for the hands of all seats of the list | only for the hand of seat s |
| PUB_FOE_PASSIVE | flags 3–6 for the first seat of the list, the rest for seat 0 | flags 3–6 for seat s; damage of relics and stuck arrows stays that of seat 0 (only the end-of-turn block tested for `PARRYING_SHIELD` is that of seat s, so `END_TURN_PASSIVE_DMG` and flags 0 and 2 can differ) |
| PUB_RUN | removal count and price of seat 0 | of seat s |
| FOE_CALC5 `CANCELS_MAGIC_BOMB_ON_KILL` | tested for seat 0 | tested for seat s |

Table hashes and `HOST_US` change accordingly. Everything else, including CARD_X_CALC, ROUTE and FORECAST, is identical. If seat s is dead, its TURN and FOE are empty, FOE_CALC5 and FOE_CALC6 contain only values that need no search, and TURN_CALC6 has one row for seat s, also with only such values. In FOE_CALC6, `DMG_TO_KNOCKOUT_GAP` is then 0 (−1 if HP is hidden), `DOOM_GAP_AFTER_HAND` −1, and `KNOCKOUT_CANCELS_ATTACK` is set only for `ADAPTABLE_POWER`, `REATTACH_POWER` and `STEAM_ERUPTION_POWER`.

When a single seat acts (`ACTING_SEAT` ≥ 0) there is one frame and everything is computed for that seat. "The calculated seat" below means the seat chosen by these rules.

## GLOBAL

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `KIND` | `Kind` | 0 | Type of decision. In ERROR: the error code. |
| 1 | `KIND_SUB` | `CardSelectSub`, `TreasurePhase` | 0 | Subtype for `CARD_SELECT` or `TREASURE`. |
| 2 | `N_SEATS` | 1–4 | – | Number of players. |
| 3 | `VIEW_MODE` | `ViewMode` | – | View; always 0 here. |
| 4 | `VIEW_SEAT` | −1 | −1 | View seat; unused in `TEAM`. |
| 5 | `ACTING_SEAT` | 0–3 | −1 | Seat that must decide; −1 = several seats may act, or TERMINAL. |
| 6 | `ASCENSION` | 0–20 | – | Ascension level in force. |
| 7 | `GAME_MODE` | id (`enum:GameMode`) | 0 | Game mode. |
| 8 | `ACT_INDEX` | ≥0 | – | Act number, starting at 0. |
| 9 | `ACT_ID` | id (`act`) | 0 | Which act. |
| 10 | `ACT_FLOOR` | ≥0 | – | Floor within the act. |
| 11 | `TOTAL_FLOOR` | ≥0 | – | Floor counted from the start of the run. |
| 12 | `MAP_ROWS` | ≥0 | – | Highest map row including bosses, plus 1. |
| 13 | `CUR_ROW` | ≥0 | −1 | Map row of the party. |
| 14 | `CUR_COL` | ≥0 | −1 | Map column of the party. |
| 15 | `ROOM_TYPE` | id (`enum:RoomType`) | 0 | Type of the current room. |
| 16 | `BOSS_ENCOUNTER` | id (`encounter`) | 0 | Boss of the act. |
| 17 | `SECOND_BOSS_ENCOUNTER` | id (`encounter`) | 0 | Second boss of the act. |
| 18 | `ANCIENT_EVENT` | id (`event`) | 0 | The Ancient at the start node; 0 if the start node is not an Ancient. |
| 19 | `IN_COMBAT` | 0/1 | 0 | A combat is running. The combat tables have rows only then. |
| 20 | `COMBAT_ROUND` | ≥1 | 0 | Combat round. |
| 21 | `COMBAT_SIDE` | id (`enum:CombatSide`) | 0 | Side whose turn it is. |
| 22 | `PLAYER_PHASE` | id (`enum:PlayerTurnPhase`) | 0 | Turn phase of the acting seat, or of seat 0 if there is none. |
| 23 | `RESERVED_23` | 0 | 0 | Unused. |
| 24 | `PROMPT_KEY` | id (`prompt_key`) | 0 | Heading of a card choice. |
| 25 | `PROMPT_SOURCE_CAT` | `RefCategory` | 0 | Type of the object that asked for the card choice. |
| 26 | `PROMPT_SOURCE_ID` | id in that category | 0 | The object that asked for it. |
| 27 | `SEL_MIN` | ≥0 | 0 | Fewest cards to pick. |
| 28 | `SEL_MAX` | ≥0 | 0 | Most cards to pick. |
| 29 | `SEL_COUNT` | ≥0 | 0 | Cards already picked. |
| 30 | `SEL_FLAGS` | `SelFlag` | 0 | Flags of the card choice. |
| 31 | `EVENT_ID` | id (`event`) | 0 | Event on screen. |
| 32 | `EVENT_PAGE_KEY` | id (`event_page`) | 0 | Page of the event. |
| 33 | `EVENT_FLAGS` | `EventFlag` | 0 | Flags of the event. |
| 34 | `REST_FLAGS` | `RestFlag` | 0 | Flags of the rest site. |
| 35 | `REWARD_FLAGS` | `RewardFlag` | 0 | Flags of the reward screen. |
| 36 | `SHOP_FLAGS` | `ShopFlag` | 0 | Flags of the shop. |
| 37 | `TREASURE_PHASE` | `TreasurePhase` | 0 | Phase of the treasure room. |
| 38 | `CARD_REWARD_FLAGS` | `CardRewardFlag` | 0 | Flags of the card reward. |
| 39 | `BUNDLE_FLAGS` | `BundleFlag` | 0 | Flags of the bundle choice. |
| 40 | `CONFIRM_KEY` | id (`confirm_key`) | 0 | Question of a yes/no decision. |
| 41 | `CRYSTAL_DIVINATIONS` | ≥0 | 0 | Divinations left in the crystal sphere. |
| 42 | `CRYSTAL_TOOL` | id (`enum:CrystalSphereToolType`) | 0 | Selected tool in the crystal sphere. |
| 43 | `PLAYERS_ALIVE` | 0–4 | – | Living players. |
| 44 | `COMBATS_WON` | ≥0 | 0 | Combats won in this run. |
| 45 | `ELITES_WON` | ≥0 | 0 | Elite combats won. |
| 46 | `BOSSES_WON` | ≥0 | 0 | Boss combats won. |
| 47 | `LAST_WON_ROOM_TYPE` | id (`enum:RoomType`) | 0 | Room type of the last combat won. |
| 48 | `LAST_WON_TOTAL_FLOOR` | ≥0 | −1 | Floor of the last combat won. |
| 49 | `TERMINAL_REASON` | `TerminalReason` | 0 | Why the episode ended; only in TERMINAL. |
| 50 | `ABORT_REASON` | 0–10 | 0 | Internal cause of an abort, only in TERMINAL: 1 start failed, 2 game task failed, 3 action failed, 4 screen handler failed, 5 player program failed, 6 no progress, 7 endless loop, 8 strict check failed, 9 disallowed profile change, 10 host error. The network does not see it. |
| 51 | `POLICY_DECISIONS` | ≥0 | 0 | Decisions answered by the player program; only in TERMINAL. |
| 52 | `SEAT_SCREEN0` | `Kind` | 0 | Screen that seat 0 is on. Multiplayer only. The acting seat has the frame's `KIND`; 0 = ready for the next act. |
| 53 | `SEAT_SCREEN1` | `Kind` | 0 | Same for seat 1. |
| 54 | `SEAT_SCREEN2` | `Kind` | 0 | Same for seat 2. |
| 55 | `SEAT_SCREEN3` | `Kind` | 0 | Same for seat 3. |
| 56 | `SEAT_STATUS0` | `SeatStatus` | 0 | What seat 0 has already done. Multiplayer only. |
| 57 | `SEAT_STATUS1` | `SeatStatus` | 0 | Same for seat 1. |
| 58 | `SEAT_STATUS2` | `SeatStatus` | 0 | Same for seat 2. |
| 59 | `SEAT_STATUS3` | `SeatStatus` | 0 | Same for seat 3. |
| 60 | `SEL_ENCHANT_ID` | id (`enchantment`) | 0 | Enchantment to be applied, for `DECK_ENCHANT`. |
| 61 | `SEL_ENCHANT_AMOUNT` | ≥0 | 0 | Its amount. |
| 62 | `ACT_DOMINION` | `ActDominion` | 0 | Dominion in force: in combat that of the combat, otherwise that of the run. 13 = unknown dominion. |
| 63 | `ACT_DOMINION_FLAGS` | `ActDominionFlag` | 0 | Flags of the dominion. |

`Kind`: 0 `NONE`, 1 `MAP`, 2 `COMBAT`, 3 `CARD_SELECT`, 4 `REWARD`, 5 `CARD_REWARD`, 6 `EVENT`, 7 `SHOP`, 8 `REST`, 9 `TREASURE`, 10 `CONFIRM`, 11 `BUNDLE`, 12 `CRYSTAL`, 13 `TERMINAL`.

`CardSelectSub`: 1 `SIMPLE_GRID`, 2 `SIMPLE_GRID_REWARDS`, 3 `COMBAT_PILE`, 4 `HAND`, 5 `HAND_DISCARD`, 6 `HAND_UPGRADE`, 7 `DECK_UPGRADE`, 8 `DECK_TRANSFORM`, 9 `DECK_ENCHANT`, 10 `DECK_REMOVAL`, 11 `DECK_GENERIC`, 12 `CHOOSE_A_CARD`.

`TreasurePhase`: 1 `CHEST`, 2 `RELIC`.

`RefCategory`: 0 `UNKNOWN`, 1 `CARD`, 2 `RELIC`, 3 `POTION`, 4 `POWER`, 5 `ENCHANTMENT`, 6 `AFFLICTION`, 7 `ORB`, 8 `MONSTER`, 9 `EVENT`.

`TerminalReason`: 0 `NONE`, 1 `WIN`, 2 `DEATH`, 3 `DECISION_CAP`, 4 `COMBAT_TURN_CAP`, 5 `OTHER_TRUNCATION`, 6 `ABORTED`.

`ActDominion`: 0 `NONE`, 1 `AEONGLASS`, 2 `CEREMONIAL_BEAST`, 3 `INSATIABLE`, 4 `KAISER_CRAB`, 5 `KIN`, 6 `KNOWLEDGE_DEMON`, 7 `LAGAVULIN_MATRIARCH`, 8 `QUEEN`, 9 `SOUL_FYSH`, 10 `TEST_SUBJECT`, 11 `VANTOM`, 12 `WATERFALL_GIANT`, 13 `UNKNOWN`.

`SelFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `CAN_SKIP` | Picking nothing is allowed. |
| 1 | 2 | `CANCELABLE` | The choice can be cancelled. |
| 2 | 4 | `MANUAL_CONFIRM` | The choice must be confirmed. |
| 3 | 8 | `UNPOWERED_PREVIEWS` | Card numbers are shown without powers. |
| 4 | 16 | `PRETEND_PLAYABLE` | Cards are shown as if they could be played. |
| 5 | 32 | `UPGRADE_PREVIEW` | `PREVIEW` rows exist. |

`EventFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `SHARED` | All seats vote on the event together. |
| 1 | 2 | `ANCIENT` | The event is an Ancient. |
| 2 | 4 | `FINISHED` | The event is over; only `PROCEED` is left and there are no OPTIONS rows. |

`RestFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `HAS_OPTIONS` | At least one option can be chosen. |
| 1 | 2 | `CHOSEN` | At least one option was used here. |

`RewardFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `NO_SKIP` | Rewards cannot be left behind. |

`ShopFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `FAKE_MERCHANT` | The shop is the fake merchant. |

`CardRewardFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `CAN_SKIP` | The card reward can be skipped. |
| 1 | 2 | `CAN_REROLL` | It can be rerolled. |

`BundleFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `CAN_SKIP` | The bundles can be skipped. |

`SeatStatus`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `PROCEEDED` | Has left the room. |
| 1 | 2 | `VOTED_MAP` | Has voted for a map node. |
| 2 | 4 | `ACT_READY` | Is ready for the next act. |
| 3 | 8 | `VOTED_SHARED_EVENT` | Has voted on the shared event page. |
| 4 | 16 | `VOTED_TREASURE` | Has voted for a treasure relic. |
| 5 | 32 | `REST_DONE` | Is finished at the rest site. |

Seat status is cleared on entering a room, the event vote also when the page changes.

`ActDominionFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `IS_DREAD_RUN` | Game mode is Dread. |
| 1 | 2 | `ACTIVE_IN_COMBAT` | The current combat has a dominion. |
| 2 | 4 | `ACTIVE_IN_RUN` | The run has a dominion. |
| 3 | 8 | `CLEARED_FOR_BOSS` | Dread run, no dominion in force, current room is the boss. |
| 4 | 16 | `IS_ENEMY_BUFF_DOMINION` | Dominion is 2, 4, 10, 11 or 12. |
| 5 | 32 | `IS_PLAYER_DEBUFF_DOMINION` | Dominion is 1, 3, 5, 6, 7, 8 or 9. |
| 6 | 64 | `HAS_SLIPPERY_DOMINION` | Dominion is `VANTOM`. |
| 7 | 128 | `HAS_EXPLOSIVE_DOMINION` | Dominion is `WATERFALL_GIANT`. |

## Base tables

### 0 SEATS

One row per seat, in seat order. Outside combat all combat columns are 0 unless stated.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | Seat; equals the row number. |
| 1 | `CHARACTER_ID` | id (`character`) | – | Character. |
| 2 | `CREATURE_ROW` | row of CREATURES | −1 | The player's creature; −1 outside combat. |
| 3 | `PRIVATE_VISIBLE` | 1 | – | Private information of the seat is visible; always 1 in `TEAM`. |
| 4 | `ALIVE` | 0/1 | – | The player is alive. |
| 5 | `HP` | ≥0 | – | Current HP. |
| 6 | `MAX_HP` | ≥0 | – | Maximum HP. |
| 7 | `BLOCK` | ≥0 | 0 | Current block. |
| 8 | `GOLD` | ≥0 | – | Gold. |
| 9 | `POTION_SLOTS` | ≥0 | – | Number of potion slots, filled or empty. |
| 10 | `ENERGY` | ≥0 | −1 | Current energy; −1 outside combat. |
| 11 | `MAX_ENERGY` | ≥0 | – | Energy per turn; in combat after all modifiers, outside the base value. |
| 12 | `STARS` | ≥0 | 0 | Current stars. |
| 13 | `ORB_CAPACITY` | 0–10 | 0 | Number of orb slots. |
| 14 | `HAND_COUNT` | ≥0 | 0 | Cards in hand. |
| 15 | `DRAW_COUNT` | ≥0 | 0 | Cards in the draw pile. |
| 16 | `DISCARD_COUNT` | ≥0 | 0 | Cards in the discard pile. |
| 17 | `EXHAUST_COUNT` | ≥0 | 0 | Cards in the exhaust pile. |
| 18 | `DECK_COUNT` | ≥0 | – | Cards in the permanent deck. |
| 19 | `READY_TO_END_TURN` | 0/1 | 0 | The seat has ended its turn. |
| 20 | `TURN_NUMBER` | ≥0 | 0 | The player's own turn counter in this combat. |
| 21 | `ARROW_SLOTS` | ≥0 | 0 | Number of arrow slots. |
| 22 | `ARROWS_AVAILABLE` | ≥0 | 0 | Arrows ready to shoot. |
| 23 | `MELODY_BITS` | bits 0–2 | 0 | Character `FOOL`: 1 Wah, 2 Cho, 4 Ki already played for the melody. |
| 24 | `CARDS_PLAYED_TURN` | ≥0 | 0 | Cards played this turn; extra plays by replay do not count. A card that is still being carried out (for example during its card choice) is not counted yet. |
| 25 | `ATTACKS_PLAYED_TURN` | ≥0 | 0 | Attacks among them. |
| 26 | `SKILLS_PLAYED_TURN` | ≥0 | 0 | Skills among them. |
| 27 | `POWERS_PLAYED_TURN` | ≥0 | 0 | Powers among them. |
| 28 | `CARDS_DRAWN_TURN` | ≥0 | 0 | Cards drawn this turn. |
| 29 | `ENERGY_SPENT_TURN` | ≥0 | 0 | Energy spent this turn. |
| 30 | `STARS_GAINED_TURN` | ≥0 | 0 | Stars gained this turn; losses are not subtracted. |
| 31 | `HP_LOSS_EVENTS_COMBAT` | ≥0 | 0 | How many times damage got past block in this combat. |

### 1 CARDS

Row order: zones `HAND`, `DRAW`, `DISCARD`, `EXHAUST`, `PLAY`, `DECK`, `CHOICE`, then `PREVIEW` and `OFFER`; inside a zone by seat.

- `HAND`, `PLAY`: one row per card, in order.
- `DRAW`: cards with a known position first (counted from the top, 0 is drawn next), then all others grouped.
- `DISCARD`, `EXHAUST`, `DECK` and the unknown part of `DRAW`: **grouped**. Identical cards form one row with `COUNT`, sorted by content (see the rules at the end). This also hides the order. `DECK` is listed only outside combat.
- `CHOICE`: cards of a card choice. Cards from a pile are grouped as in the pile; others are single.
- `PREVIEW`: how a `CHOICE` card would look afterwards.
- `OFFER`: cards of a reward, shop, event option or bundle.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `ZONE` | `Zone` | – | Where the card is. |
| 1 | `SEAT` | 0–3 | – | Owner, or the seat that is choosing. |
| 2 | `POS` | ≥0 | −1 | Position in the zone; −1 for grouped and `PREVIEW` rows. `CHOICE`: hand position if from the hand, otherwise number of the candidate. `OFFER`: number of the option; in a bundle, number of the card in it. |
| 3 | `COUNT` | ≥1 | – | Number of identical cards in the row. |
| 4 | `CARD_ID` | id (`card`) | – | Which card. |
| 5 | `UPGRADE_LEVEL` | ≥0 | 0 | Upgrade level. |
| 6 | `ENERGY_COST` | any | 0 | Current cost with all modifiers; 0 for X cards (see `COSTS_X`). May be negative for cards without a cost. |
| 7 | `COST_FLAGS` | `CostFlag` | 0 | Flags of the cost. |
| 8 | `ENERGY_COST_COLOR` | id (`enum:CardCostColor`) | 0 | Color in which the cost is shown; `HAND` only. |
| 9 | `STAR_COST` | ≥0 | −1 | Star cost; 0 for star-X cards (see `STAR_X`). |
| 10 | `STAR_COST_COLOR` | id (`enum:CardCostColor`) | 0 | Color of the star cost; `HAND` only. |
| 11 | `KEYWORD_BITS` | bits 0–6 | 0 | Keywords now on the card: 1 Exhaust, 2 Ethereal, 4 Innate, 8 Unplayable, 16 Retain, 32 Sly, 64 Eternal. |
| 12 | `ENCHANT_ID` | id (`enchantment`) | 0 | Enchantment. |
| 13 | `ENCHANT_AMOUNT` | ≥0 | −1 | Its number; −1 if there is no enchantment, or if none is shown and it is not above 0. |
| 14 | `ENCHANT_STATUS` | id (`enum:EnchantmentStatus`) | 0 | Whether the enchantment is active. |
| 15 | `AFFLICTION_ID` | id (`affliction`) | 0 | Affliction. |
| 16 | `AFFLICTION_AMOUNT` | ≥0 | 0 | Its number. |
| 17 | `REPLAY_COUNT` | ≥0 | 0 | Extra plays built into the card, including its enchantment. |
| 18 | `HAND_FLAGS` | `HandFlag`, `Calc6HandFlag` | 0 | Flags of a hand card; `HAND` only. |
| 19 | `UNPLAYABLE_REASON` | raw number | 0 | `HAND` only. Why the card cannot be played: the game's own flag value, passed on unchanged. Take it from your own copy of the game. |
| 20 | `VAR_OFF` | row of VARS | −1 | First VARS row of the card. |
| 21 | `VAR_CNT` | ≥0 | 0 | Number of VARS rows. |
| 22 | `LINK_ROW` | row of CARDS | −1 | `CHOICE`: the same card in its pile or hand. `PREVIEW`: the `CHOICE` row it belongs to. |
| 23 | `AUX` | see text | −1 | `CHOICE`: source pile, id (`enum:PileType`), 0 = none. `OFFER`: bundle number, −1 if no bundle. Other zones −1. |
| 24 | `SEL_COUNT` | ≥0 | 0 | `CHOICE`: copies of this row already picked. |

`Zone`: 0 `NONE`, 1 `HAND`, 2 `DRAW`, 3 `DISCARD`, 4 `EXHAUST`, 5 `PLAY`, 6 `DECK`, 7 `CHOICE`, 8 `OFFER`, 9 `PREVIEW`.

`CostFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `COSTS_X` | Costs all energy (X). |
| 1 | 2 | `COST_JUST_UPGRADED` | Energy cost changed by the upgrade being previewed; rarely also set on real cards. |
| 2 | 4 | `STAR_X` | Costs all stars. |
| 3 | 8 | `STAR_JUST_UPGRADED` | Star cost changed by the upgrade being previewed; rarely also set on real cards. |
| 4 | 16 | `STAR_VISIBLE` | The card shows a star cost. |

`HandFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `CAN_PLAY` | The card can be played now. Also set if the seat has already ended its turn or there is no target at the moment; only ACTIONS says what can be done. |
| 1 | 2 | `GLOW_GOLD` | The card glows gold (its bonus condition is met). |
| 2 | 4 | `GLOW_RED` | The card glows red. |
| 3 | 8 | `UNPLAYABLE_ICON` | It cannot be played, and missing energy or stars are not among the reasons. |

`Calc6HandFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 4 | 16 | `ORB_LETHAL_FIRST_STEP` | The orb search (see TURN_CALC6) starts a shortest winning sequence with this card; if none wins, a shortest sequence that kills some enemy. |
| 5 | 32 | `ORB_OVERFLOWS_DARK_NONLETHAL` | Its new orb pushes out a dark orb with a positive evoke value without killing anything. |
| 6 | 64 | `ORB_PROTECTS_DARK` | `CAPACITOR` or `MODDED`: playing it first makes such an overflow lose fewer dark orbs. Only below 10 slots and if no orb sequence wins. |
| 7 | 128 | `ORB_LOOP_SLOT0_UPGRADE` | With `LOOP_POWER` or `GOLD_PLATED_CABLES`: playing it puts a dark orb in front where there was none, without evoking a dark orb. |

### 2 VARS

The numbers printed on cards, powers, relics, potions and options. Only numeric variables that appear in the object's text get a row. For a power, its amount gets a row only if the icon does not already show it.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 1, 4, 6, 7, 12 | – | Table of the owner. |
| 1 | `OWNER_ROW` | row | – | Row of the owner. |
| 2 | `TARGET_ROW` | row of CREATURES | −1 | Target for which the number is computed; −1 = no target. Rows with a target exist only for hand cards in combat, and only for variables whose number differs from the row without target. Cards aimed at one creature: one for each target that has a PLAY_CARD action in this frame. Cards hitting all or random enemies: one for each hittable enemy, also if the card cannot be played now and during a card choice. Variables of the enchantment never get such rows. |
| 3 | `VAR_ID` | id (`var_name`) | – | Name of the variable. |
| 4 | `SHOWN` | any | – | Number as displayed now, with all modifiers. |
| 5 | `BASE` | any | – | Base number. |
| 6 | `ENCHANTED` | any | – | Number after the enchantment only; equals `BASE` for anything but cards. |
| 7 | `FLAGS` | `VarFlag` | 0 | Flags. |

`VarFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `JUST_UPGRADED` | Changed by the upgrade being previewed. Also stays set on a real card whose number was raised during the combat, such as `WITHER`, in every zone. |
| 1 | 2 | `LOCSTRING` | Number of an option text; `SHOWN` = `BASE` = `ENCHANTED`. |
| 2 | 4 | `ENCHANTMENT` | Belongs to the enchantment's text. If card and enchantment use the same name, only the card's row exists. |

### 3 CREATURES

Only in combat. First the player side (players and pets), then the enemies, each in game order.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `KIND` | `CreatureKind` | – | Player, pet or enemy. |
| 1 | `SEAT` | 0–3 | −1 | Player, or owner of the pet; −1 for enemies. |
| 2 | `POS` | ≥0 | – | Position on its side. |
| 3 | `MODEL_ID` | id (`character` or `monster`) | – | For players the character, otherwise the monster. |
| 4 | `HP` | ≥0 | −1 | Current HP; −1 if hidden or practically infinite. |
| 5 | `MAX_HP` | ≥0 | −1 | Maximum HP, same rule (hidden for non-players from 9999). |
| 6 | `HP_DISPLAY` | id (`enum:HpDisplay`) | – | How the HP bar is shown. |
| 7 | `BLOCK` | ≥0 | 0 | Current block. |
| 8 | `ALIVE` | 0/1 | – | Is alive. |
| 9 | `HITTABLE` | 0/1 | – | Can be hit now. |
| 10 | `SLOT_ID` | id (`slot_name`) | 0 | Named place in the encounter. |
| 11 | `POWER_OFF` | row of POWERS | −1 | First power. |
| 12 | `POWER_CNT` | ≥0 | 0 | Number of powers. |
| 13 | `INTENT_OFF` | row of INTENTS | −1 | First intent. |
| 14 | `INTENT_CNT` | ≥0 | 0 | Number of intents. |
| 15 | `POISON_NEXT_TURN` | ≥0 | 0 | Poison damage at the start of its next turn. |

`CreatureKind`: 1 `PLAYER`, 2 `PET`, 3 `ENEMY`.

### 4 POWERS

Visible powers, by creature, in display order.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | Who has the power. |
| 1 | `POWER_ID` | id (`power`) | – | Which power. |
| 2 | `AMOUNT` | any | 0 | Displayed number; 0 if the power does not stack. |
| 3 | `STACK_TYPE` | id (`enum:PowerStackType`) | – | Whether it stacks. |
| 4 | `TYPE_NOW` | id (`enum:PowerType`) | – | Buff or debuff at its present amount. |
| 5 | `APPLIER_ROW` | row of CREATURES | −1 | Who applied it. |
| 6 | `VISIBLE_MASK` | bits 0–3 | – | Bit s: seat s can see it. |
| 7 | `VAR_OFF` | row of VARS | −1 | First VARS row. |
| 8 | `VAR_CNT` | ≥0 | 0 | Number of VARS rows. |
| 9 | `ORDER` | ≥0 | – | Position among the powers of its owner. |

### 5 INTENTS

Shown intents of living enemies, and of dead ones that will come back. During the enemy turn, enemies that have started their move are left out.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The enemy. |
| 1 | `IDX` | ≥0 | – | Number of the intent within the move. |
| 2 | `INTENT_TYPE` | id (`enum:IntentType`) | – | Type of the intent. |
| 3 | `HITS` | ≥1 | 0 | Number of hits; 0 if not an attack. |
| 4 | `CARD_COUNT` | ≥0 | 0 | Status cards it will add. |
| 5 | `DMG_SEAT0` | ≥0 | −1 | Damage per hit against seat 0 with all modifiers, before block; −1 if not an attack or no such seat. |
| 6 | `DMG_SEAT1` | ≥0 | −1 | Same for seat 1. |
| 7 | `DMG_SEAT2` | ≥0 | −1 | Same for seat 2. |
| 8 | `DMG_SEAT3` | ≥0 | −1 | Same for seat 3. |
| 9 | `FLAGS` | `IntentFlag` | 0 | Flags. |

`IntentFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `HAS_TIP` | The game shows an explanation for the intent. |

### 6 RELICS

Owned relics by seat in the order of the relic bar, then offered relics.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | Owner, or the seat it is offered to. |
| 1 | `ZONE` | `ItemZone` | – | Owned or offered. |
| 2 | `POS` | ≥0 | – | Position in the bar; for offers the number of the option, shared by several relics of one option. |
| 3 | `RELIC_ID` | id (`relic`) | – | Which relic. |
| 4 | `COUNTER` | ≥0 | −1 | Displayed counter; −1 if none is shown. |
| 5 | `STATUS` | id (`enum:RelicStatus`) | – | Displayed state. |
| 6 | `FLAGS` | `RelicFlag` | 0 | Flags. |
| 7 | `VAR_OFF` | row of VARS | −1 | First VARS row. |
| 8 | `VAR_CNT` | ≥0 | 0 | Number of VARS rows. |

`ItemZone`: 1 `OWNED`, 2 `OFFER`.

`RelicFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `USED_UP` | Used up. |
| 1 | 2 | `WAX` | Is a wax relic. |
| 2 | 4 | `MELTED` | Has melted. |
| 3 | 8 | `TRIGGER_ARMED` | In combat, the once-per-turn or once-per-combat effect has not happened yet. Set for `DEMON_TONGUE`, `MINI_REGENT`, `REGALITE`, `RUINED_HELMET`, `PERMAFROST`, `CONDUCTORS_BATON`, `LAVA_LAMP`, `MUSIC_BOX`, `CENTENNIAL_PUZZLE`; for `VENERABLE_TEA_SET` and `FAKE_VENERABLE_TEA_SET` when the energy for the next combat is waiting. |

### 7 POTIONS

Filled slots only, by seat and slot, then offered potions.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | Owner, or the seat it is offered to. |
| 1 | `ZONE` | `ItemZone` | – | Owned or offered. |
| 2 | `SLOT` | ≥0 | – | Potion slot; for offers the number of the option. |
| 3 | `POTION_ID` | id (`potion`) | – | Which potion. |
| 4 | `FLAGS` | `PotionFlag` | 0 | Flags. |
| 5 | `VAR_OFF` | row of VARS | −1 | First VARS row. |
| 6 | `VAR_CNT` | ≥0 | 0 | Number of VARS rows. |

`PotionFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `USABLE` | This frame has a `USE_POTION` action for it. |
| 1 | 2 | `DISCARDABLE` | The player may currently use or throw away potions. During a card choice it stays set although ACTIONS has no such action. |
| 2 | 4 | `QUEUED` | Its use is already waiting to be carried out. |

### 8 ORBS

By seat, front orb first.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | Owner. |
| 1 | `POS` | ≥0 | – | Position; 0 is evoked first. |
| 2 | `ORB_ID` | id (`orb`) | – | Which orb. |
| 3 | `PASSIVE` | ≥0 | – | Passive value now. |
| 4 | `EVOKE` | ≥0 | – | Evoke value now. |

### 9 ARROWS

By seat and slot.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | Owner. |
| 1 | `SLOT` | ≥0 | – | Arrow number. |
| 2 | `STATUS` | id (`enum:ArrowStatus`) | – | Ready, away or destroyed. |

### 10 MAP_NODES

The map of the current act, by row and column; the boss and the second boss come last.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `ROW` | ≥0 | – | Map row; it grows toward the boss. |
| 1 | `COL` | ≥0 | – | Map column. |
| 2 | `POINT_TYPE` | id (`enum:MapPointType`) | – | Symbol of the node; Unknown is the "?" node. |
| 3 | `STATE` | `MapNodeState` | 0 | State. `REACHABLE` = legal next node; if several states apply: current, visited, reachable. |
| 4 | `RESOLVED_ROOM` | id (`enum:RoomType`) | 0 | What a visited "?" node turned out to be. |
| 5 | `FLAGS` | `MapNodeFlag` | 0 | Flags. |

`MapNodeState`: 0 `NORMAL`, 1 `REACHABLE`, 2 `VISITED`, 3 `CURRENT`.

`MapNodeFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `QUEST` | A quest is marked here. |
| 1 | 2 | `BOSS` | Boss node. |
| 2 | 4 | `SECOND_BOSS` | Second boss node. |
| 3 | 8 | `START` | Start node. |
| 4 | 16 | `VOTE_SEAT0` | Seat 0 voted for it. |
| 5 | 32 | `VOTE_SEAT1` | Seat 1 voted for it. |
| 6 | 64 | `VOTE_SEAT2` | Seat 2 voted for it. |
| 7 | 128 | `VOTE_SEAT3` | Seat 3 voted for it. |

### 11 MAP_EDGES

Paths, sorted by both columns.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `FROM_NODE_ROW` | row of MAP_NODES | – | Earlier node. |
| 1 | `TO_NODE_ROW` | row of MAP_NODES | – | Later node. |

### 12 OPTIONS

The buttons of the current screen, in screen order. Which columns are used depends on `KIND`:

| `KIND` | Content |
|---|---|
| `EVENT_OPTION` | `KEY_ID` (`event_option_key`); offered relic in `REF_TABLE`/`REF_ROW`; all relics, cards and other objects mentioned in REFS |
| `REST_OPTION` | `KEY_ID` (`rest_option`); `LOCKED` if disabled; for healing the real amount is in VARS |
| `REWARD_ITEM` | `KEY_ID` (`enum:RewardType`); gold in `AMOUNT`; potion, relic or special card in `REF_ROW`; an unopened card reward does not reveal its cards; taken rewards have no row; potion is `LOCKED` without a free slot |
| `SHOP_ENTRY` | `KEY_ID` (`shop_section`); `PRICE`; the item in `REF_ROW`. Sold goods keep their row: `PRICE` −1, no `STOCKED`, no `REF_ROW`; their flags `AFFORDABLE` and `ON_SALE` mean nothing. Goods the seat cannot afford have no action, but are not `LOCKED` |
| `CARD_REWARD_ALT` | `KEY_ID` (`card_reward_alt`): skip, reroll and the like. The cards themselves are `OFFER` rows of CARDS |
| `TREASURE_RELIC` | `KEY_ID` 0; the relic in `REF_ROW` |
| `BUNDLE` | `KEY_ID` 0; `GROUP`; its cards in REFS |
| `CONFIRM_CHOICE` | row 0 is NO, row 1 is YES (`confirm_key`) |

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `KIND` | `OptionKind` | – | Type of option. |
| 1 | `SEAT` | 0–3 | – | Seat that is choosing. |
| 2 | `POS` | ≥0 | – | Original number of the button on the screen. |
| 3 | `KEY_ID` | id, see above | 0 | Name of the option. |
| 4 | `FLAGS` | `OptionFlag` | 0 | Flags. |
| 5 | `PRICE` | gold | −1 | Price; −1 if not for sale or sold out. |
| 6 | `AMOUNT` | gold | −1 | Gold amount of a reward. |
| 7 | `REF_TABLE` | 1, 6, 7 | −1 | Table of the offered object. |
| 8 | `REF_ROW` | row | −1 | Row of the offered object. |
| 9 | `GROUP` | ≥0 | −1 | Bundle number. |
| 10 | `VAR_OFF` | row of VARS | −1 | First VARS row. |
| 11 | `VAR_CNT` | ≥0 | 0 | Number of VARS rows. |
| 12 | `REF_OFF` | row of REFS | −1 | First REFS row. |
| 13 | `REF_CNT` | ≥0 | 0 | Number of REFS rows. |

`OptionKind`: 1 `EVENT_OPTION`, 2 `REST_OPTION`, 3 `REWARD_ITEM`, 4 `SHOP_ENTRY`, 5 `CARD_REWARD_ALT`, 6 `TREASURE_RELIC`, 7 `BUNDLE`, 8 `CONFIRM_CHOICE`.

`OptionFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `LOCKED` | Cannot be chosen now. |
| 1 | 2 | `LETHAL` | The game warns that it would kill the player. Our host offers no action for such an option, although `LOCKED` is not set. |
| 2 | 4 | `ON_SALE` | Card at a reduced price. |
| 3 | 8 | `STOCKED` | Still for sale. |
| 4 | 16 | `AFFORDABLE` | The seat has enough gold. |
| 5 | 32 | `IS_PROCEED` | The option only continues. |
| 6 | 64 | `WAS_CHOSEN` | Was already chosen earlier in this event. |
| 7 | 128 | `VOTE_SEAT0` | Seat 0 voted for it (event, treasure). |
| 8 | 256 | `VOTE_SEAT1` | Seat 1 voted for it. |
| 9 | 512 | `VOTE_SEAT2` | Seat 2 voted for it. |
| 10 | 1024 | `VOTE_SEAT3` | Seat 3 voted for it. |

### 13 REFS

Objects an option refers to. For an event option: its relic, then cards, then the rest.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 12 | – | Always OPTIONS. |
| 1 | `OWNER_ROW` | row of OPTIONS | – | The option. |
| 2 | `CATEGORY` | `RefCategory` | – | Type of the object. |
| 3 | `VOCAB_ID` | id in that category | – | The object. |
| 4 | `ENT_TABLE` | 1, 6, 7 | −1 | Table with its details (an `OFFER` row). |
| 5 | `ENT_ROW` | row | −1 | Row with its details. |

### 14 CELLS

Crystal sphere board, by `Y`, then `X`.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `X` | ≥0 | – | Column. |
| 1 | `Y` | ≥0 | – | Row. |
| 2 | `HIDDEN` | 0/1 | – | Still covered. |
| 3 | `ITEM_TYPE` | id (`enum:CrystalSphereItemType`) or −1 | 0 | Item in the open cell; 0 = empty; −1 = covered. |
| 4 | `ITEM_GOOD` | 0/1 | −1 | The item is good; −1 if covered or empty. |
| 5 | `ITEM_IDX` | ≥0 | −1 | Number of the item; cells of one item share it. |

### 15 ACTIONS

All legal actions. The row number is the answer to send in STEP.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `VERB` | `Verb` | – | What to do. |
| 1 | `SEAT` | 0–3 | – | Who does it. |
| 2 | `SRC_TABLE` | table | −1 | Table of the object used. |
| 3 | `SRC_ROW` | row | −1 | Row of the object used. |
| 4 | `TGT_ROW` | row of CREATURES | −1 | Target. |
| 5 | `AUX` | see below | 0 | Extra detail. |
| 6 | `FLAGS` | 0 | 0 | Always 0. |

`Verb`:

| Value | Name | Meaning |
|---|---|---|
| 0 | `INVALID` | Never sent. |
| 1 | `END_TURN` | End the turn; no source. |
| 2 | `UNDO_END_TURN` | Take back the end of turn; never offered with these reset flags. |
| 3 | `PLAY_CARD` | Source: `HAND` card. Target: an enemy for cards aimed at one enemy, another living player for cards aimed at an ally, otherwise −1. |
| 4 | `USE_POTION` | Source: owned potion. Target in combat: enemy or player if the potion needs one, otherwise −1; outside combat −1. |
| 5 | `DISCARD_POTION` | Source: owned potion. Also offered outside combat. |
| 6 | `TRAVEL` | Source: MAP_NODES row. |
| 7 | `SELECT_CARD` | Pick one copy of a `CHOICE` row. |
| 8 | `CONFIRM_SELECTION` | Finish a card choice; offered once `SEL_MIN` is reached. |
| 9 | `CANCEL` | Cancel a card choice. |
| 10 | `SKIP` | Take nothing: card choice with nothing picked, treasure with one player, bundles. |
| 11 | `CHOOSE_OPTION` | Source: OPTIONS row. `AUX`: for the rest option `MEND` the seat to be healed (one action per other seat), otherwise 0. |
| 12 | `PICK_OFFER_CARD` | Take a card of a card reward; source: `OFFER` card. |
| 13 | `PROCEED` | Leave the reward, shop, rest site, finished event or treasure. |
| 14 | `OPEN_CHEST` | Open the chest. |
| 15 | `CRYSTAL_CLICK` | Source: CELLS row. `AUX`: tool, id (`enum:CrystalSphereToolType`). |

## Additional tables

### 16 FORECAST

What each enemy that is alive or will come back, and has not yet started its move, will do in its next two turns after the one now shown, as far as its fixed move pattern tells. The two turns are the rows with `AHEAD` 1 and 2. If the next move is not certain there is one group of rows per candidate move. Rows are ordered by enemy, `AHEAD`, `CAND`, `IDX`. This includes enemies whose shown move has no intents or is hidden.

- The damage numbers assume today's powers, except for changes that are certain (growing hits, strength gained every turn, explosion of `STEAM_ERUPTION_POWER`).
- For a random choice the chance is weight ÷ sum of weights of the moves allowed by the monster's repeat and cooldown rules, following the simulated history, rounded to 1/10000 (half to even).
- When nothing can be said (hidden intent, no known follow-up, more than 6 candidates) there is a single row: `CLASS` `UNKNOWN`, flag `NO_INTENTS`, damage −1, `CAND`, `N_CAND`, `PROB` 0, `MOVE_ORD` −1. `SHOWN_ORD` is still filled. If the unknown lies in `AHEAD` 1, `AHEAD` 2 is unknown too.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The enemy. |
| 1 | `IDX` | ≥0 | 0 | Number of the intent within the move. |
| 2 | `INTENT_TYPE` | id (`enum:IntentType`) | 0 | Type of the intent. |
| 3 | `HITS` | ≥1 | 0 | Number of hits; 0 if not an attack. |
| 4 | `CARD_COUNT` | ≥0 | 0 | Status cards it will add. |
| 5 | `DMG_SEAT0` | ≥0 | −1 | Damage per hit against seat 0, before block. |
| 6 | `DMG_SEAT1` | ≥0 | −1 | Same for seat 1. |
| 7 | `DMG_SEAT2` | ≥0 | −1 | Same for seat 2. |
| 8 | `DMG_SEAT3` | ≥0 | −1 | Same for seat 3. |
| 9 | `FLAGS` | `ForecastFlag` | 0 | Flags. |
| 10 | `AHEAD` | 1, 2 | – | How many enemy turns after the shown one. |
| 11 | `CAND` | 0–5 | 0 | Number of the candidate move, by first appearance. |
| 12 | `N_CAND` | 1–6 | 0 | Number of candidate moves. |
| 13 | `CLASS` | `ForecastClass` | – | How certain the move is. |
| 14 | `PROB` | 0–10000 | 0 | Chance of this candidate; 10000 if it is the only one. Each is rounded on its own, so the sum can be 9999 or 10001. |
| 15 | `MOVE_ORD` | ≥0 | −1 | Position in the monster's full list of states; condition and random states count too. −1 also for a special move outside the list, such as being stunned. |
| 16 | `SHOWN_ORD` | ≥0 | −1 | Position of the move shown now. |

`ForecastFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `HAS_TIP` | As in INTENTS. |
| 1 | 2 | `NO_INTENTS` | The move has no intents, or is unknown. |
| 2 | 4 | `SAME_AS_SHOWN` | Same move as the one shown now. |

`ForecastClass`:

| Value | Name | Meaning |
|---|---|---|
| 0 | `FIXED` | One candidate, reached directly. |
| 1 | `CONDITIONAL` | One candidate, reached through a condition or a random choice with only one possible result. |
| 2 | `RANDOM` | More than one candidate. |
| 3 | `UNKNOWN` | Cannot be told. |

### 19 ROUTE

One row per `REACHABLE` map node: what lies ahead if you go there. Paths follow MAP_EDGES; nodes without a way on lead to the boss, the boss to the second boss. Fights are nodes with a monster or elite symbol; "?" nodes are not counted.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of MAP_NODES | – | The node. |
| 1 | `ROWS_TO_BOSS` | ≥0 | – | Fewest steps from the node to the boss (for a second boss node: to itself). |
| 2 | `REST_DIST` | ≥0 | −1 | Fewest steps to a rest site; 0 if the node is one. |
| 3 | `SHOP_DIST` | ≥0 | −1 | Fewest steps to a shop; 0 if the node is one. |
| 4 | `ELITES_TO_REST` | ≥0 | −1 | Fewest elites on the way to a rest site, own node included. |
| 5 | `FIGHTS_TO_REST` | ≥0 | −1 | Fewest fights on the way to a rest site, own node included. |
| 6 | `ELITES_TO_BOSS` | ≥0 | – | Fewest elites on the way to the boss, own node included. |
| 7 | `FIGHTS_TO_BOSS` | ≥0 | – | Fewest fights on the way to the boss, own node included, boss excluded. |
| 8 | `N_REST` | ≥0 | 0 | Different rest sites that can still be reached, own node included. |
| 9 | `N_SHOP` | ≥0 | 0 | Same for shops. |
| 10 | `N_ELITE` | ≥0 | 0 | Same for elites. |
| 11 | `N_UNKNOWN` | ≥0 | 0 | Same for "?" nodes. |

### 20 STRUCT_REF

Facts that the game writes only in text or stores inside an object.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 4, 6, 12 | – | Table of the owner. |
| 1 | `OWNER_ROW` | row | – | Row of the owner. |
| 2 | `ROLE` | `StructRefRole` | – | What is stated. |
| 3 | `VOCAB_ID` | id, category by role | – | The object. |
| 4 | `UPGRADE_LEVEL` | ≥0 | 0 | Upgrade level, for cards. |
| 5 | `ENCHANT_ID` | id (`enchantment`) | 0 | Enchantment, for cards. |
| 6 | `COUNT` | ≥1 | – | Number of equal objects. |

`StructRefRole`:

| Value | Name | Meaning |
|---|---|---|
| 1 | `OPTION_CARD_TYPE` | Card type an option of the event `THE_FUTURE_OF_POTIONS` rewards, id (`enum:CardType`). |
| 2 | `OPTION_CHARACTER` | Character of an offered `SEA_GLASS`, id (`character`). |
| 3 | `RELIC_CHARACTER` | Character of a `SEA_GLASS` in RELICS, id (`character`). |
| 4 | `POWER_CARD` | Card held by `SWIPE_POWER` or `NIGHTMARE_POWER`, id (`card`). |
| 5 | `RELIC_STORED_CARD` | Card stored in `PAELS_TOOTH`, id (`card`). |
| 6 | `EVENT_LOSE_RELIC` | Relic the event option takes, id (`relic`). Events `RELIC_TRADER`, `WUPPY_IN_TROUBLE`, `TEA_MASTER`, `THERMAE_NONUPEIPE`, `RANWID_THE_ELDER`. |
| 7 | `EVENT_GAIN_RELIC` | Relic the event option gives, id (`relic`); same events. |

### 21 PUB_RUN

One row about the run, for the calculated seat. The five chances add up to 10000.

The chances of a "?" node: monster, elite, treasure and shop take their current odds in this order, the event gets what remains. Types that are excluded (for example a shop when every reachable "?" node leads only to shops) get 0 and their share goes to the event, or if that is excluded to the first allowed type. Profiles that never finished a run have fixed results for their first three "?" nodes: event, event, monster. Rounding keeps the sum (largest remainder).

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `REMOVALS_USED` | ≥0 | 0 | Cards removed in shops so far. |
| 1 | `NEXT_REMOVAL_PRICE` | gold | – | Price of the next removal with all modifiers. |
| 2 | `ACT_NORMAL_VISITED` | ≥0 | 0 | Normal combats entered in this act. |
| 3 | `ACT_ELITE_VISITED` | ≥0 | 0 | Elite combats entered in this act. |
| 4 | `ACT_WEAK_POOL_LEN` | ≥0 | – | How many normal combats of this act come from the easy group. |
| 5 | `LAST_NORMAL_ENCOUNTER` | id (`encounter`) | 0 | Last normal encounter in this act. |
| 6 | `LAST_ELITE_ENCOUNTER` | id (`encounter`) | 0 | Last elite encounter in this act. |
| 7 | `UNK_PROB_MONSTER` | 0–10000 | – | Chance that the next "?" node is a monster. |
| 8 | `UNK_PROB_ELITE` | 0–10000 | – | ... an elite. |
| 9 | `UNK_PROB_TREASURE` | 0–10000 | – | ... a treasure. |
| 10 | `UNK_PROB_SHOP` | 0–10000 | – | ... a shop. |
| 11 | `UNK_PROB_EVENT` | 0–10000 | – | ... an event. |

### 22 PUB_CARD_META

Cards remembered by a relic or power.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 4, 6 | – | POWERS or RELICS. |
| 1 | `OWNER_ROW` | row | – | Row of the owner. |
| 2 | `ROLE` | `PubCardMetaRole` | – | Which memory. |
| 3 | `CARD_ID` | id (`card`) | – | The card. |
| 4 | `UPGRADE_LEVEL` | ≥0 | 0 | Upgrade level. |
| 5 | `ENCHANT_ID` | id (`enchantment`) | 0 | Enchantment. |
| 6 | `ENCHANT_AMOUNT` | ≥0 | −1 | Its number. |
| 7 | `ENERGY_COST` | ≥0 | −1 | Cost with the card's own modifiers only; −1 for X, no cost or role 4. |
| 8 | `BASE_DAMAGE` | ≥0 | −1 | Base damage; −1 if none or role 4. |
| 9 | `BASE_BLOCK` | ≥0 | −1 | Base block; −1 if none or role 4. |
| 10 | `REPLAY_COUNT` | ≥0 | 0 | Extra plays built into the card. |
| 11 | `FLAGS` | `PubCardMetaFlag` | 0 | Flags. |
| 12 | `COUNT` | ≥1 | – | Number of equal cards. |

`PubCardMetaRole`:

| Value | Name | Meaning |
|---|---|---|
| 1 | `HISTORY_COURSE_ATTACK` | Relic `HISTORY_COURSE`: last attack finished this turn (not a duplicate). |
| 2 | `POWER_STOLEN_CARD` | `SWIPE_POWER`: the stolen card. |
| 3 | `POWER_NIGHTMARE_CARD` | `NIGHTMARE_POWER`: the chosen card. |
| 4 | `RELIC_STORED_CARD` | `PAELS_TOOTH`: a stored card. |

`PubCardMetaFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `COSTS_X` | Costs X energy. |
| 1 | 2 | `STAR_X` | Costs X stars. |
| 2 | 4 | `ENCHANT_SHOW_AMOUNT` | The enchantment shows its number. |
| 3 | 8 | `IS_AUTO_PLAY` | That attack was played automatically. |
| 4 | 16 | `HAS_EXHAUST` | The card exhausts. |

### 23 PUB_FOE_PASSIVE

One row per living enemy: damage it will take without further cards. Relic and arrow values belong to the acting seat, or to seat 0 if several seats act (also in per-seat frames, except that the block tested for `PARRYING_SHIELD` is that of the calculated seat). Damage is 0 if the enemy cannot be hit now.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The enemy. |
| 1 | `END_TURN_PASSIVE_DMG` | ≥0 | 0 | Damage at the end of this player turn from `STONE_CALENDAR`, `SCREAMING_FLAGON` (empty hand), `THE_BOMB_POWER` with 1 turn left, and, only if exactly one enemy can be hit, `OBSIDIAN_VICE` (per card in hand) and `PARRYING_SHIELD` (if block plus end-of-turn block reaches its threshold). |
| 2 | `NEXT_TURN_START_DMG` | ≥0 | 0 | Damage at the start of the next player turn from `MERCURY_HOURGLASS`, `MR_STRUGGLES`, `ROLLING_BOULDER_POWER`, `GOD_BYRD_POWER`. |
| 3 | `STUCK_ARROWS` | ≥0 | 0 | Arrows of that player stuck in the enemy (`IMPALED_POWER`). This is the number of arrows, not the `AMOUNT` of `IMPALED_POWER`. |
| 4 | `FLAGS` | `PubFoePassiveFlag` | 0 | Flags. |

`PubFoePassiveFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `END_TURN_CAN_KILL` | `END_TURN_PASSIVE_DMG` ≥ HP + block and the enemy is not guarded (see FOE). |
| 1 | 2 | `NEXT_TURN_CAN_KILL` | Same for `NEXT_TURN_START_DMG`. |
| 2 | 4 | `HAS_RANDOM_END_TURN_PASSIVE` | There is end-of-turn damage to a random enemy that was not counted because several can be hit. |
| 3 | 8 | `DIES_BEFORE_ENEMY_ACTS_NOW` | Without playing a card, it dies before it acts (poison, orbs, end-of-turn damage). |
| 4 | 16 | `DIES_AFTER_ENEMY_ACTS_NOW` | Without playing a card, it dies of doom after acting (doom ≥ HP after poison, no heal intent). |
| 5 | 32 | `KILL_BEFORE_ENEMY_ACTS_REACHABLE` | The hand can make it die before it acts. |
| 6 | 64 | `KILL_AFTER_ENEMY_ACTS_ONLY_REACHABLE` | It can be made to die only after acting, through doom. |

### 24 PUB_CARD_ROW_EXTRA

Extra facts about a CARDS row. A grouped row can have several entries.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_CARD_ROW` | row of CARDS | – | The card. |
| 1 | `RETURNS_NEXT_TURN_COUNT` | ≥0 | 0 | Copies that come back to the hand next turn: `BOLAS`, `BOUNCE`, `THRUMMING_HATCHET` played this turn and not in hand. |
| 2 | `MAD_SCIENCE_CARD_TYPE` | raw number | 0 | Chosen type of `MAD_SCIENCE`: the game's own number, passed on unchanged. |
| 3 | `MAD_SCIENCE_RIDER` | raw number | 0 | Its chosen extra effect: the game's own number, passed on unchanged. Take it from your own copy of the game. |
| 4 | `VARIANT_COUNT` | ≥1 | 0 | Copies in the row with this type and effect. |
| 5 | `FLAGS` | `PubCardRowExtraFlag` | 0 | Flags. |

`PubCardRowExtraFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `IS_MAD_SCIENCE` | The entry describes `MAD_SCIENCE`. |
| 1 | 2 | `HAS_RETURNS_NEXT_TURN` | The entry describes returning cards. |

### 25 PUB_MAP_NODE_ODDS

Only when `KIND` is `MAP`: one row per reachable "?" node, with the chances explained under PUB_RUN, for this node.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_MAP_NODE_ROW` | row of MAP_NODES | – | The node. |
| 1 | `PROB_MONSTER` | 0–10000 | – | Chance of a monster. |
| 2 | `PROB_ELITE` | 0–10000 | – | Chance of an elite. |
| 3 | `PROB_TREASURE` | 0–10000 | – | Chance of a treasure. |
| 4 | `PROB_SHOP` | 0–10000 | – | Chance of a shop. |
| 5 | `PROB_EVENT` | 0–10000 | – | Chance of an event. |
| 6 | `FLAGS` | `PubMapNodeOddsFlag` | 0 | Flags. |

`PubMapNodeOddsFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `BLACKLIST_SHOP` | A shop is excluded. |
| 1 | 2 | `BLACKLIST_MONSTER` | A monster is excluded. |
| 2 | 4 | `BLACKLIST_ELITE` | An elite is excluded. |
| 3 | 8 | `BLACKLIST_TREASURE` | A treasure is excluded. |
| 4 | 16 | `WINGED_REACHABLE` | Reachable only by flying: no path leads from the current node to it. |

### 26 PUB_PARENT_MENU

What remains on the screen behind the current one. Only outside combat and when `KIND` is `CARD_REWARD`, `CARD_SELECT`, `CONFIRM` or `BUNDLE`: untaken rewards, unsold shop goods, options of the rest site.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `PARENT_KIND` | `Kind` | – | `REWARD`, `SHOP` or `REST`. |
| 1 | `ITEM_KIND` | `PubParentMenuItemKind` | – | Type of the item. |
| 2 | `VOCAB_CAT` | `PubParentMenuVocabCat` | 0 | Category of `VOCAB_ID`. |
| 3 | `VOCAB_ID` | id in that category | 0 | The item; 0 for gold, card packs and removal. |
| 4 | `PRICE` | gold | −1 | Shop price. |
| 5 | `AMOUNT` | ≥0 | −1 | Gold amount; for a shop card its upgrade level. |
| 6 | `FLAGS` | `PubParentMenuFlag` | – | Flags. |
| 7 | `SLOT_POS` | 0–63 | – | Position on that screen. |

`PubParentMenuItemKind`: 1 `REWARD_RELIC`, 2 `REWARD_CARD_PACK`, 3 `REWARD_POTION`, 4 `REWARD_GOLD`, 5 `SHOP_CARD`, 6 `SHOP_RELIC`, 7 `SHOP_POTION`, 8 `SHOP_REMOVAL`, 9 `REST_OPTION`.

`PubParentMenuVocabCat`: 0 `NONE`, 1 `CARD`, 2 `RELIC`, 3 `POTION`, 4 `REST_OPTION`.

`PubParentMenuFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `AFFORDABLE` | The seat has enough gold. |
| 1 | 2 | `ON_SALE` | Reduced price. |
| 2 | 4 | `ENABLED` | Can be taken now (potion: a slot is free; rest option: not disabled). |
| 3 | 8 | `PENDING` | Still there; always set. |

## Calculated tables

These tables (17, 18 and 27–31) are filled only in combat. They answer "what can this hand still do this turn" by a search. The network relies on them heavily.

### Common rules

**Which cards.** Hand cards with `CAN_PLAY`. Cards that would only be drawn later, and energy or strength gained by cards on the way, are not considered (exceptions: the orb and summon searches below). Card values are the shown numbers in VARS, for damage those for the target in question.

**Search.** Every card has a cost in energy and stars. Cards without cost or limit are always taken. Of the others at most 12 are kept, those with the largest value (ties: lower `POS`); then every subset is tried and the best one that respects all limits is taken. If more than 12 were available, `CAPPED` is set and the result can be too low. The limits are:

- current energy, stars and available arrows, with cards that are free by a power counted as free;
- cards still allowed this turn: `RINGING_POWER`, `SLOTH_POWER`, `ENCORE_POWER`, `VELVET_CHOKER` (6), `NORMALITY` (3); skills under `SMOGGY_POWER`;
- one bound card under `CHAINS_OF_BINDING_POWER`;
- at most one energy-X and one star-X card; X is the energy or stars left over, plus 2 with `CHEMICAL_X`, and `HEAVENLY_DRILL` doubles it from its threshold on;
- a set that kills the player through its own HP cost is not allowed.

**Extra plays.** A value counts 1 + `REPLAY_COUNT` times. Extra plays by powers are given to the cards that gain most. Bonuses that apply to one card only count once. Special rules of individual cards are listed at the reset flags; for those cards apply the card's own game rule.

**End of the turn, in this order.**

1. End-of-turn block: `PLATING_POWER`, passive value of frost orbs (front orb twice with `GOLD_PLATED_CABLES`), `ORICHALCUM` and `FAKE_ORICHALCUM` if block is 0, `CLOAK_CLASP` per card in hand, `RIPPLE_BASIN` if no attack was played; all doubled per stack of `SHADOWMELD_POWER`; then block of frost orbs evoked by `CONSUMING_SHADOW_POWER`.
2. Cards in hand with an end-of-turn effect.
3. The player's own `DOOM_POWER`: if the remaining HP is not above it, the player dies.
4. Other end-of-turn debuffs.
5. Enemies that do not die first attack in intent order.

**One hit on the player.** `INTANGIBLE_POWER` limits it to 1. The pet of `WUPPYS_LOYALTY_POWER` takes attack damage first. Then block. Then Osty with `DIE_FOR_YOU_POWER` takes attack damage up to its HP. `TUNGSTEN_ROD` takes off 1. `BEATING_REMNANT` limits the loss of the turn. `BUFFER_POWER` cancels the hit. With `THE_GAMBIT_POWER` any attack damage that gets through kills. `THORNS_POWER`, `REFLECT_POWER` and `FLAME_BARRIER_POWER` can kill the attacker, and its remaining hits do not happen. Enemies with `EXPLOSIVE_POWER` deal their damage when they die. `EXTRA_TURN_POWER` skips the enemy turn.

**Death by `SANDPIT_POWER`.** With 1 left and the enemy turn not skipped, the whole HP counts as lost. Only a `SANDPIT_POWER` aimed at the calculated seat counts (an enemy can have one for each player; `VISIBLE_MASK` in POWERS names the seat).

### 17 TURN

One row per calculated seat: the player's own balance for this turn.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The player: `CREATURE_ROW` of the seat. |
| 1 | `HP` | ≥0 | – | Current HP. |
| 2 | `BLOCK` | ≥0 | 0 | Current block. |
| 3 | `INCOMING` | ≥0 | 0 | Sum of damage × hits shown by the living enemies that will not die before acting, plus explosions of those that will. Nothing subtracted. |
| 4 | `END_BLOCK` | ≥0 | 0 | End-of-turn block if no more cards are played; 0 during the enemy turn. |
| 5 | `END_DMG` | ≥0 | 0 | End-of-turn damage that block can stop: cards in hand, `CONSTRICT_POWER`, `MAGIC_BOMB_POWER` (if its applier lives), `INSATIABLE_DOMINION_POWER`, `DISINTEGRATION_POWER`, explosions of enemies killed by orbs. |
| 6 | `END_LOSS` | ≥0 | 0 | End-of-turn HP loss that block cannot stop: cards in hand, `REGRET` (hand size), `DEMISE_POWER`. |
| 7 | `HP_LOSS_NOW` | ≥0 | 0 | HP lost if the turn ended now, by the rules above. Not cut at the current HP, so it can be larger. Death by `DOOM_POWER` or `SANDPIT_POWER` counts as exactly the current HP. |
| 8 | `BLOCK_REACHABLE` | ≥0 | 0 | Most additional block from playing hand cards (no X cards, no cards aimed at allies), including what the orb search can add. |
| 9 | `HP_LOSS_MIN` | ≥0 | 0 | Smallest HP loss found: `HP_LOSS_NOW`, or the same turn with `BLOCK_REACHABLE` added (`CLOAK_CLASP` and `RIPPLE_BASIN` adjusted for the played cards), or the best result of the orb and summon searches. If played cards themselves change the damage (tainted skills, `ENRAGE_POWER`, HP costs, hand damage), the subsets are compared by loss, not by block. Attacks that kill enemies first are not considered. For `SANDPIT_POWER`: the full HP, unless all its owners can be killed or `FRANTIC_ESCAPE` can be played. |
| 10 | `FLAGS` | `TurnFlag` | 0 | Flags. |

`TurnFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `LETHAL_NOW` | `HP_LOSS_NOW` ≥ HP. |
| 1 | 2 | `LETHAL_UNAVOIDABLE` | `HP_LOSS_MIN` ≥ HP. |
| 2 | 4 | `UNKNOWN_INCOMING` | An enemy hides its intent; its damage is not included. |
| 3 | 8 | `REDUCED` | Something besides block lowers the loss: a living pet, `BUFFER_POWER`, `INTANGIBLE_POWER`, `TUNGSTEN_ROD` or `BEATING_REMNANT`. |
| 4 | 16 | `CAPPED` | The block search left out cards (more than 12). |
| 5 | 32 | `YAH_POWER_ARMED` | Always 0 with these reset flags. |

### 18 FOE

One row per living enemy, seen from the calculated seat. Each enemy is treated on its own: the whole hand is aimed at it.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The enemy. |
| 1 | `TO_KILL` | ≥0 | −1 | HP + block; −1 if its HP is hidden. |
| 2 | `DMG_REACHABLE` | ≥0 | 0 | Most damage to this enemy this turn, before its block: hand cards that hit it (random-target cards only if it is the only one that can be hit) plus certain end-of-turn damage from orbs, relics and powers. Limited by `HARDENED_SHELL_POWER`, `INTANGIBLE_POWER` and `SLIPPERY_POWER`. 0 if it cannot be hit. |
| 3 | `INCOMING_FROM` | ≥0 | 0 | Its shown damage × hits against the calculated seat, plus its explosion if it dies at the start of its turn, after its attack or by doom. 0 if it dies before it acts (without explosion) or the enemy turn is skipped. The sum over all enemies is `INCOMING` in TURN. |
| 4 | `FLAGS` | `FoeFlag` | 0 | Flags. |

`FoeFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `KILL` | It can be killed this turn: by damage, by poison at the start of its turn, by doom at the end of its turn (not with a heal intent), or by `JUDGEMENT`. Not set for guarded enemies unless the guard is simulated exactly and it really dies. |
| 1 | 2 | `GUARDED` | It has something that makes plain damage misleading: `HARDENED_SHELL_POWER`, `SLIPPERY_POWER`, `BUFFER_POWER`, `INTANGIBLE_POWER`, `HARD_TO_KILL_POWER`, `CURL_UP_POWER`, `ADAPTABLE_POWER`, `ILLUSION_POWER`, `STEAM_ERUPTION_POWER`, `SKITTISH_POWER` not yet triggered, `REATTACH_POWER` with two or more alive. |
| 2 | 4 | `HP_HIDDEN` | Its HP is hidden. |
| 3 | 8 | `CAPPED` | The damage search left out cards (more than 12). |
| 4 | 16 | `UNHITTABLE` | It cannot be hit now. |

### 27 POT_CALC

One row per owned potion of every seat. The columns that need the full search (`HP_LOSS_MIN_WITH_POT`, `FOE_KILLS_WITH_POT` and the flags built on them) are complete only for the potions of the calculated seat. For other seats `HP_LOSS_MIN_WITH_POT` is 0, `FOE_KILLS_WITH_POT` counts at most direct kills, and `SAVES_LETHAL` and `REDUCES_HP_LOSS` are not set.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_POTION_ROW` | row of POTIONS | – | The potion. |
| 1 | `BEST_TARGET_ROW` | row of CREATURES | −1 | Best target, first by: wins the combat, kills an attacker, kills, makes a kill possible, most damage. |
| 2 | `DMG_SINGLE` | ≥0 | 0 | Damage to the best target, including the part taken by block and beyond its HP. |
| 3 | `DMG_AOE` | ≥0 | 0 | Sum over all enemies hit; equals `DMG_SINGLE` for one target. |
| 4 | `BLOCK_GAIN` | ≥0 | 0 | Block gained this turn after modifiers. |
| 5 | `HEAL_GAIN` | ≥0 | 0 | HP healed. |
| 6 | `ENERGY_GAIN` | ≥0 | 0 | Energy gained. |
| 7 | `DRAW_GAIN` | ≥0 | 0 | Cards really drawn: limited by free hand space and by the cards in draw and discard pile; 0 with `NO_DRAW_POWER`. |
| 8 | `VULN_AMT` | ≥0 | 0 | Vulnerable applied to the best target; 0 if `ARTIFACT_POWER` stops it. |
| 9 | `WEAK_AMT` | ≥0 | 0 | Weak, same rule. |
| 10 | `STR_GAIN` | ≥0 | 0 | Strength gained, including `REPTILE_TRINKET`. |
| 11 | `DEX_GAIN` | ≥0 | 0 | Dexterity gained, including `BELT_BUCKLE` when the last potion is used. |
| 12 | `POISON_AMT` | ≥0 | 0 | Poison, same rule as `VULN_AMT`. |
| 13 | `AUX_AMT` | ≥0 | 0 | Main number of a potion whose effect fits no other column, see below. |
| 14 | `HP_LOSS_MIN_WITH_POT` | ≥0 | 0 | `HP_LOSS_MIN` if the potion is used first. |
| 15 | `FOE_KILLS_WITH_POT` | ≥0 | 0 | Enemies that can each be killed before they act if the potion is used; all living ones if it wins the combat. |
| 16 | `FLAGS` | `PotCalcFlag` | 0 | Flags. |

`HP_LOSS_MIN_WITH_POT` starts from `HP_LOSS_MIN` and simulates the enemy turn again with the potion's block and protections (intangible, buffer, thorns, Osty HP), with killed enemies removed, weak attackers at ×0.75, shrunk ones at ×0.70, or no enemy turn for `AMBERGRIS`. More energy or dexterity counts as the extra block the hand gets from it. The orb and summon searches are not repeated, so it can differ slightly from `HP_LOSS_MIN` for a potion without effect on defence.

`AUX_AMT` holds: cards that fit into the hand (`CUNNING_POTION`, `POT_OF_GHOULS`, `CRYSTALLINE_EUPHORIA`, `COSMIC_CONCOCTION`), cards played (`DISTILLED_CHAOS`), upgradable hand cards (`BLESSING_OF_THE_FORGE`), next turn's block (`SHIP_IN_A_BOTTLE`), 1 for `DUPLICATOR` and `SOLDIERS_STEW`, and for the other potions with a power or resource effect the amount of that power or resource.

`PotCalcFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `USABLE` | Can be used now or later this turn: `USABLE` in POTIONS, or a combat potion that is not automatic and not queued. |
| 1 | 2 | `DIRECT_KILL` | The potion alone kills an enemy (poison at the start of its turn, doom if ≥ HP). |
| 2 | 4 | `LETHAL_ENABLING` | Potion plus hand kill an enemy that the hand alone does not. |
| 3 | 8 | `KILLS_ATTACKER` | The killed enemy was going to attack this player. |
| 4 | 16 | `SAVES_LETHAL` | `HP_LOSS_MIN` ≥ HP, but with the potion the player survives. |
| 5 | 32 | `REDUCES_HP_LOSS` | The loss becomes smaller, or the potion heals while a loss is expected. |
| 6 | 64 | `BLOCKED_BY_ARTIFACT` | `ARTIFACT_POWER` stops its debuff on every enemy that can be hit. |
| 7 | 128 | `SELF_DAMAGING` | Also damages the player (`FOUL_POTION`). |
| 8 | 256 | `HAS_RANDOM_OR_CHOICE` | Its effect contains chance or a further choice. |
| 9 | 512 | `DETERMINISTIC_EXACT` | The columns describe its effect exactly. |
| 10 | 1024 | `GRANTS_INTANGIBLE` | Gives intangible. |
| 11 | 2048 | `GRANTS_BUFFER` | Gives buffer. |
| 12 | 4096 | `GRANTS_EXTRA_TURN` | Skips the enemy turn (`AMBERGRIS`). |
| 13 | 8192 | `GRANTS_UTILITY_BUFF` | Gives another useful power. |
| 14 | 16384 | `IS_AUTOMATIC` | Works by itself and cannot be used (`FAIRY_IN_A_BOTTLE`). |
| 15 | 32768 | `KILLS_ALL_FOES` | Kills every enemy that must die to win (minions do not count if others exist), and none of them comes back. |

### 28 CARD_X_CALC

One row per hand card of any seat that costs X energy or X stars, playable or not. It describes playing the card now with everything the owner has. It is the same in all frames of a message.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_CARD_ROW` | row of CARDS | – | The card. |
| 1 | `COST_SENTINEL` | `CardXSentinel` | – | −2 for energy, −3 for stars. |
| 2 | `RAW_RESOURCE` | ≥0 | 0 | Energy or stars the owner has. |
| 3 | `EFFECTIVE_X` | ≥0 | 0 | That number plus 2 with `CHEMICAL_X`, plus 1 for upgraded `MALAISE`, `CASCADE`, `TEMPEST`, `MULTI_CAST`. |
| 4 | `EFFECTIVE_HITS` | ≥0 | 0 | `EFFECTIVE_X` (doubled for `HEAVENLY_DRILL` from its threshold on) × (1 + `REPLAY_COUNT`). |
| 5 | `BEST_FOE_ROW` | row of CREATURES | −1 | Enemy it kills, otherwise the one it damages most; −1 if the card has no damage, X is 0 or nothing can be hit. |
| 6 | `TOTAL_DMG_BEST_FOE` | ≥0 | 0 | Block removed plus HP lost by that enemy, limits of the enemy applied to each hit. |
| 7 | `FLAGS` | `CardXCalcFlag` | – | Flags. |

`CardXSentinel`: −2 `ENERGY_X`, −3 `STAR_X`.

`CardXCalcFlag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `IS_ENERGY_X` | Costs X energy. |
| 1 | 2 | `IS_STAR_X` | Costs X stars. |
| 2 | 4 | `IS_ZERO_EFFECT_X` | `EFFECTIVE_X` is 0; playing it does nothing for X. |
| 3 | 8 | `IS_ZERO_EFFECT_RETAIN_OR_EXHAUST` | X is 0 and the card retains or exhausts, so playing it wastes it. |
| 4 | 16 | `HAS_CHEMICAL_X` | The owner has `CHEMICAL_X`. |
| 5 | 32 | `HAS_PLUS_ONE_UPGRADE` | Its upgrade adds 1 to X. |
| 6 | 64 | `IS_RETAIN` | The card is retained (keyword, or only this turn). |
| 7 | 128 | `IS_EXHAUST` | The card exhausts (keyword, or only at its next play). |
| 8 | 256 | `IS_HEAVENLY_DRILL_DOUBLED` | The doubling of `HEAVENLY_DRILL` applies. |
| 9 | 512 | `CAN_KILL_BEST_FOE` | It kills the best target, which is not guarded and does not come back. |
| 10 | 1024 | `IS_PLAYABLE` | Same as `CAN_PLAY`. |

### 29 FOE_CALC5

One row per living enemy, seen from the calculated seat: hit limits, explosions and countdowns.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The enemy. |
| 1 | `SLIPPERY_AMT` | ≥0 | 0 | Stacks of `SLIPPERY_POWER`; each limits one hit to 1 HP. |
| 2 | `MAX_HITS_REACHABLE` | ≥0 | 0 | Most hits on it this turn from hand and end of turn. Searched exactly with slippery, otherwise added up in hand order within the limits. |
| 3 | `HP_DMG_REACHABLE` | ≥0 | 0 | Most HP it can lose this turn, after its block and slippery. Not limited to its HP. |
| 4 | `POST_SLIP_POISON_DMG` | ≥0 | 0 | Poison damage at the start of its turn, limited by the slippery stacks that remain. |
| 5 | `EXPLOSIVE_DMG` | ≥0 | 0 | Damage it deals when it dies (`EXPLOSIVE_POWER`). |
| 6 | `EXPLOSIVE_SELF_LOSS_NOW` | ≥0 | 0 | HP the player loses if it is killed now, with current block. |
| 7 | `EXPLOSIVE_SELF_LOSS_MIN` | ≥0 | 0 | Same with block + `BLOCK_REACHABLE`. |
| 8 | `DEATH_BLOW_DMG` | ≥0 | 0 | Damage × hits of its death-blow intents. 0 if it dies before it acts. |
| 9 | `COUNTDOWN_TURNS` | ≥1 | 0 | Turns until disaster: 1 for a death blow, for a magic bomb that killing it cancels, or for `SANDPIT_POWER` with 1 left; otherwise the sandpit amount. Only a `SANDPIT_POWER` aimed at the calculated seat counts (an enemy can have one for each player; `VISIBLE_MASK` in POWERS names the seat). |
| 10 | `FLAGS` | `FoeCalc5Flag` | 0 | Flags. |

`FoeCalc5Flag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `HAS_SLIPPERY` | Has `SLIPPERY_POWER`. |
| 1 | 2 | `CAN_STRIP_ALL_SLIPPERY` | `MAX_HITS_REACHABLE` ≥ `SLIPPERY_AMT`. |
| 2 | 4 | `HAS_EXPLOSIVE` | Has `EXPLOSIVE_POWER`. |
| 3 | 8 | `DIRECT_KILL_LETHAL_NOW` | `EXPLOSIVE_SELF_LOSS_NOW` ≥ player HP. |
| 4 | 16 | `DIRECT_KILL_LETHAL_EVEN_MAX_BLOCK` | `EXPLOSIVE_SELF_LOSS_MIN` ≥ player HP. |
| 5 | 32 | `DIRECT_KILL_DEALS_HP_LOSS` | `EXPLOSIVE_SELF_LOSS_NOW` > 0. |
| 6 | 64 | `IS_DEATH_BLOW_INTENT` | Shows a death blow. Not set if it dies before it acts. |
| 7 | 128 | `HAS_STEAM_ERUPTION` | Has `STEAM_ERUPTION_POWER`. |
| 8 | 256 | `IS_SANDPIT_LETHAL_NEXT_TURN` | `SANDPIT_POWER` has 1 left and the enemy turn is not skipped. Aimed at the calculated seat. |
| 9 | 512 | `CANCELS_MAGIC_BOMB_ON_KILL` | It applied the `MAGIC_BOMB_POWER` on the player; killing it removes the bomb. |
| 10 | 1024 | `EXPLOSIVE_KILLS_PLAYER_ON_TURN_END` | It will die without further cards (orbs, poison, doom), and its explosion then kills the player even with end-of-turn block. |

### 30 FOE_CALC6

One row per living enemy, seen from the calculated seat: phases, stun thresholds, doom, back attacks.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The enemy. |
| 1 | `PHASE_KNOCKOUT_DMG` | ≥0 | 0 | Most HP damage this turn after its block and after `HARDENED_SHELL_POWER`, `SLIPPERY_POWER`, `INTANGIBLE_POWER` and the block of `SKITTISH_POWER`. Not limited to its HP. |
| 2 | `DMG_TO_KNOCKOUT_GAP` | ≥0 | −1 | 0 = it can be brought to 0 HP this turn. Otherwise HP + block + amount of a `SKITTISH_POWER` not yet triggered − poison at the start of its turn (only in the player turn) − the larger of `DMG_REACHABLE` and `ORB_EVOKE_DMG_TO_FOE`, at least 1. Never 0 through damage with `BUFFER_POWER`, `HARD_TO_KILL_POWER` or `CURL_UP_POWER`. −1 if its HP is hidden, or if the hardened shell lets nothing more through and poison does not suffice. |
| 3 | `STUN_THRESHOLD_HP` | ≥1 | 0 | HP at which it is stunned (amount of `PLOW_POWER` or `SHRIEK_POWER`). |
| 4 | `HP_DMG_TO_STUN` | ≥1 | 0 | HP damage needed to get there; 1 if already at or below it. |
| 5 | `STUN_DMG_DEFICIT` | ≥0 | 0 | 0 if the threshold can be reached or there is none; otherwise `HP_DMG_TO_STUN` − `PHASE_KNOCKOUT_DMG` − poison at the start of its turn, at least 1 (also at least 1 if it cannot be hit or has `BUFFER_POWER`, `HARD_TO_KILL_POWER` or `CURL_UP_POWER`). |
| 6 | `PLAYABLE_DOOM_AFTER_ARTIFACT` | ≥0 | 0 | Most doom the hand can add after `ARTIFACT_POWER` took its share; see below. |
| 7 | `DOOM_GAP_AFTER_HAND` | ≥0 | −1 | HP minus doom, at least 0, for the best set of doom cards. Of the hand's damage only that of `BLIGHT_STRIKE` is subtracted. −1 if there is no doom and no playable doom card, or its HP is hidden. |
| 8 | `ARTIFACT_AMT` | ≥0 | 0 | Stacks of `ARTIFACT_POWER`. |
| 9 | `ORB_EVOKE_DMG_TO_FOE` | ≥0 | 0 | Most orb damage to it over the orb sequences (see TURN_CALC6), before block. |
| 10 | `BACKSTAB_INCOMING_NOW` | ≥0 | 0 | Same as `INCOMING_FROM`. |
| 11 | `BACKSTAB_INCOMING_FLIPPED` | ≥0 | 0 | The same damage if the player faced the other way (×1.5 from behind); equal to the previous column without `SURROUNDED_POWER`. |
| 12 | `PARTNER_ENRAGE_STR` | ≥0 | 0 | Strength another living enemy gains when this one dies: the largest variable `StrengthPower` (in VARS) of `CRAB_RAGE_POWER` on the other living enemies. |
| 13 | `FLAGS` | `FoeCalc6Flag` | 0 | Flags. |

Doom search: at most 8 cards out of `END_OF_DAYS`, `DEATHBRINGER`, `NEGATIVE_PULSE`, `SCOURGE`, `NO_ESCAPE`, `BLIGHT_STRIKE`, `OBLIVION` and cards whose debuff uses up artifact; all affordable subsets; played in the order: artifact removers, `OBLIVION`, other doom from small to large, `NO_ESCAPE`, `END_OF_DAYS`.

`FoeCalc6Flag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `CAN_KNOCKOUT_PHASE` | It can be brought to 0 HP this turn (it may come back). |
| 1 | 2 | `WOULD_REVIVE_OR_PHASE` | At 0 HP it does not simply die: `ADAPTABLE_POWER`, `ILLUSION_POWER`, `STEAM_ERUPTION_POWER` (only if its HP is visible), or `REATTACH_POWER` with two or more alive. |
| 2 | 4 | `KNOCKOUT_CANCELS_ATTACK` | Bringing it to 0 HP would cancel its attack this turn, whether or not the hand can do it. Set for every enemy with visible HP, except one with `ILLUSION_POWER` alone. |
| 3 | 8 | `IS_INVULNERABLE` | Its HP is hidden. |
| 4 | 16 | `HARDENED_SHELL_CAPPED` | `HARDENED_SHELL_POWER` lets no more damage through this turn. |
| 5 | 32 | `HAS_PAINFUL_STABS` | Has `PAINFUL_STABS_POWER`. |
| 6 | 64 | `HAS_NEMESIS` | Has `NEMESIS_POWER`. |
| 7 | 128 | `NEMESIS_NEXT_TURN_INTANGIBLE` | Has nemesis and is not intangible now, so it will be next turn. |
| 8 | 256 | `HAS_STUN_THRESHOLD` | `STUN_THRESHOLD_HP` > 0. |
| 9 | 512 | `CAN_TRIGGER_STUN_THIS_TURN` | The threshold can be reached this turn. |
| 10 | 1024 | `STUN_REMOVES_STRENGTH` | The threshold comes from `PLOW_POWER`, whose stun also removes strength. |
| 11 | 2048 | `DOOM_LETHAL_WITH_HAND` | Doom after the doom cards is at least its HP (after the damage of `BLIGHT_STRIKE` only), and it can die. Without `END_OF_DAYS` not set if it has a heal intent. |
| 12 | 4096 | `DOOM_LETHAL_BEFORE_ACT_WITH_HAND` | The same with `END_OF_DAYS` among the cards: it dies before it acts. |
| 13 | 8192 | `ARTIFACT_BLOCKS_DOOM` | It has artifact and a doom card is in hand. |
| 14 | 16384 | `IS_BACKSTABBING` | It attacks from behind now. |
| 15 | 32768 | `PARTNER_DEATH_ENRAGES` | `PARTNER_ENRAGE_STR` > 0. |

### 31 TURN_CALC6

Same seats and order as TURN: bound cards, orbs, summons, facing. "Base" is `HP_LOSS_MIN` before the orb and summon searches. All HP losses in this table leave out death by `SANDPIT_POWER`; without that power, `HP_LOSS_MIN` in TURN is the smaller of `ORB_HP_LOSS_MIN` and `SUMMON_HP_LOSS_MIN`.

| # | Name | Values | None | Meaning |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | row of CREATURES | – | The player: `CREATURE_ROW` of the seat. |
| 1 | `BOUND_IN_HAND` | ≥0 | 0 | Hand cards with affliction `BOUND`. |
| 2 | `BOUND_PLAYABLE` | ≥0 | 0 | Those that can be played. |
| 3 | `BOUND_REMAINING` | 0, 1 | 0 | 1 if `CHAINS_OF_BINDING_POWER` is present and no bound card was played this turn. |
| 4 | `BEST_BOUND_BLOCK` | ≥0 | 0 | Largest block of one playable bound card. |
| 5 | `BEST_BOUND_DMG` | ≥0 | 0 | Largest damage × hits of one, without target. |
| 6 | `ORB_FRONT_KIND` | `OrbKind6` | 0 | Kind of the front orb. |
| 7 | `ORB_FRONT_EVOKE_VAL` | ≥0 | 0 | Its evoke value. |
| 8 | `ORB_NET_FROST_BLOCK_REACHABLE` | ≥0 | 0 | Most block from frost orbs in a sequence: evoked block plus change of end-of-turn block. |
| 9 | `ORB_NET_PLASMA_ENERGY_REACHABLE` | ≥0 | 0 | Most energy gained from evoked plasma orbs minus energy spent in the sequence. |
| 10 | `ORB_EVOKE_DMG_BEST_FOE` | ≥0 | 0 | Largest `ORB_EVOKE_DMG_TO_FOE` over all enemies. |
| 11 | `ORB_HP_LOSS_MIN` | ≥0 | 0 | Smallest HP loss over the orb sequences, with the remaining energy spent on other block cards; equals the base if there is none. |
| 12 | `SUMMON_OSTY_HP_REACHABLE` | ≥0 | 0 | Most HP the summon cards in hand can add to Osty this turn. Osty's present HP is not included; 0 without a playable summon card. |
| 13 | `SUMMON_HP_LOSS_MIN` | ≥0 | 0 | Smallest HP loss over the summon search; equals the base if there is no summon card. |
| 14 | `UNPOWERED_INCOMING_DMG` | ≥0 | 0 | Expected damage this turn that is not attack damage, so Osty does not take it. |
| 15 | `SURROUNDED_FACING` | `SurroundedFacing6` | 0 | Direction the player faces under `SURROUNDED_POWER`. |
| 16 | `FACE_FLIP_INCOMING_DELTA` | any | 0 | Incoming damage now minus incoming damage after turning round; positive = turning helps. |
| 17 | `HP_LOSS_NOW_IF_FACE_FLIPPED` | ≥0 | – | `HP_LOSS_NOW` after turning round; `HP_LOSS_NOW` without Sandpit if not surrounded. |
| 18 | `HP_LOSS_MIN_IF_FACE_FLIPPED` | ≥0 | – | The smaller of the previous column and the loss with `BLOCK_REACHABLE` added after turning round; `HP_LOSS_MIN` without Sandpit if not surrounded. |
| 19 | `FLAGS` | `TurnCalc6Flag` | 0 | Flags. |

`OrbKind6`: 0 `NONE`, 1 `LIGHTNING`, 2 `FROST`, 3 `DARK`, 4 `PLASMA`, 5 `GLASS`.

`SurroundedFacing6`: 0 `NONE`, 1 `RIGHT`, 2 `LEFT`.

**Orb search.** Cards that channel or evoke orbs, or change focus or slots: `DUALCAST`, `QUADCAST`, `MULTI_CAST`, `SHATTER`, `ZAP`, `BALL_LIGHTNING`, `TEMPEST`, `VOLTAIC`, `COOLHEADED`, `COLD_SNAP`, `GLACIER`, `ICE_LANCE`, `HIBERNATE`, `CHILL`, `DARKNESS`, `NULL`, `SHADOW_SHIELD`, `RAINBOW`, `CONSUMING_SHADOW`, `FUSION`, `METEOR_STRIKE`, `GLASSWORK`, `REFRACT`, upgraded `SPINNER`, `CHAOS` (only if it surely overflows), `DEFRAGMENT`, `BIASED_COGNITION`, `HOTFIX`, `CAPACITOR`, `MODDED`. At most 7 playable ones are kept, in this priority: evoking, focus and slots, several orbs, one orb. All ordered sequences of up to 3 cards are tried (the third card only from the first 5), at most 128 in total. Energy from plasma can be used by later cards. New orbs start with passive/evoke: lightning 3/8, frost 2/5, dark 6/6 (evoke grows by the passive value), plasma 1/2, glass 4/8. Focus is added to every value except those of plasma and the starting evoke value of dark; the evoke value of glass is always twice its passive value. A new orb without a free slot (at most 10) evokes the front one. Dark hits the enemy with the least HP; lightning counts only if exactly one enemy can be hit; glass hits all.

**Summon search.** At most 10 playable cards: `AFTERLIFE`, `BODYGUARD`, `CLEANSE`, `LEGION_OF_BONE`, `NECRO_MASTERY`, `PULL_AGGRO`, `REANIMATE`, `DIRGE`, `SPUR`, and block cards. All affordable subsets are tried. The added HP of Osty takes attack damage only.

`TurnCalc6Flag`:

| Bit | Value | Name | Meaning |
|---|---|---|---|
| 0 | 1 | `HAS_CHAINS_OF_BINDING` | The player has `CHAINS_OF_BINDING_POWER`. |
| 1 | 2 | `BOUND_SLOT_OPEN` | `BOUND_REMAINING` > 0. |
| 2 | 4 | `BOUND_LOCKED_OUT` | It is 0 and bound cards are still in hand. |
| 3 | 8 | `BOUND_MULTIPLE_PLAYABLE` | One bound card may be played and at least two could be; choose. |
| 4 | 16 | `ORB_FULL_SLOTS` | All orb slots are filled. |
| 5 | 32 | `ORB_DARK_LETHAL_NOW` | Some sequence kills an enemy by evoking a dark orb. |
| 6 | 64 | `ORB_FROST_SAVES_LETHAL` | Base ≥ HP, but `ORB_HP_LOSS_MIN` < HP. |
| 7 | 128 | `ORB_FROST_REDUCES_HP_LOSS` | `ORB_HP_LOSS_MIN` < base. |
| 8 | 256 | `ORB_EVOKE_KILLS_ANY_FOE` | Some sequence kills an enemy. |
| 9 | 512 | `HAS_SUMMON_IN_HAND` | A summon card is in hand. |
| 10 | 1024 | `SUMMON_SAVES_LETHAL` | Base ≥ HP, but `SUMMON_HP_LOSS_MIN` < HP. |
| 11 | 2048 | `SUMMON_REDUCES_HP_LOSS` | `SUMMON_HP_LOSS_MIN` < base. |
| 12 | 4096 | `UNPOWERED_BYPASSES_OSTY` | `UNPOWERED_INCOMING_DMG` > 0 while Osty is or can be present. |
| 13 | 8192 | `FACE_FLIP_REDUCES_DAMAGE` | Surrounded and `FACE_FLIP_INCOMING_DELTA` > 0. |
| 14 | 16384 | `CAN_FLIP_FACING_WITH_HAND` | A playable card aimed at one enemy can be used on an enemy behind the player. |

## Rules the validator checks

`spire.proto.check_frame` refuses a frame that breaks any of these.

**Pointers and slices**

- Every row pointer is −1 or an existing row. For a pair table + row, table −1 means none.
- A slice (`VAR_OFF`/`VAR_CNT`, `POWER_OFF`/`POWER_CNT`, `INTENT_OFF`/`INTENT_CNT`, `REF_OFF`/`REF_CNT`) has offset −1 exactly when its count is 0. Every row of VARS, POWERS, INTENTS and REFS belongs to exactly one slice, and its `OWNER_ROW` (and `OWNER_TABLE`) names that owner.

**Order**

| Table | Strictly ascending by |
|---|---|
| SEATS | seat, one row each |
| VARS | `OWNER_TABLE`, `OWNER_ROW`, `TARGET_ROW`, `VAR_ID` |
| MAP_NODES | `ROW`, `COL`; then boss, second boss |
| MAP_EDGES | `FROM_NODE_ROW`, `TO_NODE_ROW` |
| CELLS | `Y`, `X` |
| ACTIONS | `VERB`, `SEAT`, `SRC_TABLE`, `SRC_ROW`, `TGT_ROW`, `AUX` |
| STRUCT_REF | its first 6 columns |
| PUB_CARD_META | its first 12 columns |
| PUB_CARD_ROW_EXTRA | `OWNER_CARD_ROW`, `MAD_SCIENCE_CARD_TYPE`, `MAD_SCIENCE_RIDER` |
| PUB_PARENT_MENU | `PARENT_KIND`, `ITEM_KIND`, `SLOT_POS`, `VOCAB_CAT`, `VOCAB_ID`, `PRICE`, `AMOUNT` |
| PUB_MAP_NODE_ODDS, POT_CALC, CARD_X_CALC, FOE_CALC5, FOE_CALC6 | owner row |

**Grouped card rows** (`DISCARD`, `EXHAUST`, `DECK`, and `DRAW` or `CHOICE` rows with `POS` −1) are strictly ascending by their content key within a zone and seat, so two equal rows are an error. The key is the list of all CARDS columns in order except `POS`, `COUNT`, `VAR_OFF`, `VAR_CNT`, `LINK_ROW`, `SEL_COUNT`, followed by the card's VARS sorted by (`TARGET_ROW`, `VAR_ID`), each as `VAR_ID`, `TARGET_ROW`, `SHOWN`, `BASE`, `ENCHANTED`, `FLAGS`. Keys are compared number by number as signed integers; if one is the beginning of the other, the shorter comes first. `DRAW` rows with a known position come first, have `COUNT` 1, ascending `POS` and `POS` < `DRAW_COUNT`.

**Values**

- OBS: no `TERMINAL` flag, `RESULT` 0, at least one action. TERMINAL: flag set, `RESULT` 1–3, no actions, and `TERMINAL_REASON` fits: `WIN` with `WIN`; `DEATH`, `DECISION_CAP`, `COMBAT_TURN_CAP`, `OTHER_TRUNCATION` with `LOSS`; `ABORTED` with `ABORTED`.
- Flag words contain only the bits listed here. Enumerations lie in their range.
- PUB_RUN has at most one row; its five chances add up to 10000.
- In PUB_CARD_ROW_EXTRA, `IS_MAD_SCIENCE` needs `VARIANT_COUNT` ≥ 1, and `HAS_RETURNS_NEXT_TURN` needs `RETURNS_NEXT_TURN_COUNT` ≥ 1.
- In tables 27–31, columns are ≥ 0 except where −1 (or −2, −3) is given above, and except `FACE_FLIP_INCOMING_DELTA`.

The validator does not check whether the calculated numbers are right. To test them, see [Check the calculated values](INTERFACE.md#check-the-calculated-values).

## Not established

- PUB_RUN and PUB_MAP_NODE_ODDS: the complete rule by which the game excludes room types for a "?" node. Our host asks the game; established is only the shop example given there, and that relics can change the allowed types.
- For cards with special rules (listed at the reset flags) this page does not spell out every case of the calculation.
