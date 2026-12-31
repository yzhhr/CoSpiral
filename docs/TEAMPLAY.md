# How the network plays as a team

English | [中文](TEAMPLAY.zh.md)

From 27,440 games of the released network on fresh seeds (16,800 with 2 players, 5,600 with 3, 5,040 with 4), Ascension 10, game version 0.115.0, always the action with the best score. The section on line-ups also uses the 60,480 games of the [final test](RESULTS.md).

**These are habits of this network and things that occur together, not proven best play.** The games ran on the official game code, without graphics, and one network played the whole team; with human partners it may differ. ± is one standard error.

## Findings

1. **Fool is the weak spot with 2 players.** Line-ups with a Fool are 29 % of the 2-player games but 55 % of the losses: Fool + Fool 85.2 %, Fool with another character 89.1 to 93.9 %. Without a Fool the lowest is Defect + Defect (93.6 %) and all others are at least 96.7 %. The highest are Ironclad + Regent (98.7 %) and Silent + Silent (98.6 %), too close to tell apart.
2. **Bigger teams want cards that cut enemy Strength or hit all enemies, and fewer that Block for yourself.** From 2 to 4 players: Strength cuts 67 → 89 %, attacks on all enemies 10 → 31 %, Block for yourself 32 → 21 %.
3. **Silent is the one who weakens enemies.** With 2 players it has the lowest share of direct damage (0.79), but applies the most Weak (6.5 per fight) and cuts the most Strength (8.0); Poison damage is not in the share. Vulnerable comes mostly from Ironclad (6.4). Necrobinder loses the least HP (11.7 %), Ironclad the most (20.3 %).
4. **Silent's picks depend on the partner.** Next to another Silent it goes for Poison and takes Deadly Poison 45 % of the time; next to Ironclad only 13 %. There it takes direct damage instead: Blade of Ink rises from 13 to 59 %.
5. **With 4 players, rest sites are used more often to heal a teammate.** Mend goes from 11 % of choices with 2 players to 22 % with 4. At 40–60 % HP, 36 % heal themselves with 2 players, only 11 % with 4.
6. **Bigger teams skip fewer cards.** One is taken 84 → 93 % of the time, decks at the act 3 boss grow from 33.0 to 36.7 cards, and the upgraded part falls from 33 to 28 %.
7. **Co-op only cards are very uneven.** Hibernate (Defect, 99 % with 2 players) and Blaze (Ironclad, 90 %) are taken almost on sight; Soulbound and Tank are rarely taken at any team size (about 5 % or less).
8. **2-player games are mostly lost at the very end.** 69 % of the losses are against an act 3 boss.

## Strength of line-ups

### 2 players: win rate, %

About 3,100 games per cell, standard errors between 0.2 and 0.7.

|  | Defect | Fool | Ironclad | Necrobinder | Regent | Silent | mean |
|---|---|---|---|---|---|---|---|
| **Defect** | 93.6 | 89.1 | 97.6 | 97.4 | 97.2 | 97.1 | **95.3** |
| **Fool** | 89.1 | 85.2 | 93.8 | 93.7 | 93.9 | 92.3 | **91.3** |
| **Ironclad** | 97.6 | 93.8 | 96.7 | 97.6 | 98.7 | 97.5 | **97.0** |
| **Necrobinder** | 97.4 | 93.7 | 97.6 | 97.0 | 98.3 | 97.2 | **96.9** |
| **Regent** | 97.2 | 93.9 | 98.7 | 98.3 | 97.9 | 97.9 | **97.3** |
| **Silent** | 97.1 | 92.3 | 97.5 | 97.2 | 97.9 | 98.6 | **96.8** |

### 3 and 4 players: win rate when a character is in the team

| Character | 3 players, % | lost / games | 4 players, % | lost / games |
|---|---|---|---|---|
| Defect | 99.68 ± 0.09 | 14 / 4,368 | 100.00 ± 0.01 | 0 / 4,928 |
| Fool | 99.68 ± 0.09 | 14 / 4,368 | 99.98 ± 0.02 | 1 / 4,928 |
| Ironclad | 99.95 ± 0.04 | 2 / 4,368 | 100.00 ± 0.01 | 0 / 4,928 |
| Necrobinder | 99.91 ± 0.05 | 4 / 4,368 | 99.98 ± 0.02 | 1 / 4,928 |
| Regent | 99.84 ± 0.06 | 7 / 4,368 | 100.00 ± 0.01 | 0 / 4,928 |
| Silent | 99.91 ± 0.05 | 4 / 4,368 | 100.00 ± 0.01 | 0 / 4,928 |

Games and wins of every line-up are in `line_ups.csv`.

## What changes with team size

| Per player unless stated otherwise | 2 players | 3 players | 4 players |
|---|---|---|---|
| cards in deck at the act 3 boss | 33.0 ± 0.1 | 35.1 ± 0.1 | 36.7 ± 0.1 |
| of these upgraded, % | 32.9 ± 0.1 | 32.0 ± 0.1 | 28.4 ± 0.1 |
| relics | 19.8 ± 0.1 | 20.7 ± 0.1 | 21.0 ± 0.1 |
| card rewards: one is taken, % | 83.9 ± 0.1 | 90.6 ± 0.1 | 93.3 ± 0.1 |
| rest sites used to upgrade, % | 65.2 ± 0.1 | 69.5 ± 0.2 | 60.5 ± 0.2 |
| rest sites used to heal, % | 20.2 ± 0.1 | 14.5 ± 0.1 | 12.5 ± 0.1 |
| HP lost per elite fight, % | 13.7 ± 0.1 | 9.2 ± 0.1 | 7.8 ± 0.1 |
| HP lost per boss fight, % | 20.9 ± 0.1 | 14.8 ± 0.1 | 14.0 ± 0.1 |
| elite rooms per game | 7.1 | 7.3 | 7.2 |
| monster rooms per game | 7.2 | 7.0 | 6.8 |
| rest sites per game | 7.9 | 7.3 | 7.0 |
| shops per game | 3.7 | 3.4 | 3.1 |

Rooms count only games that reach act 3.

How often a rest site is used to heal, by HP on arrival:

| HP on arrival | 2 players | 3 players | 4 players |
|---|---|---|---|
| 0–20 % | 98.2 ± 0.3 | 95.4 ± 0.8 | 88.3 ± 1.3 |
| 20–40 % | 73.0 ± 0.4 | 59.2 ± 0.8 | 40.9 ± 0.8 |
| 40–60 % | 36.0 ± 0.3 | 19.7 ± 0.4 | 10.5 ± 0.3 |
| 60–80 % | 19.5 ± 0.2 | 12.0 ± 0.2 | 9.5 ± 0.2 |
| 80–100 % | 5.7 ± 0.1 | 9.7 ± 0.1 | 12.0 ± 0.2 |

## Card choices

How often a card is taken when it is offered after a fight. Only cards of the character itself are counted here; `card_rewards.csv` also lists the others.

![Share of cards taken, by kind of card and team size](img/cards-by-team.en.png)

| Kind of card (by its text) | 2 players | 3 players | 4 players |
|---|---|---|---|
| cuts enemy Strength | 66.7 ± 0.4 | 85.0 ± 0.4 | 88.8 ± 0.3 |
| co-op only cards | 41.6 ± 0.2 | 44.8 ± 0.3 | 45.4 ± 0.3 |
| other attacks | 25.2 ± 0.1 | 32.9 ± 0.1 | 37.1 ± 0.1 |
| powers | 35.2 ± 0.1 | 34.5 ± 0.1 | 33.7 ± 0.1 |
| attacks on all enemies | 9.9 ± 0.1 | 18.9 ± 0.2 | 31.3 ± 0.2 |
| other skills | 25.0 ± 0.1 | 23.0 ± 0.1 | 21.1 ± 0.1 |
| Block for yourself | 31.8 ± 0.1 | 26.4 ± 0.1 | 21.0 ± 0.1 |

### Most and least wanted cards of each character (2 players)

Own cards of the character offered at least 100 times. In brackets: how often taken.

| Character | Most wanted, % | Least wanted, % |
|---|---|---|
| **Defect** | Hibernate (99), Echo Form (99), Energy Surge (86), Flak Cannon (84), Go for the Eyes (83), Defragment (79), Glacier (77), Machine Learning (77), FTL (71), Beam Cell (70), Chill (69), Ice Lance (68) | Consuming Shadow (0), Multi-Cast (0), Voltaic (0), Thunder (0), Tempest (0), Smokestack (0), Synchronize (0), Hotfix (0) |
| **Fool** | Mythic Form (100), Hobbling Shot (95), Serrated Arrows (94), Wah Cho (88), Motif (84), Cho Limbs (84), Nail (79), Blossom Shot (79), Covering Fire (76), Cho Ki (76), Yoga (73), Trick Shot (71) | Ennui (0), Optimism (0), Quietus (0), Recall (0), Simpleton (0), Timber (0), Nock (0), All Is Well (0) |
| **Ironclad** | Uppercut (93), Mangle (91), Blaze (90), Demon Form (87), Battle Trance (86), Stoke (83), Stone Armor (82), Crimson Mantle (77), Aggression (75), Colossus (74), Bully (68), Outrage (68) | Tank (0), One-Two Punch (0), Breakthrough (1), Inferno (1), Whirlwind (1), Cinder (1), Hemokinesis (1), Armaments (1) |
| **Necrobinder** | Debilitate (98), Enfeebling Touch (97), Demesne (93), Lethality (90), Defy (89), Putrefy (88), Call of the Void (87), Legion of Bone (83), Eradicate (79), Pull from Below (78), Dredge (75), Shared Fate (69) | Devour Life (0), End of Days (0), No Escape (0), Seance (0), Time's Up (0), Transfigure (0), Haunt (0), Eidolon (0) |
| **Regent** | Monarch's Gaze (96), Spectrum Shift (94), Arsenal (88), Manifest Authority (88), Bombardment (86), Gamma Blast (83), Tyranny (77), Orbit (77), Know Thy Place (76), Pillar of Creation (75), Big Bang (73), Make It So (70) | CHARGE!! (0), Royalties (0), Terraforming (0), Seeking Edge (0), The Smith (0), Monologue (0), Conqueror (0), Seven Stars (0) |
| **Silent** | Malaise (98), Afterimage (90), Noxious Fumes (89), Piercing Wail (89), Footwork (84), Tools of the Trade (84), Accelerant (78), Expose (77), Adrenaline (75), Leg Sweep (74), Well-Laid Plans (74), Calculated Gamble (70) | Corrosive Wave (0), Knife Trap (0), Nightmare (0), Shadow Step (0), Accuracy (0), Bullet Time (0), Grand Finale (0), Phantom Blades (0) |

### Cards that change most from 2 to 4 players

Offered at least 100 times, difference above 4 standard errors, at most 5 per character and direction.

| Character | Taken more with 4 players, % | Taken less with 4 players, % |
|---|---|---|
| **Defect** | Hyperbeam (2 → 37), Gunk Up (14 → 48), Sweeping Beam (9 → 41), Meteor Strike (3 → 33), Uproar (29 → 56) | Boot Sequence (52 → 20), Defragment (79 → 47), Coolant (38 → 10), Coolheaded (52 → 25), Charge Battery (39 → 14) |
| **Fool** | Wah Blast (22 → 60), Bow Smack (8 → 43), Explosive Arrows (4 → 39), Punch of Joy (6 → 36), Rain Shot (3 → 33) | Ki Rest (66 → 21), Bounce (44 → 5), Cho Firm (55 → 17), Hidden Roots (62 → 29), Wrest (45 → 13) |
| **Ironclad** | Setup Strike (5 → 35), Twin Strike (22 → 51), Fight Me! (44 → 72), Bloodletting (14 → 41), Stampede (25 → 50) | Shrug It Off (65 → 20), Expect a Fight (44 → 12), Stone Armor (82 → 50), Battle Trance (86 → 58), Evil Eye (30 → 5) |
| **Necrobinder** | Sow (8 → 46), Reave (17 → 44), Shared Fate (69 → 95), Sculpting Strike (2 → 28), The Scythe (21 → 47) | Melancholy (49 → 6), Parse (59 → 20), Dirge (54 → 15), Sacrifice (46 → 12), Fetch (63 → 30) |
| **Regent** | Celestial Might (8 → 54), Crush Under (31 → 77), Wrought in War (7 → 39), Heirloom Hammer (2 → 33), Radiate (5 → 32) | Gather Light (61 → 21), Lunar Blast (56 → 17), GUARDS!!! (44 → 11), Glitterstream (40 → 13), Convergence (41 → 15) |
| **Silent** | Flanking (2 → 46), Murder (4 → 47), Dagger Spray (4 → 45), Predator (8 → 48), Pounce (9 → 47) | Calculated Gamble (70 → 23), Backflip (66 → 21), Abrasive (48 → 5), Escape Plan (47 → 4), Footwork (84 → 46) |

### Co-op only cards

Cards that exist only in games with several players, offered at least 100 times in all.

| Card | Character | 2 players, % | 3 players, % | 4 players, % | offered |
|---|---|---|---|---|---|
| Hibernate | Defect | 99 | 100 | 100 | 5,906 |
| Blaze | Ironclad | 90 | 94 | 96 | 5,855 |
| Energy Surge | Defect | 86 | 94 | 96 | 5,948 |
| Legion of Bone | Necrobinder | 83 | 92 | 94 | 6,125 |
| Covering Fire | Fool | 76 | 90 | 91 | 3,568 |
| One for All | Defect | 59 | 77 | 82 | 3,719 |
| Outrage | Ironclad | 68 | 72 | 64 | 6,012 |
| Yoga | Fool | 73 | 70 | 53 | 5,985 |
| Ignition | Defect | 60 | 68 | 69 | 6,015 |
| Plot | Regent | 64 | 66 | 61 | 5,979 |
| Cacophony | Necrobinder | 51 | 63 | 74 | 3,657 |
| Concoct | Silent | 62 | 61 | 57 | 6,077 |
| Imitation Learning | Defect | 59 | 62 | 60 | 3,586 |
| Midnight | Ironclad | 43 | 48 | 53 | 3,508 |
| Fade | Silent | 52 | 41 | 21 | 6,001 |
| Largesse | Regent | 47 | 42 | 23 | 6,081 |
| Demonic Shield | Ironclad | 39 | 38 | 36 | 5,928 |
| Constellation | Regent | 36 | 30 | 32 | 5,960 |
| Sneaky | Silent | 20 | 26 | 18 | 3,703 |
| Blade Symphony | Silent | 6 | 25 | 42 | 6,127 |
| Flanking | Silent | 2 | 23 | 46 | 3,569 |
| Glimpse Beyond | Necrobinder | 20 | 15 | 9 | 3,610 |
| Enrapture | Fool | 9 | 15 | 23 | 6,011 |
| Underworld | Necrobinder | 1 | 5 | 15 | 6,108 |
| Compost | Fool | 2 | 5 | 12 | 6,562 |
| Hammer Time | Regent | 1 | 4 | 12 | 3,648 |
| Tutor | Regent | 2 | 5 | 9 | 3,660 |
| Self Deprecate | Fool | 1 | 4 | 12 | 3,488 |
| Ensemble | Fool | 0 | 2 | 9 | 3,372 |
| Tank | Ironclad | 0 | 1 | 5 | 3,776 |
| Soulbound | Necrobinder | 1 | 1 | 2 | 6,548 |

### Picks that depend on the partner (2 players)

The same card is taken more or less often depending on who the partner is. The table shows the clearest cases: the partners with the highest and the lowest share, among those with at least 40 offers. Each card was tested for any difference between its partners, at a false discovery rate of 5 %.

| Character | Card | Taken most next to (offers) | Taken least next to (offers) |
|---|---|---|---|
| Silent | Bubble Bubble | Silent 84 % (808) | Ironclad 35 % (418) |
| Silent | Blade of Ink | Ironclad 59 % (229) | Silent 13 % (501) |
| Silent | Mirage | Silent 61 % (805) | Ironclad 16 % (400) |
| Fool | Vitriol | Ironclad 58 % (404) | Silent 14 % (410) |
| Silent | Outbreak | Silent 57 % (528) | Ironclad 13 % (239) |
| Defect | Capacitor | Defect 57 % (842) | Ironclad 21 % (462) |
| Silent | Deadly Poison | Silent 45 % (2396) | Ironclad 13 % (1242) |
| Silent | Snakebite | Silent 61 % (2429) | Ironclad 31 % (1194) |
| Silent | Sucker Punch | Ironclad 42 % (1254) | Silent 12 % (2398) |
| Silent | Bouncing Flask | Defect 66 % (391) | Ironclad 36 % (399) |
| Silent | Haze | Silent 57 % (856) | Ironclad 28 % (432) |
| Silent | Accelerant | Silent 89 % (934) | Ironclad 60 % (489) |
| Defect | Null | Necrobinder 62 % (448) | Silent 33 % (418) |
| Silent | Infinite Blades | Ironclad 36 % (500) | Silent 8 % (907) |
| Defect | Hailstorm | Defect 38 % (885) | Ironclad 10 % (420) |
| Silent | Hidden Daggers | Ironclad 57 % (410) | Silent 29 % (763) |
| Regent | Supermassive | Necrobinder 54 % (453) | Ironclad 27 % (383) |
| Fool | Wah Symphony | Necrobinder 77 % (251) | Ironclad 50 % (230) |
| Ironclad | Ashen Strike | Regent 39 % (396) | Fool 12 % (446) |
| Silent | Expose | Ironclad 90 % (424) | Silent 63 % (789) |

489 cards tested, 337 with a clear difference. The highest and lowest are picked out of up to six partners, so the gaps look somewhat larger than they are. The test treats every offer as independent, although offers within one game are related, so do not lean on borderline cards.

## Division of work in fights (2 players, elites and bosses)

A damage share of 1.00 is exactly an equal part. Only damage dealt while playing cards is counted; what Poison and Doom do between turns is credited to nobody. The other columns are means per fight.

| Character | Damage share | HP lost, % | Weak | Vulnerable | Strength cut | Poison | Doom | Block, self | Block, allies |
|---|---|---|---|---|---|---|---|---|---|
| Defect | 1.02 | 15.5 | 3.8 | 3.7 | 0.4 | 0.7 | 0.3 | 85 | 13.2 |
| Fool | 1.13 | 19.2 | 2.4 | 3.7 | 0.6 | 0.7 | 1.7 | 86 | 8.4 |
| Ironclad | 1.02 | 20.3 | 1.5 | 6.4 | 2.8 | 0.4 | 0.3 | 57 | 4.8 |
| Necrobinder | 1.02 | 11.7 | 3.1 | 3.6 | 6.8 | 0.4 | 27.3 | 61 | 2.5 |
| Regent | 1.03 | 16.2 | 4.5 | 4.6 | 5.8 | 0.7 | 0.3 | 76 | 6.4 |
| Silent | 0.79 | 14.4 | 6.5 | 1.2 | 8.0 | 24.2 | 0.3 | 85 | 3.0 |

## Where 2-player games are lost

| Act | Room | games lost | share |
|---|---|---|---|
| act 3 | boss | 492 | 69 % |
| act 1 | boss | 65 | 9 % |
| act 1 | elite | 50 | 7 % |
| act 2 | elite | 47 | 7 % |
| act 2 | boss | 46 | 6 % |
| act 1 | monster | 8 | 1 % |
| act 3 | elite | 5 | 1 % |
| act 2 | monster | 5 | 1 % |

Boss fights (2 players):

| Act | Boss | fights | lost, % | HP lost per player, % | rounds |
|---|---|---|---|---|---|
| 1 | Lagavulin Matriarch | 2,808 | 0.6 ± 0.1 | 18 | 9.0 |
| 1 | Vantom | 2,823 | 0.5 ± 0.1 | 28 | 8.8 |
| 1 | Soul Fysh | 2,812 | 0.5 ± 0.1 | 23 | 9.2 |
| 1 | 2× Kin Follower + Kin Priest | 2,760 | 0.3 ± 0.1 | 22 | 10.3 |
| 1 | Waterfall Giant | 2,793 | 0.3 ± 0.1 | 11 | 9.9 |
| 1 | Ceremonial Beast | 2,746 | 0.2 ± 0.1 | 22 | 8.7 |
| 2 | Crusher + Rocket | 5,528 | 0.3 ± 0.1 | 26 | 9.5 |
| 2 | Knowledge Demon | 5,591 | 0.3 ± 0.1 | 19 | 8.1 |
| 2 | The Insatiable | 5,506 | 0.3 ± 0.1 | 23 | 7.9 |
| 3 | Aeonglass | 11,011 | 1.8 ± 0.1 | 21 | 7.5 |
| 3 | Test Subject | 11,084 | 1.5 ± 0.1 | 22 | 11.3 |
| 3 | Queen + Torch Head Amalgam | 10,985 | 1.2 ± 0.1 | 17 | 10.2 |

Act 3 has two bosses in a row, so its number of fights is about twice the number of games.

## Cards and relics that go with winning (2 players)

Win rate of players who had it on first meeting an act 3 boss, minus players of the same character in the same line-up who did not, in points. Only items clearly different from zero (false discovery rate 10 %), at most 12 per side.

**This is correlation, not cause.** Games that go well collect good cards more easily, and some cards are only taken when a game goes badly.

684 cards tested, 43 clearly different from zero:

| Card | Character | Difference, points | decks |
|---|---|---|---|
| Maul | Fool | +4.1 ± 1.2 | 184 |
| Serrated Arrows | Fool | +3.0 ± 0.8 | 3555 |
| Bolas | Defect | +2.9 ± 1.0 | 107 |
| Mythic Form | Fool | +2.8 ± 0.7 | 1491 |
| Bounce | Fool | +2.7 ± 0.8 | 777 |
| Calamity | Fool | +2.6 ± 0.9 | 601 |
| Debilitate | Necrobinder | +2.4 ± 0.4 | 3002 |
| Hobbling Shot | Fool | +2.4 ± 0.7 | 2909 |
| Finesse | Defect | +2.4 ± 0.6 | 298 |
| Doubt | Defect | +2.4 ± 0.9 | 146 |
| Beam Cell | Defect | +2.3 ± 0.8 | 4663 |
| Sweeping Beam | Defect | +2.0 ± 0.4 | 871 |
| Unleash | Necrobinder | -1.3 ± 0.4 | 1528 |
| Zap | Defect | -1.6 ± 0.6 | 4847 |
| Defend | Defect | -2.5 ± 0.6 | 5225 |
| Huddle Up | Necrobinder | -4.8 ± 1.8 | 208 |

230 relics tested, 45 clearly different from zero:

| Relic | Difference, points | decks |
|---|---|---|
| Conductor's Baton | +3.2 ± 1.2 | 251 |
| Crossbow | +2.2 ± 0.2 | 2809 |
| Sword of Jade | +2.1 ± 0.2 | 4527 |
| Toasty Mittens | +1.9 ± 0.2 | 2925 |
| Sai | +1.9 ± 0.2 | 2533 |
| Data Disk | +1.9 ± 0.4 | 1905 |
| Mr. Struggles | +1.8 ± 0.5 | 485 |
| Precarious Shears | +1.7 ± 0.6 | 449 |
| History Course | +1.6 ± 0.3 | 3520 |
| Symbiotic Virus | +1.6 ± 0.6 | 559 |
| Iron Club | +1.5 ± 0.3 | 1466 |
| Claws | +1.5 ± 0.4 | 1098 |
| Ring of the Snake | -0.7 ± 0.2 | 2287 |
| Lord's Parasol | -1.3 ± 0.5 | 2005 |
| Choices Paradox | -1.4 ± 0.5 | 1798 |
| Twisted Funnel | -1.7 ± 0.7 | 722 |
| Jeweled Mask | -1.8 ± 0.5 | 1976 |
| Sand Castle | -1.9 ± 0.7 | 1071 |

## Data files

All in [`docs/teamplay/`](teamplay/), CSV in UTF-8, with the game's internal names.

| File | Content |
|---|---|
| `games.csv` | one row per game: line-up, result, floor, what it was lost to, decisions, elites beaten |
| `line_ups.csv` | games and wins of every line-up (with the final test) |
| `card_rewards.csv` | offered and taken, by players, character, act and card |
| `card_rewards_by_partner.csv` | 2 players, split by partner |
| `shop_cards.csv` | cards in shops: offered and bought |
| `decks_at_last_act_boss.csv` | decks holding a card on first meeting an act 3 boss, and their wins |
| `card_and_win_2p.csv` | cards and winning, all results |
| `relic_and_win_2p.csv` | relics and winning, all results |
| `rest_sites.csv` | rest site choices by players, character and HP |
| `routes.csv` | rooms per game |
| `fight_roles.csv` | mean contribution per player in elite and boss fights |
| `elites_and_bosses.csv` | every elite and boss: fights, losses, HP lost, rounds |

A reward that was skipped and opened again counts once. Every choice of a card counts, and a fight can give more than one. Step-by-step records of the games are not published.
