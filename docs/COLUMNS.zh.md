# 局面帧参考

[English](COLUMNS.md) | 中文

说明一帧里每个数字的含义。你可以只凭本页写出自己的游戏端或适配程序，然后对输出运行 `spire.proto.check_frame`。如何接入网络见 [INTERFACE](INTERFACE.zh.md)。

本页描述网络训练时使用的帧：格式版本 1，重置标志 **134216475**，视角 `TEAM`。名称、顺序和上限以 `src/spire/schema.py` 为准；末尾的规则以 `src/spire/proto.py` 为准；`src/spire/synth.py` 能生成合法的人造帧，可用来对照。本页已和 2 到 4 人真实对局的 193,042 帧核对：行、顺序、取值范围，以及能从帧里重新算出的规则。计算表背后的搜索无法这样核对，主要靠阅读代码检查。

**约定**

- 每个值都是小端有符号 32 位整数，没有字符串，也没有浮点数。除非另有说明，小数一律向零截断。
- “行”总是指同一帧里某张表的行号，从 0 开始。−1 表示“没有对应的行”。
- “编号（`x`）”指名称在 `configs/vocab.json` 的 `categories.x.entries` 里的位置。0 总是“无”，1 是“未知名称”。例如：编号（`card`）。
- 游戏自带的枚举也按名称转成编号，类别是 `enum:...`，不用游戏内部的数值。三处例外标为“原始数值”。
- “0/1”表示否/是。“座位”是玩家位置，从 0 开始。
- “无值”一栏是“缺少或不适用”时的值。“–”表示总有值。
- 概率的单位是万分之一。

## 消息

两个方向都一样：先是长度（无符号 32 位），后面是相应字节数的内容。一条命令最多 131072 字节。一条 OBS 回复里可能连着放几帧，每帧的长度见帧头的 `FRAME_BYTES`。

| 命令 | 内容（每项 32 位） |
|---|---|
| RESET，64 字节 | 0：魔数 0x4D435053；1：1；2：座位数 1–4；3：视角（`ViewMode`，用 0）；4：视角座位（用 −1）；5：进阶 0–20（多人最高按 10 算）；6–9：座位 0–3 的角色编号（`character`），不用的座位填 0；10：1 = 给定种子，0 = 由游戏端选；11、12：种子的低、高 32 位；13：重置标志；14：决策上限，0 = 游戏端默认值（100000）；15：0 |
| STEP，16 字节 | 0：魔数；1：2；2：所回答的 OBS 的 `STEP_ID`；3：ACTIONS 表的行号 |
| QUIT，8 字节 | 0：魔数；1：3 |

种子是把游戏的种子文本当作数字读出：12 个字符，34 进制，高位在前，数字依次为 `0–9` 和去掉 I、O 的 `A–Z`（O 写作 0，I 写作 1），必须小于 34¹²。

| 发送 | 回复 |
|---|---|
| RESET | OBS。被拒绝时（未定义的标志位、未知角色、种子错误等）：ERROR 3，不开始对局 |
| 正确的 STEP | 下一个 OBS；对局结束时为 TERMINAL |
| `STEP_ID` 不对的 STEP | ERROR 2，然后重发待回答的 OBS |
| 行号超出 ACTIONS 的 STEP | ERROR 1，然后重发待回答的 OBS |
| 有 OBS 待回答时收到损坏的消息 | ERROR 3，然后重发待回答的 OBS |
| 没有对局时的 STEP | ERROR 3 |
| 有 OBS 待回答时的 RESET | 旧对局直接放弃，不发 TERMINAL；回复新对局的 OBS |
| QUIT 或输入结束 | 游戏端退出 |

ERROR 之后重发的 OBS 只有全队帧，不带每座位帧。ERROR 帧固定 640 字节：16 张空表，没有附加表，`GLOBAL[0]` = `ErrorCode`，GLOBAL 其余为 0。TERMINAL 帧给出最终局面：`KIND` 为 13，`ACTING_SEAT` 为 −1，没有动作，也没有属于某个界面的行；如果局面已无法读取，则所有表为空。

`MsgType`: 1 `OBS`, 2 `TERMINAL`, 3 `ERROR`.

`CmdType`: 1 `RESET`, 2 `STEP`, 3 `QUIT`.

`ErrorCode`: 1 `BAD_INDEX`, 2 `STALE_STEP`, 3 `BAD_MESSAGE`.

`ViewMode`: 0 `TEAM`, 1 `SEAT`.

## 帧的布局

| 字节 | 内容 |
|---|---|
| 0 | 帧头，16 个字 |
| 64 | GLOBAL，64 个字 |
| 320 | 0–15 号表的目录，每张表 5 个字：表号、行数、列数、数据的字节偏移、数据的哈希 |
| 640 | 0–15 号表的数据，按此顺序逐行紧密排列 |
| 其后 | 16–31 号表，按此顺序；每张表先是 5 个字的目录项，紧接着就是数据（偏移 = 目录项位置 + 20） |

32 张表总是全部出现，没有行时也一样。空的基本表，其偏移是数据本应开始的位置。哈希是对数据字节计算的 32 位 FNV-1a（初值 2166136261，质数 16777619），按有符号数存放；空表为 −2128831035。

某张表的行数超过上限时，多出的行被截掉，依赖它们的行也被去掉，并设置 `OVERFLOW` 标志。不要用这样的帧继续对局。

| 表号 | 表 | 列数 | 最多行数 |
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

### 帧头

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `MAGIC` | 0x424F5053 | – | 帧的标记。 |
| 1 | `SCHEMA_VERSION` | 1 | – | 本格式的版本。 |
| 2 | `MSG_TYPE` | `MsgType` | – | 消息类型。 |
| 3 | `VOCAB_HASH` | 哈希 | – | `configs/vocab.json` 的哈希，见下文。 |
| 4 | `CATALOG_HASH` | 1873713806 | – | 卡表的哈希，见下文。 |
| 5 | `EPISODE_ID` | ≥1 | 0 | 每次接受 RESET 加一。 |
| 6 | `STEP_ID` | ≥0 | – | 本局已回答的决策数；在 TERMINAL 里为总数。 |
| 7 | `FRAME_BYTES` | 字节 | – | 本帧长度。 |
| 8 | `N_TABLES` | 32 | – | 表的数量；ERROR 中为 16。 |
| 9 | `GLOBAL_LEN` | 64 | – | GLOBAL 的字数。 |
| 10 | `FLAGS` | `FrameFlag` | 0 | 帧的标志。 |
| 11 | `RESULT` | `Result` | 0 | 对局结果，仅在 TERMINAL 中。 |
| 12 | `N_ACTIONS` | ≥0 | 0 | ACTIONS 的行数。 |
| 13 | `AUTO_STEPS` | ≥0 | 0 | 自上一个 OBS 以来由游戏端自动执行的决策数。 |
| 14 | `HOST_US` | µs | 0 | 生成本帧所用时间，仅供参考。 |
| 15 | `RESERVED` | 0 | 0 | 未使用。 |

两个表哈希（`VOCAB_HASH`、`CATALOG_HASH`）是 JSON 内容的 SHA-256 的前 4 个字节，按小端有符号数读取。计算前把 JSON 重写为：键排序、无空格、非 ASCII 字符不转义、UTF-8。

`FrameFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `TERMINAL` | 对局的最后一帧。 |
| 1 | 2 | `OVERFLOW` | 有表被截断，应放弃该局。 |
| 2 | 4 | `ELIDED` | 从不设置。 |
| 3 | 8 | `HAS_MAP` | MAP_NODES 有行。 |
| 4 | 16 | `DECK_IN_COMBAT` | 战斗中也列出牌组；使用本重置标志时从不设置。 |
| 5 | 32 | `TEAM_VIEW` | 视角为 `TEAM`；总是设置。 |
| 6 | 64 | `UPGRADE_PREVIEW` | 至少有一行卡牌位于 `PREVIEW` 区。 |
| 7 | 128 | `TARGET_PREVIEW` | 至少有一行针对具体目标的 VARS。 |

`Result`: 0 `IN_PROGRESS`, 1 `WIN`, 2 `LOSS`, 3 `ABORTED`.

## 重置标志

134216475 打开下表中标为“开”的位。第 14–24 位不增加列，只让计算表更准确；网络是在它们全部打开时训练的。下文的定义已包含它们的效果。

| 位 | 名称 | 开 | 作用 |
|---|---|---|---|
| 0 | `AUTO_SINGLE` | 开 | 只有一个合法动作的决策由游戏端直接执行，计入 `AUTO_STEPS`。金币奖励也自动领取，除非拥有使领取顺序有影响的遗物。 |
| 1 | `MAP_IN_COMBAT` | 开 | 战斗中也填写地图表。 |
| 2 | `DECK_IN_COMBAT` | – | 战斗中也列出牌组。 |
| 3 | `UPGRADE_PREVIEWS` | 开 | 在选择升级、附魔、固定变化的卡时加入 `PREVIEW` 卡牌行。 |
| 4 | `TARGET_PREVIEWS` | 开 | 为每个可能的目标加入 VARS 行。计算表需要它。 |
| 5 | `ELIDE_UNCHANGED` | – | 可以设置，但没有效果。 |
| 6 | – | – | 团队投票时逐个询问座位。关闭时只问一次，由游戏端替所有人投同样的票。 |
| 7 | – | – | 提供 `UNDO_END_TURN`。 |
| 8 | `FORECAST` | 开 | 加入 16 号表。 |
| 9 | `CALC` | 开 | 加入 17–19 号表。 |
| 10 | `HIDDEN` | – | 公开隐藏的抽牌顺序。不使用。 |
| 11 | `KNOWN_DRAW_POSITIONS` | 开 | 对玩家已知位置的抽牌堆卡牌，写出其位置。 |
| 12 | `STRUCTURED_REFS` | 开 | 加入 20 号表。 |
| 13 | `PUBLIC_INPUTS_V2` | 开 | 加入 21–26 号表和 `TRIGGER_ARMED`；并修正若干计算（瓦解、中毒先于灾厄、附魔格挡、复制、荆棘、充能球）。 |
| 14 | `CALC_TAINTED` | 开 | 计入打出受污染技能后敌人攻击增加的伤害。 |
| 15 | `CALC_WITHERING_PRESENCE` | 开 | 计入 `WITHERING_PRESENCE_POWER` 倒计时结束时的手牌伤害。 |
| 16 | `CALC_STEAM_ERUPTION` | 开 | 在预测、防护和死亡爆炸中模拟 `STEAM_ERUPTION_POWER`。 |
| 17 | `CALC_FOOL_DOUBLE_BLOCK` | 开 | `CHO_LIMBS` 和 `CHO_FIRM` 的格挡计两次。 |
| 18 | `CALC_FOOL_STRETCH_ONCE` | 开 | `STRETCH_POWER` 的加成只计一次。 |
| 19 | `CALC_REPLAY_POWERS` | 开 | 模拟 `ECHO_FORM_POWER`、`BURST_POWER`、`ONE_TWO_PUNCH_POWER`、`KI_VERSE_POWER`、`THROWING_AXE` 带来的额外打出。 |
| 20 | `CALC_ONCE_MODIFIERS` | 开 | 只作用于下一张卡的加成只计一次：`UNMOVABLE_POWER`、`VAMBRACE`、`PAELS_LEGION`、`LETHALITY_POWER`、`VIGOR_POWER`、`GIGANTIFICATION_POWER`、`PEN_NIB`、`AIM_POWER`、`QUIETUS_POWER`。 |
| 21 | `CALC_BLOCK_AND_LETHAL_GUARDS` | 开 | `INTANGIBLE_POWER` 在格挡之前限制伤害；`SHADOWMELD_POWER` 放大回合结束时的格挡；`ESCAPE_PLAN` 只有在必定抽到技能时才计格挡。 |
| 22 | `CALC_NECRO_REGENT_TRUTH` | 开 | 自身灾厄、Osty 不在场、献祭类卡牌、`DEATHS_DOOR`、`VOID_FORM_POWER`、`PARTICLE_WALL`、`HEAVENLY_DRILL`、`CHEMICAL_X`。 |
| 23 | `CALC_CLASS_TRUTH_MISC` | 开 | `EVIL_EYE`、`SECOND_WIND`、`DISMANTLE`、`SPITE`、`PACTS_END`、`FLAME_BARRIER`、`NAIL`、`THE_MOON`、`JUDGEMENT`、`KNIFE_TRAP`、`NORMALITY`、`MEMENTO_MORI`、失去生命的卡牌、`CONSUMING_SHADOW_POWER` 的条件，以及 `EXTRA_TURN_POWER`（跳过敌方回合）。 |
| 24 | `CALC4_TRUTH` | 开 | `SANDPIT_POWER` 致死、回合结束时的群体伤害、`TRIGGER_ARMED` 涵盖更多遗物、20 号表加入事件遗物。 |
| 25 | `CALC5_TRUTH` | 开 | 加入 27–29 号表、GLOBAL 62–63，以及 `SLIPPERY_POWER` 的伤害限制。 |
| 26 | `CALC6_TRUTH` | 开 | 加入 30–31 号表、`HAND_FLAGS` 第 4–7 位、束缚卡牌的上限、充能球与召唤的搜索，以及没有空药水栏时商店药水的 `LOCKED`。 |
| 27 | `CALC6R6_TRUTH` | – | 加入 32、33 号表。不使用。 |

**本网络不使用：** HDRAW（需要第 10 位）、CALC6R6_RUN 和 FOE_CALC6R6（需要第 27 位）。不要发送。

## 每座位帧

同时满足三个条件时，同一条消息里全队帧后面还有附加帧：`ACTING_SEAT` 为 −1（多个座位可行动）、座位多于一个、游戏端启动时设置了环境变量 `SPIREHOST_PER_SEAT_CALC=1`。只有在战斗中且至少两个座位有合法动作时，`ACTING_SEAT` 才是 −1。此时消息里有 1 + 座位数 帧：全队帧、座位 0、座位 1……已死亡或已结束回合的座位也有一帧。

每座位帧是完整的 OBS 帧，`EPISODE_ID`、`STEP_ID`、ACTIONS 和各行都相同，`ACTING_SEAT` 仍是 −1。只有下列值按该座位自己的手牌、能量、能力和遗物重新计算：

| 表 | 全队帧 | 座位 s 的帧 |
|---|---|---|
| TURN, TURN_CALC6 | 每个存活且未结束回合的座位一行（没有这样的座位时：每个存活座位一行） | 只有座位 s 一行 |
| FOE, FOE_CALC5, FOE_CALC6 | 只按上述座位中的第一个计算 | 按座位 s 计算 |
| POT_CALC | 所有座位的药水都有行，但只有上述第一个座位的药水有完整数值 | 行相同，只有座位 s 的药水有完整数值 |
| CARDS `HAND_FLAGS` 第 4–7 位 | 上述所有座位的手牌 | 只有座位 s 的手牌 |
| PUB_FOE_PASSIVE | 第 3–6 位标志按上述第一个座位，其余按座位 0 | 第 3–6 位标志按座位 s；遗物伤害和卡住的箭仍按座位 0（只有判断 `PARRYING_SHIELD` 时的回合结束格挡取座位 s 的，因此 `END_TURN_PASSIVE_DMG` 与第 0、2 位标志可能不同） |
| PUB_RUN | 座位 0 的删牌次数和价格 | 座位 s 的 |
| FOE_CALC5 `CANCELS_MAGIC_BOMB_ON_KILL` | 按座位 0 判断 | 按座位 s 判断 |

相应的表哈希和 `HOST_US` 随之改变。其余内容完全相同，包括 CARD_X_CALC、ROUTE 和 FORECAST。座位 s 已死亡时，它的 TURN 和 FOE 为空，FOE_CALC5 和 FOE_CALC6 只含不需要搜索的值，TURN_CALC6 有座位 s 的一行，同样只含这类值。此时 FOE_CALC6 的 `DMG_TO_KNOCKOUT_GAP` 为 0（生命隐藏时为 −1），`DOOM_GAP_AFTER_HAND` 为 −1，`KNOCKOUT_CANCELS_ATTACK` 只对 `ADAPTABLE_POWER`、`REATTACH_POWER`、`STEAM_ERUPTION_POWER` 设置。

只有一个座位行动时（`ACTING_SEAT` ≥ 0）只有一帧，全部按该座位计算。下文的“计算座位”就是按这些规则选出的座位。

## GLOBAL

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `KIND` | `Kind` | 0 | 决策类型。ERROR 中为错误码。 |
| 1 | `KIND_SUB` | `CardSelectSub`, `TreasurePhase` | 0 | `CARD_SELECT` 或 `TREASURE` 的子类型。 |
| 2 | `N_SEATS` | 1–4 | – | 玩家数。 |
| 3 | `VIEW_MODE` | `ViewMode` | – | 视角；这里总是 0。 |
| 4 | `VIEW_SEAT` | −1 | −1 | 视角座位；`TEAM` 下不用。 |
| 5 | `ACTING_SEAT` | 0–3 | −1 | 需要决策的座位；−1 = 多个座位可行动，或 TERMINAL。 |
| 6 | `ASCENSION` | 0–20 | – | 实际生效的进阶等级。 |
| 7 | `GAME_MODE` | 编号（`enum:GameMode`） | 0 | 游戏模式。 |
| 8 | `ACT_INDEX` | ≥0 | – | 第几幕，从 0 开始。 |
| 9 | `ACT_ID` | 编号（`act`） | 0 | 哪一幕。 |
| 10 | `ACT_FLOOR` | ≥0 | – | 本幕内的层数。 |
| 11 | `TOTAL_FLOOR` | ≥0 | – | 从开局起累计的层数。 |
| 12 | `MAP_ROWS` | ≥0 | – | 地图最高行号（含首领）加 1。 |
| 13 | `CUR_ROW` | ≥0 | −1 | 队伍所在的地图行。 |
| 14 | `CUR_COL` | ≥0 | −1 | 队伍所在的地图列。 |
| 15 | `ROOM_TYPE` | 编号（`enum:RoomType`） | 0 | 当前房间类型。 |
| 16 | `BOSS_ENCOUNTER` | 编号（`encounter`） | 0 | 本幕首领。 |
| 17 | `SECOND_BOSS_ENCOUNTER` | 编号（`encounter`） | 0 | 本幕第二个首领。 |
| 18 | `ANCIENT_EVENT` | 编号（`event`） | 0 | 起点的先古之民；起点不是先古之民时为 0。 |
| 19 | `IN_COMBAT` | 0/1 | 0 | 正在战斗。只有此时战斗相关的表才有行。 |
| 20 | `COMBAT_ROUND` | ≥1 | 0 | 战斗回合数。 |
| 21 | `COMBAT_SIDE` | 编号（`enum:CombatSide`） | 0 | 轮到哪一方。 |
| 22 | `PLAYER_PHASE` | 编号（`enum:PlayerTurnPhase`） | 0 | 行动座位的回合阶段；没有行动座位时取座位 0。 |
| 23 | `RESERVED_23` | 0 | 0 | 未使用。 |
| 24 | `PROMPT_KEY` | 编号（`prompt_key`） | 0 | 选卡界面的标题。 |
| 25 | `PROMPT_SOURCE_CAT` | `RefCategory` | 0 | 引发选卡的对象类型。 |
| 26 | `PROMPT_SOURCE_ID` | 该类别的编号 | 0 | 引发选卡的对象。 |
| 27 | `SEL_MIN` | ≥0 | 0 | 最少选几张。 |
| 28 | `SEL_MAX` | ≥0 | 0 | 最多选几张。 |
| 29 | `SEL_COUNT` | ≥0 | 0 | 已选几张。 |
| 30 | `SEL_FLAGS` | `SelFlag` | 0 | 选卡的标志。 |
| 31 | `EVENT_ID` | 编号（`event`） | 0 | 当前事件。 |
| 32 | `EVENT_PAGE_KEY` | 编号（`event_page`） | 0 | 事件的页面。 |
| 33 | `EVENT_FLAGS` | `EventFlag` | 0 | 事件的标志。 |
| 34 | `REST_FLAGS` | `RestFlag` | 0 | 休息处的标志。 |
| 35 | `REWARD_FLAGS` | `RewardFlag` | 0 | 奖励界面的标志。 |
| 36 | `SHOP_FLAGS` | `ShopFlag` | 0 | 商店的标志。 |
| 37 | `TREASURE_PHASE` | `TreasurePhase` | 0 | 宝箱房的阶段。 |
| 38 | `CARD_REWARD_FLAGS` | `CardRewardFlag` | 0 | 卡牌奖励的标志。 |
| 39 | `BUNDLE_FLAGS` | `BundleFlag` | 0 | 卡包选择的标志。 |
| 40 | `CONFIRM_KEY` | 编号（`confirm_key`） | 0 | 是/否决策的问题。 |
| 41 | `CRYSTAL_DIVINATIONS` | ≥0 | 0 | 水晶球剩余的占卜次数。 |
| 42 | `CRYSTAL_TOOL` | 编号（`enum:CrystalSphereToolType`） | 0 | 水晶球当前的工具。 |
| 43 | `PLAYERS_ALIVE` | 0–4 | – | 存活玩家数。 |
| 44 | `COMBATS_WON` | ≥0 | 0 | 本局赢得的战斗数。 |
| 45 | `ELITES_WON` | ≥0 | 0 | 赢得的精英战数。 |
| 46 | `BOSSES_WON` | ≥0 | 0 | 赢得的首领战数。 |
| 47 | `LAST_WON_ROOM_TYPE` | 编号（`enum:RoomType`） | 0 | 上一场获胜战斗的房间类型。 |
| 48 | `LAST_WON_TOTAL_FLOOR` | ≥0 | −1 | 上一场获胜战斗的层数。 |
| 49 | `TERMINAL_REASON` | `TerminalReason` | 0 | 对局结束原因，仅在 TERMINAL 中。 |
| 50 | `ABORT_REASON` | 0–10 | 0 | 中止的内部原因，仅在 TERMINAL 中：1 开局失败，2 游戏任务出错，3 动作出错，4 界面处理出错，5 玩家程序出错，6 无进展，7 死循环，8 严格检查失败，9 存档出现不允许的变化，10 游戏端错误。网络看不到它。 |
| 51 | `POLICY_DECISIONS` | ≥0 | 0 | 由玩家程序回答的决策数，仅在 TERMINAL 中。 |
| 52 | `SEAT_SCREEN0` | `Kind` | 0 | 座位 0 所在的界面。仅多人。行动座位等于本帧的 `KIND`；0 = 已准备进入下一幕。 |
| 53 | `SEAT_SCREEN1` | `Kind` | 0 | 座位 1，同上。 |
| 54 | `SEAT_SCREEN2` | `Kind` | 0 | 座位 2，同上。 |
| 55 | `SEAT_SCREEN3` | `Kind` | 0 | 座位 3，同上。 |
| 56 | `SEAT_STATUS0` | `SeatStatus` | 0 | 座位 0 已完成的事。仅多人。 |
| 57 | `SEAT_STATUS1` | `SeatStatus` | 0 | 座位 1，同上。 |
| 58 | `SEAT_STATUS2` | `SeatStatus` | 0 | 座位 2，同上。 |
| 59 | `SEAT_STATUS3` | `SeatStatus` | 0 | 座位 3，同上。 |
| 60 | `SEL_ENCHANT_ID` | 编号（`enchantment`） | 0 | `DECK_ENCHANT` 时要施加的附魔。 |
| 61 | `SEL_ENCHANT_AMOUNT` | ≥0 | 0 | 该附魔的数值。 |
| 62 | `ACT_DOMINION` | `ActDominion` | 0 | 生效的支配：战斗中取战斗的，否则取整局的。13 = 未知支配。 |
| 63 | `ACT_DOMINION_FLAGS` | `ActDominionFlag` | 0 | 支配的标志。 |

`Kind`: 0 `NONE`, 1 `MAP`, 2 `COMBAT`, 3 `CARD_SELECT`, 4 `REWARD`, 5 `CARD_REWARD`, 6 `EVENT`, 7 `SHOP`, 8 `REST`, 9 `TREASURE`, 10 `CONFIRM`, 11 `BUNDLE`, 12 `CRYSTAL`, 13 `TERMINAL`.

`CardSelectSub`: 1 `SIMPLE_GRID`, 2 `SIMPLE_GRID_REWARDS`, 3 `COMBAT_PILE`, 4 `HAND`, 5 `HAND_DISCARD`, 6 `HAND_UPGRADE`, 7 `DECK_UPGRADE`, 8 `DECK_TRANSFORM`, 9 `DECK_ENCHANT`, 10 `DECK_REMOVAL`, 11 `DECK_GENERIC`, 12 `CHOOSE_A_CARD`.

`TreasurePhase`: 1 `CHEST`, 2 `RELIC`.

`RefCategory`: 0 `UNKNOWN`, 1 `CARD`, 2 `RELIC`, 3 `POTION`, 4 `POWER`, 5 `ENCHANTMENT`, 6 `AFFLICTION`, 7 `ORB`, 8 `MONSTER`, 9 `EVENT`.

`TerminalReason`: 0 `NONE`, 1 `WIN`, 2 `DEATH`, 3 `DECISION_CAP`, 4 `COMBAT_TURN_CAP`, 5 `OTHER_TRUNCATION`, 6 `ABORTED`.

`ActDominion`: 0 `NONE`, 1 `AEONGLASS`, 2 `CEREMONIAL_BEAST`, 3 `INSATIABLE`, 4 `KAISER_CRAB`, 5 `KIN`, 6 `KNOWLEDGE_DEMON`, 7 `LAGAVULIN_MATRIARCH`, 8 `QUEEN`, 9 `SOUL_FYSH`, 10 `TEST_SUBJECT`, 11 `VANTOM`, 12 `WATERFALL_GIANT`, 13 `UNKNOWN`.

`SelFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `CAN_SKIP` | 可以什么都不选。 |
| 1 | 2 | `CANCELABLE` | 可以取消。 |
| 2 | 4 | `MANUAL_CONFIRM` | 需要手动确认。 |
| 3 | 8 | `UNPOWERED_PREVIEWS` | 卡牌数字不计能力加成。 |
| 4 | 16 | `PRETEND_PLAYABLE` | 卡牌按可打出的样子显示。 |
| 5 | 32 | `UPGRADE_PREVIEW` | 有 `PREVIEW` 行。 |

`EventFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `SHARED` | 全队共同投票的事件。 |
| 1 | 2 | `ANCIENT` | 事件是先古之民。 |
| 2 | 4 | `FINISHED` | 事件已结束，只剩 `PROCEED`，没有 OPTIONS 行。 |

`RestFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `HAS_OPTIONS` | 至少有一个可选项。 |
| 1 | 2 | `CHOSEN` | 已在此使用过至少一个选项。 |

`RewardFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `NO_SKIP` | 不能放弃奖励。 |

`ShopFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `FAKE_MERCHANT` | 这是假商人的商店。 |

`CardRewardFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `CAN_SKIP` | 可以跳过。 |
| 1 | 2 | `CAN_REROLL` | 可以重掷。 |

`BundleFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `CAN_SKIP` | 可以跳过。 |

`SeatStatus`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `PROCEEDED` | 已离开房间。 |
| 1 | 2 | `VOTED_MAP` | 已投票选择地图节点。 |
| 2 | 4 | `ACT_READY` | 已准备进入下一幕。 |
| 3 | 8 | `VOTED_SHARED_EVENT` | 已对共同事件的当前页投票。 |
| 4 | 16 | `VOTED_TREASURE` | 已对宝箱遗物投票。 |
| 5 | 32 | `REST_DONE` | 已完成休息处的选择。 |

座位状态在进入房间时清零，事件投票在换页时也清零。

`ActDominionFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `IS_DREAD_RUN` | 游戏模式为 Dread。 |
| 1 | 2 | `ACTIVE_IN_COMBAT` | 当前战斗有支配。 |
| 2 | 4 | `ACTIVE_IN_RUN` | 本局有支配。 |
| 3 | 8 | `CLEARED_FOR_BOSS` | Dread 局，没有生效的支配，且当前房间是首领。 |
| 4 | 16 | `IS_ENEMY_BUFF_DOMINION` | 支配为 2、4、10、11 或 12。 |
| 5 | 32 | `IS_PLAYER_DEBUFF_DOMINION` | 支配为 1、3、5、6、7、8 或 9。 |
| 6 | 64 | `HAS_SLIPPERY_DOMINION` | 支配为 `VANTOM`。 |
| 7 | 128 | `HAS_EXPLOSIVE_DOMINION` | 支配为 `WATERFALL_GIANT`。 |

## 基本表

### 0 SEATS

每个座位一行，按座位顺序。除非注明，非战斗时战斗相关的列都是 0。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | 座位，等于行号。 |
| 1 | `CHARACTER_ID` | 编号（`character`） | – | 角色。 |
| 2 | `CREATURE_ROW` | CREATURES 行 | −1 | 玩家对应的生物；非战斗时 −1。 |
| 3 | `PRIVATE_VISIBLE` | 1 | – | 该座位的私有信息可见；`TEAM` 下总是 1。 |
| 4 | `ALIVE` | 0/1 | – | 玩家存活。 |
| 5 | `HP` | ≥0 | – | 当前生命。 |
| 6 | `MAX_HP` | ≥0 | – | 最大生命。 |
| 7 | `BLOCK` | ≥0 | 0 | 当前格挡。 |
| 8 | `GOLD` | ≥0 | – | 金币。 |
| 9 | `POTION_SLOTS` | ≥0 | – | 药水栏总数，含空位。 |
| 10 | `ENERGY` | ≥0 | −1 | 当前能量；非战斗时 −1。 |
| 11 | `MAX_ENERGY` | ≥0 | – | 每回合能量；战斗中为各种修正之后的值，非战斗时为基础值。 |
| 12 | `STARS` | ≥0 | 0 | 当前星星。 |
| 13 | `ORB_CAPACITY` | 0–10 | 0 | 充能球栏位数。 |
| 14 | `HAND_COUNT` | ≥0 | 0 | 手牌数。 |
| 15 | `DRAW_COUNT` | ≥0 | 0 | 抽牌堆张数。 |
| 16 | `DISCARD_COUNT` | ≥0 | 0 | 弃牌堆张数。 |
| 17 | `EXHAUST_COUNT` | ≥0 | 0 | 消耗堆张数。 |
| 18 | `DECK_COUNT` | ≥0 | – | 永久牌组张数。 |
| 19 | `READY_TO_END_TURN` | 0/1 | 0 | 已结束回合。 |
| 20 | `TURN_NUMBER` | ≥0 | 0 | 本场战斗中该玩家自己的回合数。 |
| 21 | `ARROW_SLOTS` | ≥0 | 0 | 箭的栏位数。 |
| 22 | `ARROWS_AVAILABLE` | ≥0 | 0 | 可射出的箭数。 |
| 23 | `MELODY_BITS` | 第 0–2 位 | 0 | 角色 `FOOL`：旋律中已打出 1 Wah、2 Cho、4 Ki。 |
| 24 | `CARDS_PLAYED_TURN` | ≥0 | 0 | 本回合打出的卡牌数；重放的额外打出不计。仍在结算的卡（例如正在进行它的选牌）尚未计入。 |
| 25 | `ATTACKS_PLAYED_TURN` | ≥0 | 0 | 其中的攻击数。 |
| 26 | `SKILLS_PLAYED_TURN` | ≥0 | 0 | 其中的技能数。 |
| 27 | `POWERS_PLAYED_TURN` | ≥0 | 0 | 其中的能力牌数。 |
| 28 | `CARDS_DRAWN_TURN` | ≥0 | 0 | 本回合抽牌数。 |
| 29 | `ENERGY_SPENT_TURN` | ≥0 | 0 | 本回合花费的能量。 |
| 30 | `STARS_GAINED_TURN` | ≥0 | 0 | 本回合获得的星星，不减去损失。 |
| 31 | `HP_LOSS_EVENTS_COMBAT` | ≥0 | 0 | 本场战斗中伤害穿过格挡的次数。 |

### 1 CARDS

行的顺序：按区 `HAND`、`DRAW`、`DISCARD`、`EXHAUST`、`PLAY`、`DECK`、`CHOICE`，再是 `PREVIEW` 和 `OFFER`；同一区内按座位。

- `HAND`、`PLAY`：每张卡一行，按次序。
- `DRAW`：先列位置已知的卡（从顶部数起，0 是下一张抽到的），其余合并列出。
- `DISCARD`、`EXHAUST`、`DECK` 以及 `DRAW` 中位置未知的部分：**合并**。相同的卡合成一行，数量写在 `COUNT`，按内容排序（见末尾的规则），这样也隐藏了顺序。`DECK` 只在非战斗时列出。
- `CHOICE`：选卡界面的卡。来自牌堆的按牌堆的方式合并，其他每张一行。
- `PREVIEW`：某张 `CHOICE` 卡处理后的样子。
- `OFFER`：奖励、商店、事件选项或卡包里的卡。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `ZONE` | `Zone` | – | 卡牌所在区。 |
| 1 | `SEAT` | 0–3 | – | 拥有者，或正在选择的座位。 |
| 2 | `POS` | ≥0 | −1 | 在区内的位置；合并行和 `PREVIEW` 为 −1。`CHOICE`：来自手牌时为手牌位置，否则为候选序号。`OFFER`：选项序号；卡包中为包内序号。 |
| 3 | `COUNT` | ≥1 | – | 本行包含的相同卡牌数。 |
| 4 | `CARD_ID` | 编号（`card`） | – | 哪张卡。 |
| 5 | `UPGRADE_LEVEL` | ≥0 | 0 | 升级等级。 |
| 6 | `ENERGY_COST` | 任意 | 0 | 计入全部修正后的当前费用；X 费为 0（见 `COSTS_X`）。没有费用的卡可能为负。 |
| 7 | `COST_FLAGS` | `CostFlag` | 0 | 费用标志。 |
| 8 | `ENERGY_COST_COLOR` | 编号（`enum:CardCostColor`） | 0 | 费用显示的颜色；仅 `HAND`。 |
| 9 | `STAR_COST` | ≥0 | −1 | 星星费用；星星 X 费为 0（见 `STAR_X`）。 |
| 10 | `STAR_COST_COLOR` | 编号（`enum:CardCostColor`） | 0 | 星星费用的颜色；仅 `HAND`。 |
| 11 | `KEYWORD_BITS` | 第 0–6 位 | 0 | 卡牌当前的关键词：1 Exhaust、2 Ethereal、4 Innate、8 Unplayable、16 Retain、32 Sly、64 Eternal。 |
| 12 | `ENCHANT_ID` | 编号（`enchantment`） | 0 | 附魔。 |
| 13 | `ENCHANT_AMOUNT` | ≥0 | −1 | 附魔的数值；没有附魔，或不显示数值且数值不大于 0 时为 −1。 |
| 14 | `ENCHANT_STATUS` | 编号（`enum:EnchantmentStatus`） | 0 | 附魔是否有效。 |
| 15 | `AFFLICTION_ID` | 编号（`affliction`） | 0 | 苦痛。 |
| 16 | `AFFLICTION_AMOUNT` | ≥0 | 0 | 苦痛的数值。 |
| 17 | `REPLAY_COUNT` | ≥0 | 0 | 卡牌自带的额外打出次数，含附魔。 |
| 18 | `HAND_FLAGS` | `HandFlag`, `Calc6HandFlag` | 0 | 手牌标志；仅 `HAND`。 |
| 19 | `UNPLAYABLE_REASON` | 原始数值 | 0 | 仅 `HAND`。不能打出的原因：游戏自己的标志值，原样传递。请从你自己的游戏中取得。 |
| 20 | `VAR_OFF` | VARS 行 | −1 | 该卡的第一行 VARS。 |
| 21 | `VAR_CNT` | ≥0 | 0 | VARS 行数。 |
| 22 | `LINK_ROW` | CARDS 行 | −1 | `CHOICE`：该卡在牌堆或手牌中的行。`PREVIEW`：所属的 `CHOICE` 行。 |
| 23 | `AUX` | 见说明 | −1 | `CHOICE`：来源牌堆，编号（`enum:PileType`），0 = 无。`OFFER`：卡包序号，不是卡包为 −1。其他区为 −1。 |
| 24 | `SEL_COUNT` | ≥0 | 0 | `CHOICE`：本行已选的张数。 |

`Zone`: 0 `NONE`, 1 `HAND`, 2 `DRAW`, 3 `DISCARD`, 4 `EXHAUST`, 5 `PLAY`, 6 `DECK`, 7 `CHOICE`, 8 `OFFER`, 9 `PREVIEW`.

`CostFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `COSTS_X` | 花费全部能量（X）。 |
| 1 | 2 | `COST_JUST_UPGRADED` | 能量费用因正在预览的升级而改变；偶尔也出现在真实卡牌上。 |
| 2 | 4 | `STAR_X` | 花费全部星星。 |
| 3 | 8 | `STAR_JUST_UPGRADED` | 星星费用因正在预览的升级而改变；偶尔也出现在真实卡牌上。 |
| 4 | 16 | `STAR_VISIBLE` | 卡面显示星星费用。 |

`HandFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `CAN_PLAY` | 现在可以打出。座位已结束回合或暂时没有目标时也会设置；能做什么只以 ACTIONS 为准。 |
| 1 | 2 | `GLOW_GOLD` | 卡牌发金光（额外条件已满足）。 |
| 2 | 4 | `GLOW_RED` | 卡牌发红光。 |
| 3 | 8 | `UNPLAYABLE_ICON` | 不能打出，且原因中不包括能量或星星不足。 |

`Calc6HandFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 4 | 16 | `ORB_LETHAL_FIRST_STEP` | 充能球搜索（见 TURN_CALC6）中，某个最短的获胜序列以此卡开头；没有能获胜的序列时，取最短的能杀死任一敌人的序列。 |
| 5 | 32 | `ORB_OVERFLOWS_DARK_NONLETHAL` | 它生成的充能球会挤出激发值大于 0 的黑暗充能球，却没有杀死敌人。 |
| 6 | 64 | `ORB_PROTECTS_DARK` | `CAPACITOR` 或 `MODDED`：先打出它可以让上述溢出少损失黑暗充能球。仅在栏位少于 10 且没有能获胜的充能球序列时。 |
| 7 | 128 | `ORB_LOOP_SLOT0_UPGRADE` | 拥有 `LOOP_POWER` 或 `GOLD_PLATED_CABLES` 时：打出后原本不是黑暗的最前位变成黑暗充能球，且不激发黑暗充能球。 |

### 2 VARS

卡牌、能力、遗物、药水和选项上印出的数字。只有出现在文字中的数值变量才有行。能力的层数只有在图标上不显示时才有行。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 1, 4, 6, 7, 12 | – | 所属对象的表。 |
| 1 | `OWNER_ROW` | 行 | – | 所属对象的行。 |
| 2 | `TARGET_ROW` | CREATURES 行 | −1 | 计算该数字时的目标；−1 = 无目标。带目标的行只用于战斗中的手牌，且只用于数字与无目标行不同的变量。指向单个目标的卡：本帧中有 PLAY_CARD 动作的每个目标各一行。攻击全体或随机敌人的卡：每个可被命中的敌人各一行，即使这张卡现在不能打出，或正在进行选牌。附魔的变量没有这种行。 |
| 3 | `VAR_ID` | 编号（`var_name`） | – | 变量名。 |
| 4 | `SHOWN` | 任意 | – | 当前显示的数字，含全部修正。 |
| 5 | `BASE` | 任意 | – | 基础数字。 |
| 6 | `ENCHANTED` | 任意 | – | 只计附魔后的数字；卡牌以外等于 `BASE`。 |
| 7 | `FLAGS` | `VarFlag` | 0 | 标志。 |

`VarFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `JUST_UPGRADED` | 因正在预览的升级而改变。战斗中数字被提高的真实卡牌（如 `WITHER`）在任何区也会一直带有此标志。 |
| 1 | 2 | `LOCSTRING` | 选项文字中的数字；`SHOWN` = `BASE` = `ENCHANTED`。 |
| 2 | 4 | `ENCHANTMENT` | 属于附魔的文字。卡牌与附魔变量同名时，只保留卡牌的行。 |

### 3 CREATURES

只在战斗中。先是玩家一方（玩家和宠物），再是敌人，各按游戏中的顺序。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `KIND` | `CreatureKind` | – | 玩家、宠物或敌人。 |
| 1 | `SEAT` | 0–3 | −1 | 玩家或宠物主人的座位；敌人为 −1。 |
| 2 | `POS` | ≥0 | – | 在本方的位置。 |
| 3 | `MODEL_ID` | 编号（`character` 或 `monster`） | – | 玩家为角色，其他为怪物。 |
| 4 | `HP` | ≥0 | −1 | 当前生命；隐藏或近似无限时为 −1。 |
| 5 | `MAX_HP` | ≥0 | −1 | 最大生命，规则相同（非玩家达到 9999 即视为隐藏）。 |
| 6 | `HP_DISPLAY` | 编号（`enum:HpDisplay`） | – | 生命条的显示方式。 |
| 7 | `BLOCK` | ≥0 | 0 | 当前格挡。 |
| 8 | `ALIVE` | 0/1 | – | 存活。 |
| 9 | `HITTABLE` | 0/1 | – | 现在可以被命中。 |
| 10 | `SLOT_ID` | 编号（`slot_name`） | 0 | 在遭遇中的命名位置。 |
| 11 | `POWER_OFF` | POWERS 行 | −1 | 第一个能力。 |
| 12 | `POWER_CNT` | ≥0 | 0 | 能力数。 |
| 13 | `INTENT_OFF` | INTENTS 行 | −1 | 第一个意图。 |
| 14 | `INTENT_CNT` | ≥0 | 0 | 意图数。 |
| 15 | `POISON_NEXT_TURN` | ≥0 | 0 | 下个回合开始时的中毒伤害。 |

`CreatureKind`: 1 `PLAYER`, 2 `PET`, 3 `ENEMY`.

### 4 POWERS

可见的能力，按生物排列，按显示顺序。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 拥有者。 |
| 1 | `POWER_ID` | 编号（`power`） | – | 哪个能力。 |
| 2 | `AMOUNT` | 任意 | 0 | 显示的数字；不叠层的能力为 0。 |
| 3 | `STACK_TYPE` | 编号（`enum:PowerStackType`） | – | 是否叠层。 |
| 4 | `TYPE_NOW` | 编号（`enum:PowerType`） | – | 按当前数值是增益还是减益。 |
| 5 | `APPLIER_ROW` | CREATURES 行 | −1 | 施加者。 |
| 6 | `VISIBLE_MASK` | 第 0–3 位 | – | 第 s 位：座位 s 能看到。 |
| 7 | `VAR_OFF` | VARS 行 | −1 | 第一行 VARS。 |
| 8 | `VAR_CNT` | ≥0 | 0 | VARS 行数。 |
| 9 | `ORDER` | ≥0 | – | 在拥有者的能力中的位置。 |

### 5 INTENTS

存活敌人显示的意图，也包括会复活的已死敌人。敌方回合中，已开始行动的敌人不再列出。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 敌人。 |
| 1 | `IDX` | ≥0 | – | 在该行动中的序号。 |
| 2 | `INTENT_TYPE` | 编号（`enum:IntentType`） | – | 意图类型。 |
| 3 | `HITS` | ≥1 | 0 | 攻击次数；非攻击为 0。 |
| 4 | `CARD_COUNT` | ≥0 | 0 | 将加入的状态牌数。 |
| 5 | `DMG_SEAT0` | ≥0 | −1 | 对座位 0 每次攻击的伤害，含全部修正，未减格挡；非攻击或没有该座位时为 −1。 |
| 6 | `DMG_SEAT1` | ≥0 | −1 | 座位 1，同上。 |
| 7 | `DMG_SEAT2` | ≥0 | −1 | 座位 2，同上。 |
| 8 | `DMG_SEAT3` | ≥0 | −1 | 座位 3，同上。 |
| 9 | `FLAGS` | `IntentFlag` | 0 | 标志。 |

`IntentFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `HAS_TIP` | 游戏对该意图显示说明。 |

### 6 RELICS

先是各座位拥有的遗物，按遗物栏顺序；再是待选的遗物。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | 拥有者，或可获得它的座位。 |
| 1 | `ZONE` | `ItemZone` | – | 已拥有或待选。 |
| 2 | `POS` | ≥0 | – | 在遗物栏的位置；待选时为选项序号，同一选项的多个遗物相同。 |
| 3 | `RELIC_ID` | 编号（`relic`） | – | 哪个遗物。 |
| 4 | `COUNTER` | ≥0 | −1 | 显示的计数；不显示时为 −1。 |
| 5 | `STATUS` | 编号（`enum:RelicStatus`） | – | 显示的状态。 |
| 6 | `FLAGS` | `RelicFlag` | 0 | 标志。 |
| 7 | `VAR_OFF` | VARS 行 | −1 | 第一行 VARS。 |
| 8 | `VAR_CNT` | ≥0 | 0 | VARS 行数。 |

`ItemZone`: 1 `OWNED`, 2 `OFFER`.

`RelicFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `USED_UP` | 已用尽。 |
| 1 | 2 | `WAX` | 蜡制遗物。 |
| 2 | 4 | `MELTED` | 已融化。 |
| 3 | 8 | `TRIGGER_ARMED` | 战斗中，每回合一次或每场战斗一次的效果尚未触发。用于 `DEMON_TONGUE`、`MINI_REGENT`、`REGALITE`、`RUINED_HELMET`、`PERMAFROST`、`CONDUCTORS_BATON`、`LAVA_LAMP`、`MUSIC_BOX`、`CENTENNIAL_PUZZLE`；`VENERABLE_TEA_SET` 和 `FAKE_VENERABLE_TEA_SET` 则在下一场战斗的能量待发放时设置。 |

### 7 POTIONS

只列有药水的栏位，按座位和栏位；再是待选的药水。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | 拥有者，或可获得它的座位。 |
| 1 | `ZONE` | `ItemZone` | – | 已拥有或待选。 |
| 2 | `SLOT` | ≥0 | – | 药水栏位；待选时为选项序号。 |
| 3 | `POTION_ID` | 编号（`potion`） | – | 哪种药水。 |
| 4 | `FLAGS` | `PotionFlag` | 0 | 标志。 |
| 5 | `VAR_OFF` | VARS 行 | −1 | 第一行 VARS。 |
| 6 | `VAR_CNT` | ≥0 | 0 | VARS 行数。 |

`PotionFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `USABLE` | 本帧有使用它的 `USE_POTION` 动作。 |
| 1 | 2 | `DISCARDABLE` | 玩家当前可以使用或丢弃药水。选牌期间仍会设置，尽管 ACTIONS 中没有对应动作。 |
| 2 | 4 | `QUEUED` | 已提交使用，等待执行。 |

### 8 ORBS

按座位，最前面的充能球在先。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | 拥有者。 |
| 1 | `POS` | ≥0 | – | 位置；0 最先被激发。 |
| 2 | `ORB_ID` | 编号（`orb`） | – | 哪种充能球。 |
| 3 | `PASSIVE` | ≥0 | – | 当前的被动值。 |
| 4 | `EVOKE` | ≥0 | – | 当前的激发值。 |

### 9 ARROWS

按座位和栏位。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `SEAT` | 0–3 | – | 拥有者。 |
| 1 | `SLOT` | ≥0 | – | 箭的序号。 |
| 2 | `STATUS` | 编号（`enum:ArrowStatus`） | – | 可用、已射出或已损毁。 |

### 10 MAP_NODES

当前一幕的地图，按行、列排序；首领和第二个首领排在最后。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `ROW` | ≥0 | – | 地图行，越靠近首领越大。 |
| 1 | `COL` | ≥0 | – | 地图列。 |
| 2 | `POINT_TYPE` | 编号（`enum:MapPointType`） | – | 节点图标；Unknown 即“?”节点。 |
| 3 | `STATE` | `MapNodeState` | 0 | 状态。`REACHABLE` = 下一步可走的节点；多个状态同时成立时依次取：当前、已访问、可到达。 |
| 4 | `RESOLVED_ROOM` | 编号（`enum:RoomType`） | 0 | 已访问的“?”节点实际是什么房间。 |
| 5 | `FLAGS` | `MapNodeFlag` | 0 | 标志。 |

`MapNodeState`: 0 `NORMAL`, 1 `REACHABLE`, 2 `VISITED`, 3 `CURRENT`.

`MapNodeFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `QUEST` | 有任务标记。 |
| 1 | 2 | `BOSS` | 首领节点。 |
| 2 | 4 | `SECOND_BOSS` | 第二个首领节点。 |
| 3 | 8 | `START` | 起点。 |
| 4 | 16 | `VOTE_SEAT0` | 座位 0 投了它。 |
| 5 | 32 | `VOTE_SEAT1` | 座位 1 投了它。 |
| 6 | 64 | `VOTE_SEAT2` | 座位 2 投了它。 |
| 7 | 128 | `VOTE_SEAT3` | 座位 3 投了它。 |

### 11 MAP_EDGES

路径，按两列排序。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `FROM_NODE_ROW` | MAP_NODES 行 | – | 前一个节点。 |
| 1 | `TO_NODE_ROW` | MAP_NODES 行 | – | 后一个节点。 |

### 12 OPTIONS

当前界面的按钮，按界面顺序。用到哪些列取决于 `KIND`：

| `KIND` | 内容 |
|---|---|
| `EVENT_OPTION` | `KEY_ID`（`event_option_key`）；提供的遗物在 `REF_TABLE`/`REF_ROW`；提到的遗物、卡牌和其他对象都在 REFS |
| `REST_OPTION` | `KEY_ID`（`rest_option`）；禁用时 `LOCKED`；治疗的实际数值在 VARS |
| `REWARD_ITEM` | `KEY_ID`（`enum:RewardType`）；金币在 `AMOUNT`；药水、遗物或特殊卡在 `REF_ROW`；未打开的卡牌奖励不透露内容；已领取的没有行；没有空药水栏时药水为 `LOCKED` |
| `SHOP_ENTRY` | `KEY_ID`（`shop_section`）；`PRICE`；商品在 `REF_ROW`。已售出的商品仍保留一行：`PRICE` 为 −1，无 `STOCKED`，无 `REF_ROW`；此时 `AFFORDABLE` 和 `ON_SALE` 没有意义。买不起的商品没有动作，但不标 `LOCKED` |
| `CARD_REWARD_ALT` | `KEY_ID`（`card_reward_alt`）：跳过、重掷等。卡牌本身是 CARDS 的 `OFFER` 行 |
| `TREASURE_RELIC` | `KEY_ID` 为 0；遗物在 `REF_ROW` |
| `BUNDLE` | `KEY_ID` 为 0；`GROUP`；其中的卡在 REFS |
| `CONFIRM_CHOICE` | 第 0 行为 NO，第 1 行为 YES（`confirm_key`） |

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `KIND` | `OptionKind` | – | 选项类型。 |
| 1 | `SEAT` | 0–3 | – | 正在选择的座位。 |
| 2 | `POS` | ≥0 | – | 按钮在界面上的原始序号。 |
| 3 | `KEY_ID` | 编号，见上表 | 0 | 选项名称。 |
| 4 | `FLAGS` | `OptionFlag` | 0 | 标志。 |
| 5 | `PRICE` | 金币 | −1 | 价格；非商品或已售出为 −1。 |
| 6 | `AMOUNT` | 金币 | −1 | 奖励的金币数。 |
| 7 | `REF_TABLE` | 1, 6, 7 | −1 | 所提供对象的表。 |
| 8 | `REF_ROW` | 行 | −1 | 所提供对象的行。 |
| 9 | `GROUP` | ≥0 | −1 | 卡包序号。 |
| 10 | `VAR_OFF` | VARS 行 | −1 | 第一行 VARS。 |
| 11 | `VAR_CNT` | ≥0 | 0 | VARS 行数。 |
| 12 | `REF_OFF` | REFS 行 | −1 | 第一行 REFS。 |
| 13 | `REF_CNT` | ≥0 | 0 | REFS 行数。 |

`OptionKind`: 1 `EVENT_OPTION`, 2 `REST_OPTION`, 3 `REWARD_ITEM`, 4 `SHOP_ENTRY`, 5 `CARD_REWARD_ALT`, 6 `TREASURE_RELIC`, 7 `BUNDLE`, 8 `CONFIRM_CHOICE`.

`OptionFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `LOCKED` | 现在不能选。 |
| 1 | 2 | `LETHAL` | 游戏警告它会导致玩家死亡。我们的游戏端不为这种选项提供动作，尽管没有设置 `LOCKED`。 |
| 2 | 4 | `ON_SALE` | 打折的卡。 |
| 3 | 8 | `STOCKED` | 仍有货。 |
| 4 | 16 | `AFFORDABLE` | 该座位的金币足够。 |
| 5 | 32 | `IS_PROCEED` | 只是继续。 |
| 6 | 64 | `WAS_CHOSEN` | 在本事件中已选过。 |
| 7 | 128 | `VOTE_SEAT0` | 座位 0 投了它（事件、宝箱）。 |
| 8 | 256 | `VOTE_SEAT1` | 座位 1 投了它。 |
| 9 | 512 | `VOTE_SEAT2` | 座位 2 投了它。 |
| 10 | 1024 | `VOTE_SEAT3` | 座位 3 投了它。 |

### 13 REFS

选项涉及的对象。事件选项依次为：遗物、卡牌、其他。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 12 | – | 总是 OPTIONS。 |
| 1 | `OWNER_ROW` | OPTIONS 行 | – | 选项。 |
| 2 | `CATEGORY` | `RefCategory` | – | 对象类型。 |
| 3 | `VOCAB_ID` | 该类别的编号 | – | 对象。 |
| 4 | `ENT_TABLE` | 1, 6, 7 | −1 | 详细内容所在的表（`OFFER` 行）。 |
| 5 | `ENT_ROW` | 行 | −1 | 详细内容所在的行。 |

### 14 CELLS

水晶球棋盘，先按 `Y`，再按 `X`。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `X` | ≥0 | – | 列。 |
| 1 | `Y` | ≥0 | – | 行。 |
| 2 | `HIDDEN` | 0/1 | – | 仍被遮住。 |
| 3 | `ITEM_TYPE` | 编号（`enum:CrystalSphereItemType`）或 −1 | 0 | 已揭开格子里的物品；0 = 空；−1 = 被遮住。 |
| 4 | `ITEM_GOOD` | 0/1 | −1 | 物品是好的；被遮住或为空时 −1。 |
| 5 | `ITEM_IDX` | ≥0 | −1 | 物品序号；同一物品的格子相同。 |

### 15 ACTIONS

所有合法动作。行号就是 STEP 里要回的值。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `VERB` | `Verb` | – | 做什么。 |
| 1 | `SEAT` | 0–3 | – | 由谁做。 |
| 2 | `SRC_TABLE` | 表号 | −1 | 所用对象的表。 |
| 3 | `SRC_ROW` | 行 | −1 | 所用对象的行。 |
| 4 | `TGT_ROW` | CREATURES 行 | −1 | 目标。 |
| 5 | `AUX` | 见下表 | 0 | 附加信息。 |
| 6 | `FLAGS` | 0 | 0 | 总是 0。 |

`Verb`:

| 值 | 名称 | 含义 |
|---|---|---|
| 0 | `INVALID` | 从不发送。 |
| 1 | `END_TURN` | 结束回合；无来源。 |
| 2 | `UNDO_END_TURN` | 撤销结束回合；使用本重置标志时从不提供。 |
| 3 | `PLAY_CARD` | 来源：`HAND` 卡。目标：指向单个敌人的卡为敌人，指向队友的卡为另一名存活玩家，否则 −1。 |
| 4 | `USE_POTION` | 来源：拥有的药水。战斗中目标为敌人或玩家（药水需要目标时），否则 −1；非战斗时 −1。 |
| 5 | `DISCARD_POTION` | 来源：拥有的药水。非战斗时也提供。 |
| 6 | `TRAVEL` | 来源：MAP_NODES 行。 |
| 7 | `SELECT_CARD` | 选取某 `CHOICE` 行中的一张。 |
| 8 | `CONFIRM_SELECTION` | 完成选卡；选够 `SEL_MIN` 后提供。 |
| 9 | `CANCEL` | 取消选卡。 |
| 10 | `SKIP` | 什么都不拿：尚未选取的选卡、单人宝箱、卡包。 |
| 11 | `CHOOSE_OPTION` | 来源：OPTIONS 行。`AUX`：休息选项 `MEND` 为被治疗的座位（其他每个座位各一个动作），否则 0。 |
| 12 | `PICK_OFFER_CARD` | 拿取卡牌奖励中的一张；来源：`OFFER` 卡。 |
| 13 | `PROCEED` | 离开奖励、商店、休息处、已结束的事件或宝箱。 |
| 14 | `OPEN_CHEST` | 打开宝箱。 |
| 15 | `CRYSTAL_CLICK` | 来源：CELLS 行。`AUX`：工具，编号（`enum:CrystalSphereToolType`）。 |

## 附加表

### 16 FORECAST

每个存活或会复活、且尚未开始行动的敌人，在当前显示的行动之后两个回合会做什么，依据其固定的行动模式推算。两个回合分别是 `AHEAD` 为 1 和 2 的行。下一步不确定时，每个候选行动各有一组行。行按敌人、`AHEAD`、`CAND`、`IDX` 排列。也包括当前行动没有意图或意图隐藏的敌人。

- 伤害按现在的能力计算，必然发生的变化除外（逐次增加的攻击次数、每回合获得的力量、`STEAM_ERUPTION_POWER` 的爆炸）。
- 随机选择时，概率 = 权重 ÷ 允许行动的权重之和；允许与否遵循怪物的重复和冷却规则，并沿模拟的历史推进；舍入到万分之一（四舍六入五成双）。
- 无法判断时（隐藏意图、没有已知后续、候选超过 6 个）只有一行：`CLASS` 为 `UNKNOWN`，标志 `NO_INTENTS`，伤害 −1，`CAND`、`N_CAND`、`PROB` 为 0，`MOVE_ORD` 为 −1。`SHOWN_ORD` 仍然填写。`AHEAD` 1 未知时，`AHEAD` 2 也未知。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 敌人。 |
| 1 | `IDX` | ≥0 | 0 | 在该行动中的序号。 |
| 2 | `INTENT_TYPE` | 编号（`enum:IntentType`） | 0 | 意图类型。 |
| 3 | `HITS` | ≥1 | 0 | 攻击次数；非攻击为 0。 |
| 4 | `CARD_COUNT` | ≥0 | 0 | 将加入的状态牌数。 |
| 5 | `DMG_SEAT0` | ≥0 | −1 | 对座位 0 每次攻击的伤害，未减格挡。 |
| 6 | `DMG_SEAT1` | ≥0 | −1 | 座位 1，同上。 |
| 7 | `DMG_SEAT2` | ≥0 | −1 | 座位 2，同上。 |
| 8 | `DMG_SEAT3` | ≥0 | −1 | 座位 3，同上。 |
| 9 | `FLAGS` | `ForecastFlag` | 0 | 标志。 |
| 10 | `AHEAD` | 1, 2 | – | 当前显示的行动之后第几个敌方回合。 |
| 11 | `CAND` | 0–5 | 0 | 候选行动的序号，按首次出现的次序。 |
| 12 | `N_CAND` | 1–6 | 0 | 候选行动数。 |
| 13 | `CLASS` | `ForecastClass` | – | 该行动的确定程度。 |
| 14 | `PROB` | 0–10000 | 0 | 该候选的概率；唯一候选为 10000。各自单独取整，因此总和可能是 9999 或 10001。 |
| 15 | `MOVE_ORD` | ≥0 | −1 | 在怪物全部状态列表中的位置；条件状态和随机状态也计入。列表之外的特殊行动（如被击晕）也为 −1。 |
| 16 | `SHOWN_ORD` | ≥0 | −1 | 当前显示的行动的位置。 |

`ForecastFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `HAS_TIP` | 同 INTENTS。 |
| 1 | 2 | `NO_INTENTS` | 该行动没有意图，或未知。 |
| 2 | 4 | `SAME_AS_SHOWN` | 与当前显示的行动相同。 |

`ForecastClass`:

| 值 | 名称 | 含义 |
|---|---|---|
| 0 | `FIXED` | 只有一个候选，直接到达。 |
| 1 | `CONDITIONAL` | 只有一个候选，但经过条件判断，或经过只有一种可能结果的随机选择。 |
| 2 | `RANDOM` | 有多个候选。 |
| 3 | `UNKNOWN` | 无法判断。 |

### 19 ROUTE

每个 `REACHABLE` 的地图节点一行：走到那里以后，前面有什么。路径沿 MAP_EDGES；没有后续的节点通向首领，首领通向第二个首领。战斗指图标为普通怪物或精英的节点；“?”节点不计。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | MAP_NODES 行 | – | 节点。 |
| 1 | `ROWS_TO_BOSS` | ≥0 | – | 从该节点到首领的最少步数（第二个首领节点以自身为终点）。 |
| 2 | `REST_DIST` | ≥0 | −1 | 到休息处的最少步数；本身是休息处为 0。 |
| 3 | `SHOP_DIST` | ≥0 | −1 | 到商店的最少步数；本身是商店为 0。 |
| 4 | `ELITES_TO_REST` | ≥0 | −1 | 到休息处途中最少的精英数，含本节点。 |
| 5 | `FIGHTS_TO_REST` | ≥0 | −1 | 到休息处途中最少的战斗数，含本节点。 |
| 6 | `ELITES_TO_BOSS` | ≥0 | – | 到首领途中最少的精英数，含本节点。 |
| 7 | `FIGHTS_TO_BOSS` | ≥0 | – | 到首领途中最少的战斗数，含本节点，不含首领。 |
| 8 | `N_REST` | ≥0 | 0 | 仍可到达的不同休息处数量，含本节点。 |
| 9 | `N_SHOP` | ≥0 | 0 | 商店，同上。 |
| 10 | `N_ELITE` | ≥0 | 0 | 精英，同上。 |
| 11 | `N_UNKNOWN` | ≥0 | 0 | “?”节点，同上。 |

### 20 STRUCT_REF

游戏只写在文字里、或存放在对象内部的信息。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 4, 6, 12 | – | 所属对象的表。 |
| 1 | `OWNER_ROW` | 行 | – | 所属对象的行。 |
| 2 | `ROLE` | `StructRefRole` | – | 信息的种类。 |
| 3 | `VOCAB_ID` | 编号，类别见下表 | – | 对象。 |
| 4 | `UPGRADE_LEVEL` | ≥0 | 0 | 升级等级，用于卡牌。 |
| 5 | `ENCHANT_ID` | 编号（`enchantment`） | 0 | 附魔，用于卡牌。 |
| 6 | `COUNT` | ≥1 | – | 相同对象的数量。 |

`StructRefRole`:

| 值 | 名称 | 含义 |
|---|---|---|
| 1 | `OPTION_CARD_TYPE` | 事件 `THE_FUTURE_OF_POTIONS` 的选项所奖励的卡牌类型，编号（`enum:CardType`）。 |
| 2 | `OPTION_CHARACTER` | 待选 `SEA_GLASS` 的角色，编号（`character`）。 |
| 3 | `RELIC_CHARACTER` | RELICS 中 `SEA_GLASS` 的角色，编号（`character`）。 |
| 4 | `POWER_CARD` | `SWIPE_POWER` 或 `NIGHTMARE_POWER` 所持的卡，编号（`card`）。 |
| 5 | `RELIC_STORED_CARD` | `PAELS_TOOTH` 中存放的卡，编号（`card`）。 |
| 6 | `EVENT_LOSE_RELIC` | 事件选项拿走的遗物，编号（`relic`）。事件为 `RELIC_TRADER`、`WUPPY_IN_TROUBLE`、`TEA_MASTER`、`THERMAE_NONUPEIPE`、`RANWID_THE_ELDER`。 |
| 7 | `EVENT_GAIN_RELIC` | 事件选项给予的遗物，编号（`relic`）；事件同上。 |

### 21 PUB_RUN

关于整局的一行，按计算座位填写。五个概率之和为 10000。

“?”节点的概率：怪物、精英、宝箱、商店依次取各自当前的概率，剩下的归事件。被排除的类型（例如所有可到达的“?”节点都只通向商店时的商店）为 0，其份额归事件；事件也被排除时归第一个允许的类型。从未完成过一局的存档，前三个“?”固定为事件、事件、怪物。舍入时保持总和不变（最大余数法）。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `REMOVALS_USED` | ≥0 | 0 | 已在商店删牌的次数。 |
| 1 | `NEXT_REMOVAL_PRICE` | 金币 | – | 下次删牌的价格，含全部修正。 |
| 2 | `ACT_NORMAL_VISITED` | ≥0 | 0 | 本幕进入过的普通战斗数。 |
| 3 | `ACT_ELITE_VISITED` | ≥0 | 0 | 本幕进入过的精英战数。 |
| 4 | `ACT_WEAK_POOL_LEN` | ≥0 | – | 本幕有几场普通战斗取自较弱的一组。 |
| 5 | `LAST_NORMAL_ENCOUNTER` | 编号（`encounter`） | 0 | 本幕上一场普通遭遇。 |
| 6 | `LAST_ELITE_ENCOUNTER` | 编号（`encounter`） | 0 | 本幕上一场精英遭遇。 |
| 7 | `UNK_PROB_MONSTER` | 0–10000 | – | 下一个“?”节点是怪物的概率。 |
| 8 | `UNK_PROB_ELITE` | 0–10000 | – | ……是精英。 |
| 9 | `UNK_PROB_TREASURE` | 0–10000 | – | ……是宝箱。 |
| 10 | `UNK_PROB_SHOP` | 0–10000 | – | ……是商店。 |
| 11 | `UNK_PROB_EVENT` | 0–10000 | – | ……是事件。 |

### 22 PUB_CARD_META

遗物或能力记住的卡牌。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_TABLE` | 4, 6 | – | POWERS 或 RELICS。 |
| 1 | `OWNER_ROW` | 行 | – | 所属对象的行。 |
| 2 | `ROLE` | `PubCardMetaRole` | – | 哪种记录。 |
| 3 | `CARD_ID` | 编号（`card`） | – | 卡牌。 |
| 4 | `UPGRADE_LEVEL` | ≥0 | 0 | 升级等级。 |
| 5 | `ENCHANT_ID` | 编号（`enchantment`） | 0 | 附魔。 |
| 6 | `ENCHANT_AMOUNT` | ≥0 | −1 | 附魔的数值。 |
| 7 | `ENERGY_COST` | ≥0 | −1 | 只计卡牌自身修正的费用；X 费、无费用或第 4 种为 −1。 |
| 8 | `BASE_DAMAGE` | ≥0 | −1 | 基础伤害；没有或第 4 种为 −1。 |
| 9 | `BASE_BLOCK` | ≥0 | −1 | 基础格挡；没有或第 4 种为 −1。 |
| 10 | `REPLAY_COUNT` | ≥0 | 0 | 自带的额外打出次数。 |
| 11 | `FLAGS` | `PubCardMetaFlag` | 0 | 标志。 |
| 12 | `COUNT` | ≥1 | – | 相同卡牌数。 |

`PubCardMetaRole`:

| 值 | 名称 | 含义 |
|---|---|---|
| 1 | `HISTORY_COURSE_ATTACK` | 遗物 `HISTORY_COURSE`：本回合最后完成的攻击（复制品除外）。 |
| 2 | `POWER_STOLEN_CARD` | `SWIPE_POWER`：被偷走的卡。 |
| 3 | `POWER_NIGHTMARE_CARD` | `NIGHTMARE_POWER`：选定的卡。 |
| 4 | `RELIC_STORED_CARD` | `PAELS_TOOTH`：存放的卡。 |

`PubCardMetaFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `COSTS_X` | 费用为 X。 |
| 1 | 2 | `STAR_X` | 星星费用为 X。 |
| 2 | 4 | `ENCHANT_SHOW_AMOUNT` | 附魔显示数值。 |
| 3 | 8 | `IS_AUTO_PLAY` | 该攻击是自动打出的。 |
| 4 | 16 | `HAS_EXHAUST` | 有消耗。 |

### 23 PUB_FOE_PASSIVE

每个存活敌人一行：不再出牌时它会受到的伤害。遗物和箭的数值属于行动座位；多个座位行动时属于座位 0（每座位帧中也一样，只有判断 `PARRYING_SHIELD` 用的格挡属于计算座位）。敌人现在不能被命中时伤害为 0。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 敌人。 |
| 1 | `END_TURN_PASSIVE_DMG` | ≥0 | 0 | 本回合结束时来自 `STONE_CALENDAR`、`SCREAMING_FLAGON`（手牌为空）、剩 1 回合的 `THE_BOMB_POWER` 的伤害；仅当恰好一个敌人可被命中时，再加 `OBSIDIAN_VICE`（按手牌数）和 `PARRYING_SHIELD`（格挡加回合结束格挡达到其阈值时）。 |
| 2 | `NEXT_TURN_START_DMG` | ≥0 | 0 | 下个玩家回合开始时来自 `MERCURY_HOURGLASS`、`MR_STRUGGLES`、`ROLLING_BOULDER_POWER`、`GOD_BYRD_POWER` 的伤害。 |
| 3 | `STUCK_ARROWS` | ≥0 | 0 | 该玩家卡在敌人身上的箭（`IMPALED_POWER`）。这是箭的数量，不是 `IMPALED_POWER` 的 `AMOUNT`。 |
| 4 | `FLAGS` | `PubFoePassiveFlag` | 0 | 标志。 |

`PubFoePassiveFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `END_TURN_CAN_KILL` | `END_TURN_PASSIVE_DMG` ≥ 生命 + 格挡，且敌人没有防护（见 FOE）。 |
| 1 | 2 | `NEXT_TURN_CAN_KILL` | 对 `NEXT_TURN_START_DMG`，同上。 |
| 2 | 4 | `HAS_RANDOM_END_TURN_PASSIVE` | 有随机敌人承受的回合结束伤害，因多个敌人可被命中而未计入。 |
| 3 | 8 | `DIES_BEFORE_ENEMY_ACTS_NOW` | 不出牌，它也会在行动前死亡（中毒、充能球、回合结束伤害）。 |
| 4 | 16 | `DIES_AFTER_ENEMY_ACTS_NOW` | 不出牌，它会在行动后死于灾厄（灾厄 ≥ 中毒后的生命，且没有治疗意图）。 |
| 5 | 32 | `KILL_BEFORE_ENEMY_ACTS_REACHABLE` | 用手牌可以让它在行动前死亡。 |
| 6 | 64 | `KILL_AFTER_ENEMY_ACTS_ONLY_REACHABLE` | 只能让它在行动后死于灾厄。 |

### 24 PUB_CARD_ROW_EXTRA

某行 CARDS 的附加信息。合并的行可以有多条。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_CARD_ROW` | CARDS 行 | – | 卡牌。 |
| 1 | `RETURNS_NEXT_TURN_COUNT` | ≥0 | 0 | 下回合会回到手牌的张数：本回合打出过且不在手牌中的 `BOLAS`、`BOUNCE`、`THRUMMING_HATCHET`。 |
| 2 | `MAD_SCIENCE_CARD_TYPE` | 原始数值 | 0 | `MAD_SCIENCE` 选定的类型：游戏自己的编号，原样传递。 |
| 3 | `MAD_SCIENCE_RIDER` | 原始数值 | 0 | 选定的附加效果：游戏自己的编号，原样传递。请从你自己的游戏中取得。 |
| 4 | `VARIANT_COUNT` | ≥1 | 0 | 本行中具有该类型和效果的张数。 |
| 5 | `FLAGS` | `PubCardRowExtraFlag` | 0 | 标志。 |

`PubCardRowExtraFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `IS_MAD_SCIENCE` | 本条描述 `MAD_SCIENCE`。 |
| 1 | 2 | `HAS_RETURNS_NEXT_TURN` | 本条描述会回手的卡。 |

### 25 PUB_MAP_NODE_ODDS

仅当 `KIND` 为 `MAP`：每个可到达的“?”节点一行，给出该节点的概率，算法见 PUB_RUN。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_MAP_NODE_ROW` | MAP_NODES 行 | – | 节点。 |
| 1 | `PROB_MONSTER` | 0–10000 | – | 怪物的概率。 |
| 2 | `PROB_ELITE` | 0–10000 | – | 精英的概率。 |
| 3 | `PROB_TREASURE` | 0–10000 | – | 宝箱的概率。 |
| 4 | `PROB_SHOP` | 0–10000 | – | 商店的概率。 |
| 5 | `PROB_EVENT` | 0–10000 | – | 事件的概率。 |
| 6 | `FLAGS` | `PubMapNodeOddsFlag` | 0 | 标志。 |

`PubMapNodeOddsFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `BLACKLIST_SHOP` | 排除商店。 |
| 1 | 2 | `BLACKLIST_MONSTER` | 排除怪物。 |
| 2 | 4 | `BLACKLIST_ELITE` | 排除精英。 |
| 3 | 8 | `BLACKLIST_TREASURE` | 排除宝箱。 |
| 4 | 16 | `WINGED_REACHABLE` | 只能靠飞行到达：当前节点没有路径通向它。 |

### 26 PUB_PARENT_MENU

当前界面背后的那个界面还剩什么。仅在非战斗且 `KIND` 为 `CARD_REWARD`、`CARD_SELECT`、`CONFIRM` 或 `BUNDLE` 时：未领取的奖励、未售出的商品、休息处的选项。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `PARENT_KIND` | `Kind` | – | `REWARD`、`SHOP` 或 `REST`。 |
| 1 | `ITEM_KIND` | `PubParentMenuItemKind` | – | 项目类型。 |
| 2 | `VOCAB_CAT` | `PubParentMenuVocabCat` | 0 | `VOCAB_ID` 的类别。 |
| 3 | `VOCAB_ID` | 该类别的编号 | 0 | 项目；金币、卡牌奖励和删牌为 0。 |
| 4 | `PRICE` | 金币 | −1 | 商店价格。 |
| 5 | `AMOUNT` | ≥0 | −1 | 金币数；商店卡牌为升级等级。 |
| 6 | `FLAGS` | `PubParentMenuFlag` | – | 标志。 |
| 7 | `SLOT_POS` | 0–63 | – | 在该界面上的位置。 |

`PubParentMenuItemKind`: 1 `REWARD_RELIC`, 2 `REWARD_CARD_PACK`, 3 `REWARD_POTION`, 4 `REWARD_GOLD`, 5 `SHOP_CARD`, 6 `SHOP_RELIC`, 7 `SHOP_POTION`, 8 `SHOP_REMOVAL`, 9 `REST_OPTION`.

`PubParentMenuVocabCat`: 0 `NONE`, 1 `CARD`, 2 `RELIC`, 3 `POTION`, 4 `REST_OPTION`.

`PubParentMenuFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `AFFORDABLE` | 该座位的金币足够。 |
| 1 | 2 | `ON_SALE` | 打折。 |
| 2 | 4 | `ENABLED` | 现在可以拿（药水：有空栏；休息选项：未禁用）。 |
| 3 | 8 | `PENDING` | 仍然存在；总是设置。 |

## 计算表

这些表（17、18 和 27–31）只在战斗中填写，用搜索回答“这手牌本回合还能做到什么”。网络非常依赖它们。

### 共同规则

**考虑哪些卡。** 带 `CAN_PLAY` 的手牌。之后才会抽到的卡、途中由卡牌获得的能量或力量都不考虑（例外：下文的充能球和召唤搜索）。卡牌的数值取 VARS 中显示的数字；伤害取针对该目标的数字。

**搜索。** 每张卡有能量和星星费用。没有费用也不受限制的卡总是打出。其余的最多保留 12 张，取数值最大的（相同时取 `POS` 较小的）；然后试遍所有子集，取满足全部限制的最优者。超过 12 张时设置 `CAPPED`，结果可能偏低。限制如下：

- 当前的能量、星星和可用的箭；因能力而免费的卡按免费算；
- 本回合还能打的张数：`RINGING_POWER`、`SLOTH_POWER`、`ENCORE_POWER`、`VELVET_CHOKER`（6）、`NORMALITY`（3）；`SMOGGY_POWER` 下的技能数；
- `CHAINS_OF_BINDING_POWER` 下只能打一张被束缚的卡；
- 最多一张能量 X 卡和一张星星 X 卡；X 为剩余的能量或星星，有 `CHEMICAL_X` 时加 2，`HEAVENLY_DRILL` 达到阈值时翻倍；
- 因自身失去生命而使玩家死亡的组合不允许。

**额外打出。** 数值计 1 + `REPLAY_COUNT` 次。能力带来的额外打出分给收益最大的卡。只作用于一张卡的加成只计一次。个别卡牌的特殊规则列在重置标志处；对这些卡按卡牌自己的游戏规则处理。

**回合结束，按以下顺序。**

1. 回合结束时的格挡：`PLATING_POWER`、冰霜充能球的被动值（有 `GOLD_PLATED_CABLES` 时最前面的计两次）、格挡为 0 时的 `ORICHALCUM` 和 `FAKE_ORICHALCUM`、按手牌数计算的 `CLOAK_CLASP`、未打出攻击时的 `RIPPLE_BASIN`；每层 `SHADOWMELD_POWER` 使总和翻倍；再加 `CONSUMING_SHADOW_POWER` 激发冰霜充能球的格挡。
2. 手牌中有回合结束效果的卡。
3. 玩家自身的 `DOOM_POWER`：剩余生命不高于它时，玩家死亡。
4. 其他回合结束时的减益。
5. 没有先死亡的敌人按意图顺序攻击。

**玩家受到的一次攻击。** `INTANGIBLE_POWER` 将其限制为 1。`WUPPYS_LOYALTY_POWER` 的宠物先承受攻击伤害。然后是格挡。然后带 `DIE_FOR_YOU_POWER` 的 Osty 以其生命为限承受攻击伤害。`TUNGSTEN_ROD` 减 1。`BEATING_REMNANT` 限制本回合的总损失。`BUFFER_POWER` 抵消该次。有 `THE_GAMBIT_POWER` 时，任何穿过防护的攻击伤害都会致死。`THORNS_POWER`、`REFLECT_POWER`、`FLAME_BARRIER_POWER` 可能杀死攻击者，其余下的攻击不再发生。带 `EXPLOSIVE_POWER` 的敌人死亡时造成其伤害。`EXTRA_TURN_POWER` 跳过敌方回合。

**`SANDPIT_POWER` 致死。** 剩 1 且敌方回合未被跳过时，视为失去全部生命。只计指向计算座位的 `SANDPIT_POWER`（一个敌人可以对每名玩家各有一个；POWERS 的 `VISIBLE_MASK` 指明座位）。

### 17 TURN

每个计算座位一行：该玩家本回合的得失。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 玩家：该座位的 `CREATURE_ROW`。 |
| 1 | `HP` | ≥0 | – | 当前生命。 |
| 2 | `BLOCK` | ≥0 | 0 | 当前格挡。 |
| 3 | `INCOMING` | ≥0 | 0 | 不会在行动前死亡的存活敌人所显示的 伤害 × 次数 之和，加上会先死亡者的爆炸伤害。不作任何扣减。 |
| 4 | `END_BLOCK` | ≥0 | 0 | 不再出牌时回合结束获得的格挡；敌方回合中为 0。 |
| 5 | `END_DMG` | ≥0 | 0 | 可被格挡的回合结束伤害：手牌、`CONSTRICT_POWER`、`MAGIC_BOMB_POWER`（施加者存活时）、`INSATIABLE_DOMINION_POWER`、`DISINTEGRATION_POWER`、被充能球杀死的敌人的爆炸。 |
| 6 | `END_LOSS` | ≥0 | 0 | 不可格挡的回合结束生命损失：手牌、`REGRET`（手牌数）、`DEMISE_POWER`。 |
| 7 | `HP_LOSS_NOW` | ≥0 | 0 | 现在结束回合会失去的生命，按上述规则。不以当前生命为上限，因此可能更大。`DOOM_POWER` 或 `SANDPIT_POWER` 致死时恰好记为当前生命。 |
| 8 | `BLOCK_REACHABLE` | ≥0 | 0 | 打出手牌最多能增加的格挡（不含 X 费卡和指向队友的卡），含充能球搜索能增加的部分。 |
| 9 | `HP_LOSS_MIN` | ≥0 | 0 | 找到的最小生命损失：`HP_LOSS_NOW`，或同一回合加上 `BLOCK_REACHABLE`（`CLOAK_CLASP` 和 `RIPPLE_BASIN` 按打出的卡调整），或充能球与召唤搜索的最好结果。若出牌本身会改变伤害（受污染的技能、`ENRAGE_POWER`、生命代价、手牌伤害），则按损失而不是格挡比较各子集。不考虑先杀死敌人。`SANDPIT_POWER`：为全部生命，除非能杀死其所有拥有者或能打出 `FRANTIC_ESCAPE`。 |
| 10 | `FLAGS` | `TurnFlag` | 0 | 标志。 |

`TurnFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `LETHAL_NOW` | `HP_LOSS_NOW` ≥ 生命。 |
| 1 | 2 | `LETHAL_UNAVOIDABLE` | `HP_LOSS_MIN` ≥ 生命。 |
| 2 | 4 | `UNKNOWN_INCOMING` | 有敌人隐藏意图，其伤害未计入。 |
| 3 | 8 | `REDUCED` | 除格挡外还有减少损失的因素：存活的宠物、`BUFFER_POWER`、`INTANGIBLE_POWER`、`TUNGSTEN_ROD` 或 `BEATING_REMNANT`。 |
| 4 | 16 | `CAPPED` | 格挡搜索舍去了部分卡（超过 12 张）。 |
| 5 | 32 | `YAH_POWER_ARMED` | 使用本重置标志时总是 0。 |

### 18 FOE

每个存活敌人一行，从计算座位出发。各敌人分别计算：假设整手牌都用来对付它。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 敌人。 |
| 1 | `TO_KILL` | ≥0 | −1 | 生命 + 格挡；生命隐藏时为 −1。 |
| 2 | `DMG_REACHABLE` | ≥0 | 0 | 本回合对该敌人的最大伤害，未减其格挡：能命中它的手牌（随机目标的卡只在它是唯一可被命中者时计入），加上充能球、遗物和能力必然造成的回合结束伤害。受 `HARDENED_SHELL_POWER`、`INTANGIBLE_POWER`、`SLIPPERY_POWER` 限制。不能被命中时为 0。 |
| 3 | `INCOMING_FROM` | ≥0 | 0 | 它对计算座位显示的伤害 × 次数；若它在自己回合开始时、攻击之后或因灾厄死亡，再加上其爆炸伤害。若它在行动前死亡（且无爆炸）或敌方回合被跳过，则为 0。所有敌人之和就是 TURN 的 `INCOMING`。 |
| 4 | `FLAGS` | `FoeFlag` | 0 | 标志。 |

`FoeFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `KILL` | 本回合可以杀死它：靠伤害、其回合开始时的中毒、其回合结束时的灾厄（有治疗意图时除外）或 `JUDGEMENT`。有防护的敌人不设置，除非防护已被精确模拟且它确实死亡。 |
| 1 | 2 | `GUARDED` | 它有使单纯伤害数字失真的能力：`HARDENED_SHELL_POWER`、`SLIPPERY_POWER`、`BUFFER_POWER`、`INTANGIBLE_POWER`、`HARD_TO_KILL_POWER`、`CURL_UP_POWER`、`ADAPTABLE_POWER`、`ILLUSION_POWER`、`STEAM_ERUPTION_POWER`、尚未触发的 `SKITTISH_POWER`、至少两个存活时的 `REATTACH_POWER`。 |
| 2 | 4 | `HP_HIDDEN` | 生命隐藏。 |
| 3 | 8 | `CAPPED` | 伤害搜索舍去了部分卡（超过 12 张）。 |
| 4 | 16 | `UNHITTABLE` | 现在不能被命中。 |

### 27 POT_CALC

每个座位拥有的每瓶药水一行。需要完整搜索的列（`HP_LOSS_MIN_WITH_POT`、`FOE_KILLS_WITH_POT` 以及由它们得出的标志）只对计算座位的药水完整。其他座位的 `HP_LOSS_MIN_WITH_POT` 为 0，`FOE_KILLS_WITH_POT` 最多只计直接击杀，`SAVES_LETHAL` 和 `REDUCES_HP_LOSS` 不设置。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_POTION_ROW` | POTIONS 行 | – | 药水。 |
| 1 | `BEST_TARGET_ROW` | CREATURES 行 | −1 | 最佳目标，依次比较：赢得战斗、杀死攻击者、杀死、使击杀成为可能、伤害最大。 |
| 2 | `DMG_SINGLE` | ≥0 | 0 | 对最佳目标的伤害，含被格挡和超出生命的部分。 |
| 3 | `DMG_AOE` | ≥0 | 0 | 对所有命中敌人的总和；单目标时等于 `DMG_SINGLE`。 |
| 4 | `BLOCK_GAIN` | ≥0 | 0 | 本回合获得的格挡，含修正。 |
| 5 | `HEAL_GAIN` | ≥0 | 0 | 回复的生命。 |
| 6 | `ENERGY_GAIN` | ≥0 | 0 | 获得的能量。 |
| 7 | `DRAW_GAIN` | ≥0 | 0 | 实际能抽到的张数：受手牌空位以及抽牌堆与弃牌堆张数限制；有 `NO_DRAW_POWER` 时为 0。 |
| 8 | `VULN_AMT` | ≥0 | 0 | 对最佳目标施加的易伤；被 `ARTIFACT_POWER` 抵消时为 0。 |
| 9 | `WEAK_AMT` | ≥0 | 0 | 虚弱，规则相同。 |
| 10 | `STR_GAIN` | ≥0 | 0 | 获得的力量，含 `REPTILE_TRINKET`。 |
| 11 | `DEX_GAIN` | ≥0 | 0 | 获得的敏捷，含用掉最后一瓶药水时的 `BELT_BUCKLE`。 |
| 12 | `POISON_AMT` | ≥0 | 0 | 中毒，规则同 `VULN_AMT`。 |
| 13 | `AUX_AMT` | ≥0 | 0 | 效果不属于其他列的药水的主要数值，见下文。 |
| 14 | `HP_LOSS_MIN_WITH_POT` | ≥0 | 0 | 先使用该药水时的 `HP_LOSS_MIN`。 |
| 15 | `FOE_KILLS_WITH_POT` | ≥0 | 0 | 使用该药水后，能分别在行动前被杀死的敌人数；若赢得战斗则为全部存活敌人。 |
| 16 | `FLAGS` | `PotCalcFlag` | 0 | 标志。 |

`HP_LOSS_MIN_WITH_POT` 从 `HP_LOSS_MIN` 出发，带着药水的格挡和防护（无实体、缓冲、荆棘、Osty 的生命）重新模拟敌方回合：去掉被杀死的敌人，虚弱的攻击者按 ×0.75，缩小的按 ×0.70，`AMBERGRIS` 则没有敌方回合。增加的能量或敏捷折算为手牌因此多得的格挡。充能球和召唤搜索不再重复，所以对与防御无关的药水，它可能与 `HP_LOSS_MIN` 略有出入。

`AUX_AMT` 的内容：能放进手牌的张数（`CUNNING_POTION`、`POT_OF_GHOULS`、`CRYSTALLINE_EUPHORIA`、`COSMIC_CONCOCTION`）、打出的张数（`DISTILLED_CHAOS`）、可升级的手牌数（`BLESSING_OF_THE_FORGE`）、下回合的格挡（`SHIP_IN_A_BOTTLE`）、`DUPLICATOR` 和 `SOLDIERS_STEW` 为 1；其他给予能力或资源的药水为该能力或资源的数量。

`PotCalcFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `USABLE` | 本回合可以使用：POTIONS 中为 `USABLE`，或是非自动、未排队的战斗药水。 |
| 1 | 2 | `DIRECT_KILL` | 药水单独就能杀死一个敌人（中毒在其回合开始时；灾厄需 ≥ 生命）。 |
| 2 | 4 | `LETHAL_ENABLING` | 药水加手牌能杀死仅靠手牌杀不死的敌人。 |
| 3 | 8 | `KILLS_ATTACKER` | 被杀死的敌人原本要攻击该玩家。 |
| 4 | 16 | `SAVES_LETHAL` | `HP_LOSS_MIN` ≥ 生命，但使用药水后能存活。 |
| 5 | 32 | `REDUCES_HP_LOSS` | 损失变小，或在预计有损失时药水能回复生命。 |
| 6 | 64 | `BLOCKED_BY_ARTIFACT` | 它的减益对所有可命中的敌人都被 `ARTIFACT_POWER` 抵消。 |
| 7 | 128 | `SELF_DAMAGING` | 也会伤害玩家（`FOUL_POTION`）。 |
| 8 | 256 | `HAS_RANDOM_OR_CHOICE` | 效果含随机或进一步选择。 |
| 9 | 512 | `DETERMINISTIC_EXACT` | 各列准确描述了它的效果。 |
| 10 | 1024 | `GRANTS_INTANGIBLE` | 给予无实体。 |
| 11 | 2048 | `GRANTS_BUFFER` | 给予缓冲。 |
| 12 | 4096 | `GRANTS_EXTRA_TURN` | 跳过敌方回合（`AMBERGRIS`）。 |
| 13 | 8192 | `GRANTS_UTILITY_BUFF` | 给予其他有用的能力。 |
| 14 | 16384 | `IS_AUTOMATIC` | 自动生效，不能主动使用（`FAIRY_IN_A_BOTTLE`）。 |
| 15 | 32768 | `KILLS_ALL_FOES` | 杀死获胜所需的全部敌人（有其他敌人时爪牙不计），且没有会复活的。 |

### 28 CARD_X_CALC

任一座位的手牌中，每张费用为 X 能量或 X 星星的卡一行，不论能否打出。描述现在用拥有者的全部资源打出它的结果。同一消息的各帧中相同。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_CARD_ROW` | CARDS 行 | – | 卡牌。 |
| 1 | `COST_SENTINEL` | `CardXSentinel` | – | 能量为 −2，星星为 −3。 |
| 2 | `RAW_RESOURCE` | ≥0 | 0 | 拥有者的能量或星星。 |
| 3 | `EFFECTIVE_X` | ≥0 | 0 | 上面的数，有 `CHEMICAL_X` 时加 2，升级后的 `MALAISE`、`CASCADE`、`TEMPEST`、`MULTI_CAST` 加 1。 |
| 4 | `EFFECTIVE_HITS` | ≥0 | 0 | `EFFECTIVE_X`（`HEAVENLY_DRILL` 达到阈值时翻倍）×（1 + `REPLAY_COUNT`）。 |
| 5 | `BEST_FOE_ROW` | CREATURES 行 | −1 | 能杀死的敌人，否则为受伤害最多的敌人；卡牌没有伤害、X 为 0 或没有可命中的敌人时为 −1。 |
| 6 | `TOTAL_DMG_BEST_FOE` | ≥0 | 0 | 该敌人失去的格挡加生命，敌人的限制逐次计算。 |
| 7 | `FLAGS` | `CardXCalcFlag` | – | 标志。 |

`CardXSentinel`: −2 `ENERGY_X`, −3 `STAR_X`.

`CardXCalcFlag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `IS_ENERGY_X` | 费用为 X 能量。 |
| 1 | 2 | `IS_STAR_X` | 费用为 X 星星。 |
| 2 | 4 | `IS_ZERO_EFFECT_X` | `EFFECTIVE_X` 为 0，X 部分没有效果。 |
| 3 | 8 | `IS_ZERO_EFFECT_RETAIN_OR_EXHAUST` | X 为 0 且该卡有保留或消耗，现在打出就浪费了。 |
| 4 | 16 | `HAS_CHEMICAL_X` | 拥有者有 `CHEMICAL_X`。 |
| 5 | 32 | `HAS_PLUS_ONE_UPGRADE` | 升级使 X 加 1。 |
| 6 | 64 | `IS_RETAIN` | 该卡会保留（关键词，或仅本回合）。 |
| 7 | 128 | `IS_EXHAUST` | 该卡会消耗（关键词，或仅下次打出时）。 |
| 8 | 256 | `IS_HEAVENLY_DRILL_DOUBLED` | `HEAVENLY_DRILL` 的翻倍生效。 |
| 9 | 512 | `CAN_KILL_BEST_FOE` | 能杀死最佳目标，且该目标没有防护、不会复活。 |
| 10 | 1024 | `IS_PLAYABLE` | 同 `CAN_PLAY`。 |

### 29 FOE_CALC5

每个存活敌人一行，从计算座位出发：伤害限制、爆炸和倒计时。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 敌人。 |
| 1 | `SLIPPERY_AMT` | ≥0 | 0 | `SLIPPERY_POWER` 层数；每层把一次攻击限制为 1 点生命。 |
| 2 | `MAX_HITS_REACHABLE` | ≥0 | 0 | 本回合手牌加回合结束时最多能命中它的次数。有滑溜时精确搜索，否则在限制内按手牌顺序累加。 |
| 3 | `HP_DMG_REACHABLE` | ≥0 | 0 | 本回合最多能让它失去的生命，已计其格挡和滑溜。不以它的生命为上限。 |
| 4 | `POST_SLIP_POISON_DMG` | ≥0 | 0 | 其回合开始时的中毒伤害，受剩余滑溜层数限制。 |
| 5 | `EXPLOSIVE_DMG` | ≥0 | 0 | 它死亡时造成的伤害（`EXPLOSIVE_POWER`）。 |
| 6 | `EXPLOSIVE_SELF_LOSS_NOW` | ≥0 | 0 | 现在杀死它时玩家失去的生命，按当前格挡。 |
| 7 | `EXPLOSIVE_SELF_LOSS_MIN` | ≥0 | 0 | 同上，按格挡 + `BLOCK_REACHABLE`。 |
| 8 | `DEATH_BLOW_DMG` | ≥0 | 0 | 其 DeathBlow 意图的 伤害 × 次数。若它在行动前死亡则为 0。 |
| 9 | `COUNTDOWN_TURNS` | ≥1 | 0 | 距离灾难的回合数：DeathBlow、杀死它可取消的魔法炸弹、剩 1 的 `SANDPIT_POWER` 为 1；否则为 `SANDPIT_POWER` 的数值。只计指向计算座位的 `SANDPIT_POWER`（一个敌人可以对每名玩家各有一个；POWERS 的 `VISIBLE_MASK` 指明座位）。 |
| 10 | `FLAGS` | `FoeCalc5Flag` | 0 | 标志。 |

`FoeCalc5Flag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `HAS_SLIPPERY` | 有 `SLIPPERY_POWER`。 |
| 1 | 2 | `CAN_STRIP_ALL_SLIPPERY` | `MAX_HITS_REACHABLE` ≥ `SLIPPERY_AMT`。 |
| 2 | 4 | `HAS_EXPLOSIVE` | 有 `EXPLOSIVE_POWER`。 |
| 3 | 8 | `DIRECT_KILL_LETHAL_NOW` | `EXPLOSIVE_SELF_LOSS_NOW` ≥ 玩家生命。 |
| 4 | 16 | `DIRECT_KILL_LETHAL_EVEN_MAX_BLOCK` | `EXPLOSIVE_SELF_LOSS_MIN` ≥ 玩家生命。 |
| 5 | 32 | `DIRECT_KILL_DEALS_HP_LOSS` | `EXPLOSIVE_SELF_LOSS_NOW` > 0。 |
| 6 | 64 | `IS_DEATH_BLOW_INTENT` | 显示 DeathBlow 意图。若它在行动前死亡则不设置。 |
| 7 | 128 | `HAS_STEAM_ERUPTION` | 有 `STEAM_ERUPTION_POWER`。 |
| 8 | 256 | `IS_SANDPIT_LETHAL_NEXT_TURN` | `SANDPIT_POWER` 剩 1，且敌方回合未被跳过。指向计算座位。 |
| 9 | 512 | `CANCELS_MAGIC_BOMB_ON_KILL` | 玩家身上的 `MAGIC_BOMB_POWER` 由它施加；杀死它即可取消。 |
| 10 | 1024 | `EXPLOSIVE_KILLS_PLAYER_ON_TURN_END` | 不再出牌它也会死亡（充能球、中毒、灾厄），且其爆炸即使计入回合结束的格挡也会杀死玩家。 |

### 30 FOE_CALC6

每个存活敌人一行，从计算座位出发：阶段、眩晕阈值、灾厄、背后攻击。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 敌人。 |
| 1 | `PHASE_KNOCKOUT_DMG` | ≥0 | 0 | 本回合最大的生命伤害，已计其格挡以及 `HARDENED_SHELL_POWER`、`SLIPPERY_POWER`、`INTANGIBLE_POWER` 和 `SKITTISH_POWER` 的格挡。不以它的生命为上限。 |
| 2 | `DMG_TO_KNOCKOUT_GAP` | ≥0 | −1 | 0 = 本回合可以把它打到 0 生命。否则为：生命 + 格挡 + 尚未触发的 `SKITTISH_POWER` 数值 − 其回合开始时的中毒伤害（仅玩家回合）− `DMG_REACHABLE` 与 `ORB_EVOKE_DMG_TO_FOE` 中较大者，至少为 1。有 `BUFFER_POWER`、`HARD_TO_KILL_POWER` 或 `CURL_UP_POWER` 时不会因伤害而为 0。生命隐藏，或硬壳不再允许伤害且中毒不足以致死时为 −1。 |
| 3 | `STUN_THRESHOLD_HP` | ≥1 | 0 | 使其眩晕的生命阈值（`PLOW_POWER` 或 `SHRIEK_POWER` 的数值）。 |
| 4 | `HP_DMG_TO_STUN` | ≥1 | 0 | 达到阈值所需的生命伤害；已达到时为 1。 |
| 5 | `STUN_DMG_DEFICIT` | ≥0 | 0 | 可以达到阈值或没有阈值时为 0；否则为 `HP_DMG_TO_STUN` − `PHASE_KNOCKOUT_DMG` − 其回合开始时的中毒伤害，至少为 1（不可被命中，或有 `BUFFER_POWER`、`HARD_TO_KILL_POWER`、`CURL_UP_POWER` 时也至少为 1）。 |
| 6 | `PLAYABLE_DOOM_AFTER_ARTIFACT` | ≥0 | 0 | 扣除 `ARTIFACT_POWER` 的抵消后，手牌最多能施加的灾厄；见下文。 |
| 7 | `DOOM_GAP_AFTER_HAND` | ≥0 | −1 | 最佳灾厄卡组合下的生命减去灾厄，最小为 0。手牌伤害中只减去 `BLIGHT_STRIKE` 的伤害。没有灾厄也没有可打出的灾厄卡，或生命隐藏时为 −1。 |
| 8 | `ARTIFACT_AMT` | ≥0 | 0 | `ARTIFACT_POWER` 层数。 |
| 9 | `ORB_EVOKE_DMG_TO_FOE` | ≥0 | 0 | 各充能球序列（见 TURN_CALC6）中对它的最大充能球伤害，未减格挡。 |
| 10 | `BACKSTAB_INCOMING_NOW` | ≥0 | 0 | 同 `INCOMING_FROM`。 |
| 11 | `BACKSTAB_INCOMING_FLIPPED` | ≥0 | 0 | 玩家转向另一侧时的同一伤害（背后攻击 ×1.5）；没有 `SURROUNDED_POWER` 时与上一列相同。 |
| 12 | `PARTNER_ENRAGE_STR` | ≥0 | 0 | 它死亡时另一存活敌人获得的力量：其他存活敌人的 `CRAB_RAGE_POWER` 的变量 `StrengthPower`（见 VARS）的最大值。 |
| 13 | `FLAGS` | `FoeCalc6Flag` | 0 | 标志。 |

灾厄搜索：从 `END_OF_DAYS`、`DEATHBRINGER`、`NEGATIVE_PULSE`、`SCOURGE`、`NO_ESCAPE`、`BLIGHT_STRIKE`、`OBLIVION` 以及能用减益消耗人工制品的卡中最多取 8 张；试遍所有付得起的子集；打出顺序为：消耗人工制品的卡、`OBLIVION`、其他灾厄从小到大、`NO_ESCAPE`、`END_OF_DAYS`。

`FoeCalc6Flag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `CAN_KNOCKOUT_PHASE` | 本回合可以把它打到 0 生命（之后可能复活）。 |
| 1 | 2 | `WOULD_REVIVE_OR_PHASE` | 生命为 0 时不会直接死亡：`ADAPTABLE_POWER`、`ILLUSION_POWER`、`STEAM_ERUPTION_POWER`（仅在生命可见时），或至少两个存活时的 `REATTACH_POWER`。 |
| 2 | 4 | `KNOCKOUT_CANCELS_ATTACK` | 把它打到 0 生命会取消它本回合的攻击，与手牌能否做到无关。凡生命可见的敌人都会设置，仅有 `ILLUSION_POWER` 的除外。 |
| 3 | 8 | `IS_INVULNERABLE` | 生命隐藏。 |
| 4 | 16 | `HARDENED_SHELL_CAPPED` | `HARDENED_SHELL_POWER` 本回合不再允许伤害。 |
| 5 | 32 | `HAS_PAINFUL_STABS` | 有 `PAINFUL_STABS_POWER`。 |
| 6 | 64 | `HAS_NEMESIS` | 有 `NEMESIS_POWER`。 |
| 7 | 128 | `NEMESIS_NEXT_TURN_INTANGIBLE` | 有 `NEMESIS_POWER` 且现在不是无实体，因此下回合会是。 |
| 8 | 256 | `HAS_STUN_THRESHOLD` | `STUN_THRESHOLD_HP` > 0。 |
| 9 | 512 | `CAN_TRIGGER_STUN_THIS_TURN` | 本回合可以达到阈值。 |
| 10 | 1024 | `STUN_REMOVES_STRENGTH` | 阈值来自 `PLOW_POWER`，其眩晕还会移除力量。 |
| 11 | 2048 | `DOOM_LETHAL_WITH_HAND` | 打出灾厄卡后，灾厄不小于它的生命（只扣除 `BLIGHT_STRIKE` 的伤害），且它可以死亡。没有 `END_OF_DAYS` 时，若它有治疗意图则不设置。 |
| 12 | 4096 | `DOOM_LETHAL_BEFORE_ACT_WITH_HAND` | 同上，且所用的卡中有 `END_OF_DAYS`：它在行动前死亡。 |
| 13 | 8192 | `ARTIFACT_BLOCKS_DOOM` | 它有人工制品，且手牌中有灾厄卡。 |
| 14 | 16384 | `IS_BACKSTABBING` | 它现在从背后攻击。 |
| 15 | 32768 | `PARTNER_DEATH_ENRAGES` | `PARTNER_ENRAGE_STR` > 0。 |

### 31 TURN_CALC6

座位和顺序与 TURN 相同：束缚的卡、充能球、召唤、朝向。“基准”指充能球和召唤搜索之前的 `HP_LOSS_MIN`。本表所有生命损失都不含 `SANDPIT_POWER` 致死；没有该能力时，TURN 的 `HP_LOSS_MIN` 就是 `ORB_HP_LOSS_MIN` 与 `SUMMON_HP_LOSS_MIN` 中较小者。

| 列 | 名称 | 取值 | 无值 | 含义 |
|---|---|---|---|---|
| 0 | `OWNER_ROW` | CREATURES 行 | – | 玩家：该座位的 `CREATURE_ROW`。 |
| 1 | `BOUND_IN_HAND` | ≥0 | 0 | 带 `BOUND` 苦痛的手牌数。 |
| 2 | `BOUND_PLAYABLE` | ≥0 | 0 | 其中可打出的。 |
| 3 | `BOUND_REMAINING` | 0, 1 | 0 | 有 `CHAINS_OF_BINDING_POWER` 且本回合尚未打出束缚的卡时为 1。 |
| 4 | `BEST_BOUND_BLOCK` | ≥0 | 0 | 单张可打出的束缚卡的最大格挡。 |
| 5 | `BEST_BOUND_DMG` | ≥0 | 0 | 单张的最大 伤害 × 次数，不计目标。 |
| 6 | `ORB_FRONT_KIND` | `OrbKind6` | 0 | 最前面的充能球种类。 |
| 7 | `ORB_FRONT_EVOKE_VAL` | ≥0 | 0 | 其激发值。 |
| 8 | `ORB_NET_FROST_BLOCK_REACHABLE` | ≥0 | 0 | 一个序列中冰霜充能球带来的最大格挡：激发的格挡加上回合结束格挡的变化。 |
| 9 | `ORB_NET_PLASMA_ENERGY_REACHABLE` | ≥0 | 0 | 激发等离子充能球获得的能量减去该序列花费的能量，取最大。 |
| 10 | `ORB_EVOKE_DMG_BEST_FOE` | ≥0 | 0 | 所有敌人中最大的 `ORB_EVOKE_DMG_TO_FOE`。 |
| 11 | `ORB_HP_LOSS_MIN` | ≥0 | 0 | 各充能球序列中最小的生命损失，剩余能量用于其他格挡卡；没有序列时等于基准。 |
| 12 | `SUMMON_OSTY_HP_REACHABLE` | ≥0 | 0 | 本回合手中的召唤卡最多能给 Osty 增加的生命。不含 Osty 现有的生命；没有可打出的召唤卡时为 0。 |
| 13 | `SUMMON_HP_LOSS_MIN` | ≥0 | 0 | 召唤搜索中最小的生命损失；没有召唤卡时等于基准。 |
| 14 | `UNPOWERED_INCOMING_DMG` | ≥0 | 0 | 本回合预计的非攻击伤害，Osty 不会承受。 |
| 15 | `SURROUNDED_FACING` | `SurroundedFacing6` | 0 | `SURROUNDED_POWER` 下玩家的朝向。 |
| 16 | `FACE_FLIP_INCOMING_DELTA` | 任意 | 0 | 当前将受伤害减去转身后的伤害；为正表示转身有利。 |
| 17 | `HP_LOSS_NOW_IF_FACE_FLIPPED` | ≥0 | – | 转身后的 `HP_LOSS_NOW`；未被包围时等于不计 Sandpit 的 `HP_LOSS_NOW`。 |
| 18 | `HP_LOSS_MIN_IF_FACE_FLIPPED` | ≥0 | – | 转身后，上一列与加上 `BLOCK_REACHABLE` 后的损失中较小者；未被包围时等于不计 Sandpit 的 `HP_LOSS_MIN`。 |
| 19 | `FLAGS` | `TurnCalc6Flag` | 0 | 标志。 |

`OrbKind6`: 0 `NONE`, 1 `LIGHTNING`, 2 `FROST`, 3 `DARK`, 4 `PLASMA`, 5 `GLASS`.

`SurroundedFacing6`: 0 `NONE`, 1 `RIGHT`, 2 `LEFT`.

**充能球搜索。** 生成或激发充能球、改变集中或栏位的卡：`DUALCAST`、`QUADCAST`、`MULTI_CAST`、`SHATTER`、`ZAP`、`BALL_LIGHTNING`、`TEMPEST`、`VOLTAIC`、`COOLHEADED`、`COLD_SNAP`、`GLACIER`、`ICE_LANCE`、`HIBERNATE`、`CHILL`、`DARKNESS`、`NULL`、`SHADOW_SHIELD`、`RAINBOW`、`CONSUMING_SHADOW`、`FUSION`、`METEOR_STRIKE`、`GLASSWORK`、`REFRACT`、升级后的 `SPINNER`、`CHAOS`（仅当必定溢出时）、`DEFRAGMENT`、`BIASED_COGNITION`、`HOTFIX`、`CAPACITOR`、`MODDED`。最多保留 7 张可打出的，优先级为：激发、集中与栏位、生成多个、生成一个。试遍最多 3 张的所有有序序列（第三张只从前 5 张中取），总数不超过 128。等离子给的能量可供后面的卡使用。新充能球的被动/激发初值：闪电 3/8，冰霜 2/5，黑暗 6/6（激发值按被动值增长），等离子 1/2，玻璃 4/8。集中加到各个数值上，但等离子的数值和黑暗的初始激发值除外；玻璃的激发值总是被动值的两倍。没有空栏位（上限 10）时，新充能球会激发最前面的一个。黑暗命中生命最少的敌人；闪电只在恰好一个敌人可被命中时计入；玻璃命中全体。

**召唤搜索。** 最多 10 张可打出的卡：`AFTERLIFE`、`BODYGUARD`、`CLEANSE`、`LEGION_OF_BONE`、`NECRO_MASTERY`、`PULL_AGGRO`、`REANIMATE`、`DIRGE`、`SPUR`，以及格挡卡。试遍所有付得起的子集。Osty 增加的生命只承受攻击伤害。

`TurnCalc6Flag`:

| 位 | 值 | 名称 | 含义 |
|---|---|---|---|
| 0 | 1 | `HAS_CHAINS_OF_BINDING` | 玩家有 `CHAINS_OF_BINDING_POWER`。 |
| 1 | 2 | `BOUND_SLOT_OPEN` | `BOUND_REMAINING` > 0。 |
| 2 | 4 | `BOUND_LOCKED_OUT` | 它为 0，而手牌中仍有束缚的卡。 |
| 3 | 8 | `BOUND_MULTIPLE_PLAYABLE` | 还能打一张束缚的卡，而可打出的至少有两张，需要取舍。 |
| 4 | 16 | `ORB_FULL_SLOTS` | 充能球栏位已满。 |
| 5 | 32 | `ORB_DARK_LETHAL_NOW` | 有序列能靠激发黑暗充能球杀死敌人。 |
| 6 | 64 | `ORB_FROST_SAVES_LETHAL` | 基准 ≥ 生命，但 `ORB_HP_LOSS_MIN` < 生命。 |
| 7 | 128 | `ORB_FROST_REDUCES_HP_LOSS` | `ORB_HP_LOSS_MIN` < 基准。 |
| 8 | 256 | `ORB_EVOKE_KILLS_ANY_FOE` | 有序列能杀死敌人。 |
| 9 | 512 | `HAS_SUMMON_IN_HAND` | 手牌中有召唤卡。 |
| 10 | 1024 | `SUMMON_SAVES_LETHAL` | 基准 ≥ 生命，但 `SUMMON_HP_LOSS_MIN` < 生命。 |
| 11 | 2048 | `SUMMON_REDUCES_HP_LOSS` | `SUMMON_HP_LOSS_MIN` < 基准。 |
| 12 | 4096 | `UNPOWERED_BYPASSES_OSTY` | `UNPOWERED_INCOMING_DMG` > 0，且 Osty 在场或可以在场。 |
| 13 | 8192 | `FACE_FLIP_REDUCES_DAMAGE` | 被包围且 `FACE_FLIP_INCOMING_DELTA` > 0。 |
| 14 | 16384 | `CAN_FLIP_FACING_WITH_HAND` | 有可打出的单体目标卡能用在玩家背后的敌人身上。 |

## 检查程序核对的规则

违反以下任何一条，`spire.proto.check_frame` 都会拒绝该帧。

**指针和切片**

- 每个行指针为 −1 或存在的行。对“表 + 行”的一对，表为 −1 表示没有。
- 切片（`VAR_OFF`/`VAR_CNT`、`POWER_OFF`/`POWER_CNT`、`INTENT_OFF`/`INTENT_CNT`、`REF_OFF`/`REF_CNT`）当且仅当数量为 0 时偏移为 −1。VARS、POWERS、INTENTS、REFS 的每一行恰好属于一个切片，且其 `OWNER_ROW`（及 `OWNER_TABLE`）指向该拥有者。

**顺序**

| 表 | 严格递增的依据 |
|---|---|
| SEATS | 座位，每座位一行 |
| VARS | `OWNER_TABLE`, `OWNER_ROW`, `TARGET_ROW`, `VAR_ID` |
| MAP_NODES | `ROW`, `COL`；最后是首领、第二个首领 |
| MAP_EDGES | `FROM_NODE_ROW`, `TO_NODE_ROW` |
| CELLS | `Y`, `X` |
| ACTIONS | `VERB`, `SEAT`, `SRC_TABLE`, `SRC_ROW`, `TGT_ROW`, `AUX` |
| STRUCT_REF | 前 6 列 |
| PUB_CARD_META | 前 12 列 |
| PUB_CARD_ROW_EXTRA | `OWNER_CARD_ROW`, `MAD_SCIENCE_CARD_TYPE`, `MAD_SCIENCE_RIDER` |
| PUB_PARENT_MENU | `PARENT_KIND`, `ITEM_KIND`, `SLOT_POS`, `VOCAB_CAT`, `VOCAB_ID`, `PRICE`, `AMOUNT` |
| PUB_MAP_NODE_ODDS, POT_CALC, CARD_X_CALC, FOE_CALC5, FOE_CALC6 | 所属行 |

**合并的卡牌行**（`DISCARD`、`EXHAUST`、`DECK`，以及 `POS` 为 −1 的 `DRAW` 或 `CHOICE` 行）在同一区、同一座位内按内容键严格递增，因此两行相同即为错误。内容键依次为 CARDS 的所有列，去掉 `POS`、`COUNT`、`VAR_OFF`、`VAR_CNT`、`LINK_ROW`、`SEL_COUNT`，后面接该卡的 VARS，按（`TARGET_ROW`, `VAR_ID`）排序，每行写作 `VAR_ID`、`TARGET_ROW`、`SHOWN`、`BASE`、`ENCHANTED`、`FLAGS`。逐个数字按有符号整数比较；一个是另一个的开头时，短的在前。位置已知的 `DRAW` 行排在前面，`COUNT` 为 1，`POS` 递增且 `POS` < `DRAW_COUNT`。

**取值**

- OBS：没有 `TERMINAL` 标志，`RESULT` 为 0，至少一个动作。TERMINAL：有该标志，`RESULT` 为 1–3，没有动作，且 `TERMINAL_REASON` 对应：`WIN` 对 `WIN`；`DEATH`、`DECISION_CAP`、`COMBAT_TURN_CAP`、`OTHER_TRUNCATION` 对 `LOSS`；`ABORTED` 对 `ABORTED`。
- 标志字只含本页列出的位。枚举值在各自范围内。
- PUB_RUN 最多一行，五个概率之和为 10000。
- PUB_CARD_ROW_EXTRA 中，`IS_MAD_SCIENCE` 要求 `VARIANT_COUNT` ≥ 1，`HAS_RETURNS_NEXT_TURN` 要求 `RETURNS_NEXT_TURN_COUNT` ≥ 1。
- 27–31 号表的各列 ≥ 0，上文写明可为 −1（或 −2、−3）的以及 `FACE_FLIP_INCOMING_DELTA` 除外。

检查程序不核对计算值是否正确。检验方法见[检查计算值](INTERFACE.zh.md#检查计算值)。

## 未能确定

- PUB_RUN 和 PUB_MAP_NODE_ODDS：游戏对“?”节点排除房间类型的完整规则。我们的游戏端直接询问游戏；能确定的只有那里给出的商店一例，以及遗物可以改变允许的类型。
- 对有特殊规则的卡牌（列在重置标志处），本页没有逐一写出计算中的每种情况。
