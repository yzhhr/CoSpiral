"""``cards = "smart2"`` (and frozen ``smart``) card catalogs: a verbatim copy of common.py's smart2 section, so a
student distilled with ``--cards smart2`` sees the same static card features in RL. Keep in sync with common.py."""
# ruff: noqa
import collections
import re

import numpy as np

from spire.vocab import Catalog, StaticFeatures

from .patches import SmartCatalog

# ---------------------------------------------------------------- smart2 (opt-in fix of SmartCatalog; see SMART_FEATURES.md)
# SmartCatalog ("smart") above is FROZEN: trained checkpoints depend on its exact layout and values. Every fix lives here.
# Regexes run on the *rendered* plain text of each upgrade level: placeholders resolved with that level's vars,
# {IfUpgraded:show:A|B} resolved per level, [gold]..[/gold] markup stripped (so "gold" no longer matches the markup,
# var names such as {Power:diff()} / {HitCount:...} no longer leak into word flags).
TEXT_FLAGS_V2 = {
    "deal_damage": r"\bdeals?\b", "all_enemies": r"\ball enemies\b", "random_enemy": r"\brandom enem",
    "gain_block": r"\bgains?\b[^.\n]*\bblock\b", "draw": r"\bdraws?\b(?! pile)",
    "discard": r"\bdiscard(?:s|ed)?\b(?! pile)", "exhaust_text": r"\bexhaust(?:s|ed)?\b(?! pile)", "add_card": r"\badd\b",
    "upgrade": r"\bupgrade", "gain_energy": r"\bgains?\b[^.\n]*\benergy\b", "lose_hp": r"\blos(?:e|es)\b[^.\n]*\bhp\b",
    "heal": r"\bheals?\b", "apply": r"\bapply\b", "times": r"\btimes\b|\btwice\b|\b(?:extra|additional) time\b",
    "next_turn": r"\bnext turn\b", "this_turn": r"\bthis turn\b", "whenever": r"\bwhenever\b",
    "start_turn": r"\bstart of your turn\b", "end_turn": r"\bend of (?:your )?turn\b", "for_each": r"\bfor each\b|\bequal to\b",
    "conditional": r"\bif\b", "cost_change": r"\bcosts?\b[^.\n]*\bless\b|\bcosts? 0\b|\bcheaper\b|\breduce[^.\n]*\bcost",
    "shuffle": r"\bshuffle", "play_top": r"\bplay(?:s)? the top\b|\bplay\b[^.\n]*\bfrom your draw pile",
    "strength": r"\bstrength\b", "dexterity": r"\bdexterity\b", "vulnerable": r"\bvulnerable\b", "weak": r"\bweak\b",
    "status_card": r"\b(?:wounds?|burns?|dazed|slimed|voids?)\b", "transform": r"\btransform", "retain": r"\bretain",
    "x_cost": r"\bx\b", "gold": r"\bgold\b", "max_hp": r"\bmax hp\b", "potion": r"\bpotion", "orb": r"\bchannel|\bevoke|\borbs?\b",
    "attack_word": r"\battacks?\b", "skill_word": r"\bskills?\b", "power_word": r"\bpowers?\b",
    "permanent": r"\bpermanently\b|\bfor the rest of combat\b", "double": r"\bdouble\b|\btwice\b", "remove": r"\bremove",
    "enemy_target": r"\bthe enemy\b|\ban enemy\b", "curse": r"\bcurses?\b",
    # new in smart2
    "energy_word": r"\benergy\b", "put_top": r"\bon top of\b",
}
_PH = re.compile(r"\{([^{}]*)\}")
_MARKUP = re.compile(r"\[/?[a-z]+\]", re.I)
_GOLD = re.compile(r"\[gold\](.*?)\[/gold\]", re.I | re.S)
_COND = re.compile(r"^\s*(>=|<=|==|!=|>|<|=)\s*(-?\d+(?:\.\d+)?)\s*\?(.*)$", re.S)
_PREVIEW = frozenset({"InCombat", "IsTargeting"})  # "(Deals N damage)" previews, not effects: keep the else branch
_STOP_WORDS = frozenset({"OF", "THE", "IN", "FOR", "MY", "IT", "NO", "AND", "YOU", "FROM", "ALL", "A", "TO", "ON"})


def _fmt(v):
    if v is None:
        return "#"
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def _scope_anon(t):
    """'{Cards:plural:card|{:diff()} cards}' -> '{Cards:plural:card|{Cards:diff()} cards}' (SmartFormat's nameless
    placeholder means the enclosing one's value)."""
    out, stack, i = [], [], 0
    while i < len(t):
        ch = t[i]
        if ch == "{":
            name = re.match(r"[A-Za-z_]\w*", t[i + 1:])
            name = name.group(0) if name else ""
            if not name and t[i + 1:i + 2] == ":":
                outer = next((n for n in reversed(stack) if n), "")
                out.append("{" + outer)
                stack.append(outer)
                i += 1
                continue
            stack.append(name)
        elif ch == "}" and stack:
            stack.pop()
        out.append(ch)
        i += 1
    return "".join(out)


def render_card_text(text, vals, upgraded):
    """Resolve SmartFormat placeholders of a card's level-0 localisation for one upgrade level.

    ``vals``: var name -> base value at that level; ``upgraded``: the level is an upgraded one. Markup is kept
    (callers strip it after collecting gold keywords). Unknown numbers render as '#'."""
    def sub(m):
        body = m.group(1)
        name, colon, spec = body.partition(":")
        if not colon:
            if name == "singleStarIcon":
                return "star"
            return _fmt(vals.get(name))
        head, _, rest = spec.partition(":")
        fn = head.split("(")[0]
        known = name in vals
        v = vals.get(name)
        if fn in ("diff", "inverseDiff"):
            return _fmt(v)
        if fn in ("percentMore", "percentLess"):
            return "#%" if v is None else f"{abs(float(v) - 1) * 100:g}%"
        if fn == "energyIcons":
            return (_fmt(v) + " energy") if known else "energy"
        if fn == "starIcons":
            return (_fmt(v) + " star") if known else "star"
        if fn == "plural":
            forms = rest.split("|")
            return forms[0] if (known and v == 1) else forms[-1]
        if fn == "show":
            br = rest.split("|")
            truth = upgraded if name == "IfUpgraded" else (bool(v) if known else None)
            if truth is None:
                return " ".join(br)
            return br[0] if truth else (br[1] if len(br) > 1 else "")
        if fn == "choose":
            opts = head[len("choose("):-1].split("|") if head.endswith(")") else []
            br = rest.split("|")
            if known and _fmt(v) in opts:
                return br[opts.index(_fmt(v))]
            return br[len(opts)] if len(br) > len(opts) else ""
        if fn == "cond":
            mc = _COND.match(rest)
            if mc:
                op, thr, tail = mc.group(1), float(mc.group(2)), mc.group(3)
                br = tail.split("|")
                if known and v is not None:
                    x = float(v)
                    ok = {">": x > thr, "<": x < thr, ">=": x >= thr, "<=": x <= thr, "==": x == thr, "=": x == thr,
                          "!=": x != thr}[op]
                    return br[0] if ok else (br[1] if len(br) > 1 else "")
                return " ".join(br)
            br = rest.split("|")
            return " ".join(br)
        br = spec.split("|")  # implicit conditional "{Name:A|B}"
        if name in _PREVIEW:
            return br[1] if len(br) > 1 else ""
        if name == "IfUpgraded":
            return br[0] if upgraded else (br[1] if len(br) > 1 else "")
        return " ".join(br)

    s, guard = _scope_anon(text), 0
    while _PH.search(s) and guard < 16:  # innermost first
        s, guard = _PH.sub(sub, s), guard + 1
    return s


def _norm_gold(g):
    return re.sub(r"\s+", " ", _MARKUP.sub("", g)).strip().removesuffix("'s").removesuffix("’s")


class SmartCatalogV2(Catalog):
    """``cards="smart2"``: the fixed SmartCatalog (bugs B1-B9 of SMART_FEATURES.md).

    ``cols``: optional frozen column list (the ``card_cols`` saved in a checkpoint's meta); the output then has exactly
    these columns in this order (unknown ones zero), so a newer catalog cannot silently shift the layout."""

    def __init__(self, obj, vocab, cols=None):
        super().__init__(obj, vocab)
        self.cols = None if cols is None else tuple(cols)

    def card_texts(self):
        """card id -> per level (rendered text with markup, rendered plain lower-case text)."""
        out = {}
        for i, levels in self.entries["card"].items():
            text = levels[0].get("text") or ""
            per = []
            for l, rec in enumerate(levels):
                vals = {k: v.get("base") for k, v in (rec.get("vars") or {}).items()}
                r = render_card_text(text, vals, l >= 1 and len(levels) > 1)
                per.append((r, re.sub(r"\s+", " ", _MARKUP.sub("", r)).strip().lower()))
            out[i] = per
        return out

    def features(self, cat, spec=None):
        sf = super().features(cat, spec)
        if cat != "card" or spec is not None:
            return sf
        ents = self.entries["card"]
        names = self.vocab["card"].entries
        texts = self.card_texts()
        var_cards, cls_cards, word_ct = collections.defaultdict(set), collections.defaultdict(set), collections.Counter()
        raw_gold = collections.defaultdict(set)
        for i, levels in ents.items():
            for lv in levels:
                for k, v in (lv.get("vars") or {}).items():
                    var_cards[k].add(i)
                    cls_cards[v.get("var_class") or "?"].add(i)
            for r, _ in texts[i]:
                for g in _GOLD.findall(r):
                    if _norm_gold(g):
                        raw_gold[_norm_gold(g)].add(i)
            word_ct.update(set(names[i].split("_")) - _STOP_WORDS)
        # inflections share a column: Channeled -> Channel, Shivs -> Shiv, Upgraded -> Upgrade, Hands -> Hand
        canon = {}
        for g in raw_gold:
            c = g
            for suf in ("ed", "d", "s"):
                if g.endswith(suf) and g[:-len(suf)] in raw_gold:
                    c = g[:-len(suf)]
                    break
            canon[g] = c
        gold_cards = collections.defaultdict(set)
        for g, s in raw_gold.items():
            gold_cards[canon[g]] |= s
        var_names = sorted(k for k, s in var_cards.items() if len(s) >= 2)  # B2: distinct cards, not levels
        classes = sorted(k for k, s in cls_cards.items() if len(s) >= 2)
        golds = sorted(k for k, s in gold_cards.items() if len(s) >= 2)
        words = sorted(k for k, n in word_ct.items() if n >= 2)
        nat = ([f"var:{k}" for k in var_names] + [f"has:{k}" for k in var_names]
               + ["var:other_sum", "has:other_count", "var:delta_sum"] + [f"vcls:{k}" for k in classes]
               + [f"txt:{k}" for k in TEXT_FLAGS_V2] + [f"gold:{k}" for k in golds] + [f"word:{k}" for k in words]
               + ["endless_upgrade", "is_upgraded_level", "text_len"])
        ci = {c: j for j, c in enumerate(nat)}
        V, L, _ = sf.nums.shape
        extra = np.zeros((V, L, len(nat)), np.float32)
        flags = [(ci[f"txt:{k}"], re.compile(r)) for k, r in TEXT_FLAGS_V2.items()]
        for i, levels in ents.items():
            wset = set(names[i].split("_"))
            base0 = {k: float(v.get("base") or 0) for k, v in (levels[0].get("vars") or {}).items()}
            for l in range(L):
                li = min(l, len(levels) - 1)
                rec = levels[li]
                r, plain = texts[i][li]
                row = extra[i, l]
                other = n_other = delta = 0.0
                for k, v in (rec.get("vars") or {}).items():
                    b = float(v.get("base") or 0)
                    delta += b - base0.get(k, 0.0)
                    c = f"vcls:{v.get('var_class') or '?'}"
                    if c in ci:
                        row[ci[c]] += b
                    if f"var:{k}" in ci:
                        row[ci[f"var:{k}"]] = b
                        row[ci[f"has:{k}"]] = 1.0
                    else:
                        other += b
                        n_other += 1
                row[ci["var:other_sum"]] = other
                row[ci["has:other_count"]] = n_other
                row[ci["var:delta_sum"]] = delta
                for j, rx in flags:
                    row[j] = float(bool(rx.search(plain)))
                for g in _GOLD.findall(r):
                    g = canon.get(_norm_gold(g))
                    if g is not None and f"gold:{g}" in ci:
                        row[ci[f"gold:{g}"]] = 1.0
                for w in wset:
                    if f"word:{w}" in ci:
                        row[ci[f"word:{w}"]] = 1.0
                row[ci["endless_upgrade"]] = float((rec.get("max_upgrade_level") or 0) > 5)
                row[ci["is_upgraded_level"]] = float(l >= 1 and len(levels) > 1)
                row[ci["text_len"]] = len(plain) / 10.0
        if self.cols is not None:
            extra = _reindex(extra, nat, self.cols, len(sf.num_fields))
            nat = list(self.cols[len(sf.num_fields):])
        return StaticFeatures(sf.ids, np.concatenate([sf.nums, extra], -1), sf.id_fields, sf.id_cats,
                              sf.num_fields + tuple(nat))


def _reindex(extra, have, cols, n_base):
    """Lay ``extra`` (columns ``have``) out as ``cols[n_base:]``; missing columns are zero (reported once)."""
    want = list(cols[n_base:])
    hi = {c: j for j, c in enumerate(have)}
    miss = [c for c in want if c not in hi]
    drop = [c for c in have if c not in set(want)]
    if miss or drop:
        print(f"[card cols] frozen layout: {len(miss)} column(s) zero-filled {miss[:8]}, {len(drop)} dropped {drop[:8]}",
              flush=True)
    out = np.zeros(extra.shape[:2] + (len(want),), np.float32)
    for j, c in enumerate(want):
        if c in hi:
            out[..., j] = extra[..., hi[c]]
    return out


class FrozenSmartCatalog(SmartCatalog):
    """``cards="smart"`` laid out on a saved column list: identical to SmartCatalog on the catalog it was trained on
    (identity reindex), and on a newer catalog keeps every known column in place instead of shifting the layout."""

    def __init__(self, obj, vocab, cols):
        super().__init__(obj, vocab)
        self.cols = tuple(cols)

    def features(self, cat, spec=None):
        sf = super().features(cat, spec)
        if cat != "card" or spec is not None:
            return sf
        nb = len(Catalog.features(self, cat).num_fields)
        if tuple(sf.num_fields) == self.cols:
            return sf
        assert tuple(sf.num_fields[:nb]) == self.cols[:nb], "base (orig) card columns changed: vocab mismatch"
        extra = _reindex(sf.nums[..., nb:], sf.num_fields[nb:], self.cols, nb)
        return StaticFeatures(sf.ids, np.concatenate([sf.nums[..., :nb], extra], -1), sf.id_fields, sf.id_cats,
                              self.cols)


