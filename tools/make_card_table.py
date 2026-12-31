"""Build the card table the weights were trained with, from two exports of your own (nothing of the game is in this repository):

    python3 tools/make_card_table.py OLD NEW OUT.json
OLD  folder with catalog.json and vocab.json of game 0.114.0
NEW  the same of game 0.115.0
Both are written by a game host such as SpireNet's. The result is OLD with the cards and powers that 0.115.0 changed. Ids and order stay those of
OLD. Where 0.115.0 only renamed how a melody is written, the old wording is kept, because the features look for words. The tool ends with an error
unless the hash is the one the weights ask for."""
import copy, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
WANT = 1873713806


def reword(t):
    t = re.sub("\u201c(Wah|Cho|Ki)\u201d or \u201c(Wah|Cho|Ki)\u201d \\[gold\\]Melody\\[/gold\\]", r"[gold]\1 Melody[/gold] or [gold]\2 Melody[/gold]", t)
    return re.sub("\u201c(Wah|Cho|Ki)\u201d \\[gold\\]Melody\\[/gold\\]", r"[gold]\1 Melody[/gold]", t)


def main(old_dir, new_dir, out):
    from spire.vocab import canonical_hash
    load = lambda d, f: json.loads((Path(d) / f).read_text(encoding="utf-8"))  # noqa: E731
    old, new, names, new_names = load(old_dir, "catalog.json"), load(new_dir, "catalog.json"), load(old_dir, "vocab.json"), load(new_dir, "vocab.json")
    res, count = copy.deepcopy(old), {}
    for c in ("card", "power"):
        e = names["categories"][c]["entries"]
        if new_names["categories"][c]["entries"][:len(e)] != e:
            sys.exit(f"the ids of category {c} differ between the two exports")
        for k, x in new["categories"][c].items():
            if k not in old["categories"][c] or x == old["categories"][c][k]:
                continue
            x = copy.deepcopy(x)
            for r in x if isinstance(x, list) else [x]:
                if "text" in r:
                    r["text"] = reword(r["text"])
            res["categories"][c][k] = x
            count[c] = count.get(c, 0) + 1
    h = canonical_hash(res)
    print(f"changed entries {count}, hash {h}")
    if h != WANT:
        sys.exit(f"wrong table: the weights need {WANT}. Nothing written.")
    Path(out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
