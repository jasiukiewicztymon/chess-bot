"""Rassemble les positions de plusieurs fichiers jsonl, sans doublons (même position, même trait, mêmes droits),
dans l'ordre : sortie {"fen": ...} par ligne, prête pour la réannotation par Stockfish (modal_pipeline::relabel).

  python -m flair.dedupe_fens sortie.jsonl entree1.jsonl entree2.jsonl ...
"""
import json
import sys


def main():
    out, inputs = sys.argv[1], sys.argv[2:]
    seen, n_in, n_out = set(), 0, 0
    with open(out, "w") as f:
        for path in inputs:
            with open(path) as fh:
                for line in fh:
                    try:
                        fen = json.loads(line)["fen"]
                    except (json.JSONDecodeError, KeyError):
                        continue
                    n_in += 1
                    key = " ".join(fen.split()[:4])
                    if key in seen:
                        continue
                    seen.add(key)
                    f.write(json.dumps({"fen": fen}) + "\n")
                    n_out += 1
    print(f"{n_in:,} positions lues -> {n_out:,} positions uniques -> {out}")


if __name__ == "__main__":
    main()
