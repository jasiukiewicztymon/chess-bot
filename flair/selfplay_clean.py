"""Prépare les parties contre soi-même pour l'entraînement : rassemble les fichiers, ignore une ligne coupée
(arrêt brutal), et corrige l'étiquette only_move des premières parties.

  python -m flair.selfplay_clean data/selfplay sortie.jsonl [motif]    # motif : ex. "sp-20261216-2317*" (défaut : tout)

Les parties jouées avant la correction de flair.selfplay marquaient only_move dès que la recherche donnait
>= 90 % de ses visites à un coup : 33 % des positions, contre 7,6 % dans les données Stockfish (écart >= 150 cp).
Comme l'écart n'était pas enregistré, on remet only_move à 0 pour ces fichiers (sous-estimation légère,
diluée par les 6 M positions Stockfish) : c'est la moindre distorsion.
"""
import glob
import json
import os
import sys

FIXED_AFTER = "sp-20261216-1500"  # fichiers produits après la correction : étiquette conservée


def main():
    src, dst = sys.argv[1], sys.argv[2]
    pattern = sys.argv[3] if len(sys.argv) > 3 else "*"
    n = bad = zeroed = 0
    with open(dst, "w") as out:
        for path in sorted(glob.glob(os.path.join(src, pattern if pattern.endswith(".jsonl") else pattern + ".jsonl"))):
            old = os.path.basename(path) < FIXED_AFTER
            with open(path) as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        bad += 1
                        continue
                    if old and row.get("only_move"):
                        row["only_move"] = 0
                        zeroed += 1
                    out.write(json.dumps(row) + "\n")
                    n += 1
    print(f"{n:,} positions -> {dst} · only_move remis à 0 : {zeroed:,} · lignes illisibles ignorées : {bad}")


if __name__ == "__main__":
    main()
