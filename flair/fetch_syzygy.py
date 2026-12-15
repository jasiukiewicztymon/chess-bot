"""Télécharge les tables Syzygy 3-4-5 pièces (145 tables x 2 fichiers, ~940 Mo).

  python -m flair.fetch_syzygy /syzygy

Essaie plusieurs miroirs, plusieurs fois, 4 fichiers à la fois, et affiche ce qui manque à la fin.
Une table absente n'empêche pas de jouer : le moteur l'ignore simplement.
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import chess.syzygy

MIRRORS = [
    "https://tablebase.lichess.ovh/tables/standard/3-4-5/",
    "https://tablebase.sesse.net/syzygy/3-4-5/",
]


def fetch(name: str, dest: str, tries: int = 4) -> str | None:
    path = os.path.join(dest, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return None
    last = ""
    for attempt in range(tries):
        for mirror in MIRRORS:
            try:
                req = urllib.request.Request(mirror + name, headers={"User-Agent": "flair-chess-bot"})
                with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                os.replace(path + ".part", path)
                return None
            except Exception as e:  # noqa: BLE001
                last = f"{mirror}: {e}"
        time.sleep(2 * (attempt + 1))
    return f"{name} ({last})"


def main():
    dest = sys.argv[1] if len(sys.argv) > 1 else "/syzygy"
    os.makedirs(dest, exist_ok=True)
    names = [f"{n}.{e}" for n in chess.syzygy.tablenames(piece_count=5) for e in ("rtbw", "rtbz")]
    t = time.time()
    with ThreadPoolExecutor(4) as pool:
        failed = [f for f in pool.map(lambda n: fetch(n, dest), names) if f]
    size = sum(os.path.getsize(os.path.join(dest, f)) for f in os.listdir(dest) if f.endswith((".rtbw", ".rtbz")))
    print(f"{len(names) - len(failed)}/{len(names)} fichiers, {size / 1e6:.0f} Mo, {time.time() - t:.0f}s")
    for f in failed:
        print("  manquant :", f)
    # jamais d'échec ici : l'arène vérifie le nombre de tables avant de lancer un test avec --tablebase



if __name__ == "__main__":
    main()
