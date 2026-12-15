"""Télécharge les tables Syzygy 3-4-5 pièces (145 tables x 2 fichiers, ~940 Mo).

  python -m flair.fetch_syzygy data/syzygy          # sur le Mac
  modal volume put flair-data data/syzygy /syzygy     # puis envoi dans le volume Modal

Essaie plusieurs miroirs, plusieurs fois, 4 fichiers à la fois, et affiche ce qui manque à la fin.
Une table absente n'empêche pas de jouer : le moteur l'ignore simplement.
"""
import os
import ssl
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import chess.syzygy

MIRRORS = [
    "https://tablebase.lichess.ovh/tables/standard/3-4-5/",
    "https://tablebase.sesse.net/syzygy/3-4-5/",
]


def _ssl_context():
    # Python sur Mac ne trouve pas toujours les certificats du système : on utilise ceux de certifi
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


SSL = _ssl_context()


def _curl(url: str, path: str) -> bool:
    try:
        return subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", path, url], timeout=600).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def fetch(name: str, dest: str, tries: int = 4) -> str | None:
    path = os.path.join(dest, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return None
    last = ""
    for attempt in range(tries):
        for mirror in MIRRORS:
            try:
                req = urllib.request.Request(mirror + name, headers={"User-Agent": "flair-chess-bot"})
                with urllib.request.urlopen(req, timeout=30, context=SSL) as r, open(path + ".part", "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                os.replace(path + ".part", path)
                return None
            except Exception as e:  # noqa: BLE001
                last = f"{mirror}: {e}"
                if _curl(mirror + name, path + ".part"):  # curl utilise les certificats du système
                    os.replace(path + ".part", path)
                    return None
        time.sleep(2 * (attempt + 1))
    return f"{name} ({last})"


def main():
    dest = sys.argv[1] if len(sys.argv) > 1 else "/syzygy"
    os.makedirs(dest, exist_ok=True)
    names = [f"{n}.{e}" for n in chess.syzygy.tablenames(piece_count=5) for e in ("rtbw", "rtbz")]
    t = time.time()
    failed, done = [], 0
    with ThreadPoolExecutor(4) as pool:
        for name, f in zip(names, pool.map(lambda n: fetch(n, dest), names)):
            done += 1
            if f:
                failed.append(f)
            if done % 10 == 0:
                print(f"  {done}/{len(names)} fichiers ({time.time() - t:.0f}s)", flush=True)
    size = sum(os.path.getsize(os.path.join(dest, f)) for f in os.listdir(dest) if f.endswith((".rtbw", ".rtbz")))
    print(f"{len(names) - len(failed)}/{len(names)} fichiers, {size / 1e6:.0f} Mo, {time.time() - t:.0f}s")
    for f in failed:
        print("  manquant :", f)
    # jamais d'échec ici : l'arène vérifie le nombre de tables avant de lancer un test avec --tablebase



if __name__ == "__main__":
    main()
