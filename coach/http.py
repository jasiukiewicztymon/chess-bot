"""Téléchargements robustes (certificats Mac via certifi, sinon curl)."""
import json
import ssl
import subprocess
import time
import urllib.request

UA = "flair-coach/0.1 (github.com/jasiukiewicztymon/chess-bot)"


def _ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def get(url: str, timeout: float = 30, headers: dict | None = None) -> bytes:
    h = {"User-Agent": UA, **(headers or {})}
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=timeout, context=_ctx()) as r:
                return r.read()
        except Exception as e:  # repli : curl, qui utilise les certificats du système
            last = e
            try:
                args = ["curl", "-fsSL", "--max-time", str(int(timeout)), "-A", UA]
                for k, v in h.items():
                    if k != "User-Agent":
                        args += ["-H", f"{k}: {v}"]
                return subprocess.run(args + [url], check=True, capture_output=True).stdout
            except Exception as e2:
                last = e2
                time.sleep(1 + attempt)
    raise RuntimeError(f"téléchargement impossible : {url} ({last})")


def get_json(url: str, **kw):
    return json.loads(get(url, **kw))


def download(url: str, path: str, timeout: float = 600):
    subprocess.run(["curl", "-fL", "--retry", "3", "--max-time", str(int(timeout)), "-A", UA, "-o", path, url], check=True)
