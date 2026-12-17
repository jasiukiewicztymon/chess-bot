"""Ton profil : où tu perds tes points, quelles erreurs reviennent, quelles ouvertures te réussissent."""
import collections
import time

KIND_LABEL = {
    "en_prise": "Pièces laissées en prise",
    "tactique_ratee": "Tactiques ratées (occasions non vues)",
    "tactique_subie": "Tactiques adverses non vues",
    "mat_subi": "Mats non vus (en défense)",
    "coup_unique": "Positions critiques mal défendues",
    "autre": "Erreurs de plan / positionnelles",
}
KIND_ADVICE = {
    "en_prise": "Avant chaque coup : « quelles pièces sont attaquées ? lesquelles ne sont plus défendues ? ».",
    "tactique_subie": "Après chaque coup adverse : « qu'est-ce qu'il menace ? » — échecs, captures, attaques doubles.",
    "tactique_ratee": "Cherche d'abord les échecs, les captures et les menaces — pour toi aussi, pas seulement pour l'adversaire.",
    "mat_subi": "Quand ton roi a peu de cases, demande-toi à chaque coup adverse : « menace-t-il un mat ? ».",
    "coup_unique": "Quand la position se tend, ralentis : souvent un seul coup tient, il faut le chercher.",
    "autre": "Joue avec un plan : améliore ta pire pièce, contrôle le centre, prépare tes ruptures de pions.",
}


def build_profile(analyses: list[dict], stats: dict | None = None) -> dict:
    n = len(analyses)
    if n == 0:
        return {"games": 0}
    mistakes = [dict(m, url=a["url"], opening=a["opening"], opp=a.get("opp_name")) for a in analyses for m in a["moves"] if m.get("kind")]
    by_kind = collections.Counter(m["kind"] for m in mistakes)
    by_phase = collections.defaultdict(lambda: [0, 0.0])
    for a in analyses:
        for m in a["moves"]:
            by_phase[m["phase"]][0] += 1
            by_phase[m["phase"]][1] += m["accuracy"]
    phase_acc = {p: round(s / c, 1) for p, (c, s) in by_phase.items() if c}
    errors_phase = collections.Counter(m["phase"] for m in mistakes)
    openings = collections.defaultdict(lambda: {"games": 0, "points": 0.0, "acc": 0.0, "color": collections.Counter()})
    for a in analyses:
        o = openings[a["opening"]]
        o["games"] += 1
        o["points"] += a["score"]
        o["acc"] += a["accuracy"]
        o["color"][a["color"]] += 1
    opening_rows = sorted(({"name": k, "games": v["games"], "score": round(100 * v["points"] / v["games"]),
                            "accuracy": round(v["acc"] / v["games"], 1), "color": v["color"].most_common(1)[0][0]}
                           for k, v in openings.items()), key=lambda r: -r["games"])[:8]
    weaknesses = []
    for kind, c in by_kind.most_common():
        weaknesses.append({"kind": kind, "label": KIND_LABEL.get(kind, kind), "per10": round(10 * c / n, 1),
                           "advice": KIND_ADVICE.get(kind, "")})
    themes = collections.Counter(t for m in mistakes for t in m.get("themes", []))
    ratings = [a["my_rating"] for a in sorted(analyses, key=lambda a: a["end_time"]) if a.get("my_rating")]
    key_moments = sorted((m for m in mistakes if m.get("level") == "gaffe"), key=lambda m: -m["drop"])[:12]
    return {
        "updated": int(time.time()), "games": n,
        "score": round(100 * sum(a["score"] for a in analyses) / n),
        "accuracy": round(sum(a["accuracy"] for a in analyses) / n, 1),
        "rating_now": ratings[-1] if ratings else None, "rating_history": ratings[-40:],
        "stats": stats or {},
        "phase_accuracy": phase_acc, "errors_by_phase": dict(errors_phase),
        "weaknesses": weaknesses, "themes": themes.most_common(8),
        "openings": opening_rows, "key_moments": key_moments,
        "blunders_per_game": round(sum(1 for m in mistakes if m.get("level") == "gaffe") / n, 2),
    }
