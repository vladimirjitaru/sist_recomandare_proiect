"""Popularitate cu rating bayesian. (Catalin)"""
from typing import Optional

import pandas as pd

from catalin.incarcare import incarca_cazari
from comun.interfata import Context, scor_gol

M = 50

# recenzii de ignorat (listing_id -> numar); folosit doar la evaluare, ca sa nu numaram sederile ascunse
_recenzii_excluse: Optional[pd.Series] = None


def exclude_recenzii(numar: Optional[pd.Series]) -> None:
    global _recenzii_excluse
    _recenzii_excluse = numar


def _text_recenzii(v: int) -> str:
    if v == 1:
        return "o recenzie"
    ultimele = v % 100
    return f"{v} recenzii" if 1 <= ultimele <= 19 else f"{v} de recenzii"


def scor_popularitate(context: Context, candidati: list[int]) -> pd.DataFrame:
    """(v*R + m*C) / (v + m), cu v = nr. recenzii, R = rating, C = media orasului, m = 50; normalizat in [0, 1]."""
    if not candidati:
        return scor_gol(candidati)

    oras = incarca_cazari(context["oras"])
    medie_oras = oras["review_scores_rating"].mean()
    t = oras.reindex(candidati)

    v = t["number_of_reviews"].fillna(0)
    if _recenzii_excluse is not None:
        v = (v - _recenzii_excluse.reindex(candidati, fill_value=0)).clip(lower=0)
    rating = t["review_scores_rating"]
    v = v.where(rating.notna(), 0)  # fara rating => scorul e media orasului
    bayes = (v * rating.fillna(medie_oras) + M * medie_oras) / (v + M)

    minim, maxim = bayes.min(), bayes.max()
    scor = (bayes - minim) / (maxim - minim) if maxim > minim else bayes * 0 + 1.0

    motiv = [f"{r:.2f}★ din {_text_recenzii(int(n))}" if n > 0 else "" for r, n in zip(rating, v)]
    return pd.DataFrame({"listing_id": candidati, "scor": scor.clip(0, 1).to_numpy(), "motiv": motiv})
