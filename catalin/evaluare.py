"""Evaluare offline: Precision@10, Recall@10, NDCG@10 vs. baseline popularitate. (Catalin)

Test: pentru fiecare utilizator se ascunde ultima cazare, doar daca e la >= 30 de zile dupa precedenta
(altfel e aceeasi calatorie, de ex. grupuri care inchiriaza mai multe unitati).

Sederile ascunse sunt scoase din datele de antrenare ale CF si din numarul de recenzii al popularitatii.
Ramane o scurgere mica: ratingul mediu din listings.csv include si recenzia ascunsa.

Rulare (din folderul proiectului):  python catalin/evaluare.py [--utilizatori 2000] [--recombee]
"""
import argparse
import json
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hibrid  # noqa: E402
from catalin import cf, popularitate  # noqa: E402
from catalin.incarcare import incarca_cazari, incarca_interactiuni  # noqa: E402
from comun.config import CACHE_DIR  # noqa: E402
from comun.interfata import Context, context_exemplu, scor_gol  # noqa: E402
from vladimir.listings import incarca_listings  # noqa: E402

N_UTILIZATORI = 2000
ZILE_MIN = 30
SEED = 42
REZULTATE = CACHE_DIR / "evaluare.json"

# daca e setat, pastram doar cazurile a caror cazare ascunsa e in multime (folosit pentru Recombee)
_doar_cazarile: Optional[frozenset] = None


@lru_cache(maxsize=1)
def _toate_cazurile() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(cazuri eligibile, sederi): o linie pe utilizator cu cazarea ascunsa si istoricul ei."""
    sederi = incarca_interactiuni().sort_values(["reviewer_id", "date"], kind="stable")
    sederi = sederi.drop_duplicates(["reviewer_id", "listing_id"])  # doar prima sedere in fiecare cazare
    sederi = sederi[sederi["reviewer_id"].duplicated(keep=False)]  # minim 2 cazari diferite

    ultima = sederi.groupby("reviewer_id").tail(1)
    precedenta = sederi.drop(ultima.index).groupby("reviewer_id")["date"].max()
    pauza = (ultima["date"] - ultima["reviewer_id"].map(precedenta)).dt.days
    return ultima[pauza >= ZILE_MIN], sederi


@lru_cache(maxsize=4)
def set_de_test(n: int, seed: int, doar_cazarile: Optional[frozenset] = None) -> list[dict]:
    ultima, sederi = _toate_cazurile()
    if doar_cazarile is not None:
        # toate sistemele primesc acelasi istoric: doar cazarile din multime, minim una pe utilizator
        sederi = sederi[sederi["listing_id"].isin(doar_cazarile)]
        ultima = ultima[ultima["listing_id"].isin(doar_cazarile)]
        cu_istoric = sederi.drop(ultima.index, errors="ignore")["reviewer_id"]
        ultima = ultima[ultima["reviewer_id"].isin(cu_istoric)]
    ales = ultima.sample(min(n, len(ultima)), random_state=seed)

    istorice = sederi[sederi["reviewer_id"].isin(ales["reviewer_id"])].drop(ales.index, errors="ignore")
    istorice = istorice.groupby("reviewer_id")["listing_id"].agg(list)

    orase = {}
    for oras in ("barcelona", "amsterdam"):
        orase.update(dict.fromkeys(incarca_cazari(oras).index, oras))

    return [
        {
            "user_id": int(r.reviewer_id),
            "ascunsa": int(r.listing_id),
            "oras": orase[r.listing_id],
            "istoric": [int(i) for i in istorice[r.reviewer_id]],
        }
        for r in ales.itertuples()
    ]


def date_de_antrenare(cazuri: list[dict]) -> pd.DataFrame:
    """Toate recenziile, fara perechile (utilizator, cazare ascunsa)."""
    sederi = incarca_interactiuni()
    ascunse = pd.MultiIndex.from_tuples([(c["user_id"], c["ascunsa"]) for c in cazuri])
    perechi = pd.MultiIndex.from_frame(sederi[["reviewer_id", "listing_id"]])
    return sederi[~perechi.isin(ascunse)]


@lru_cache(maxsize=4)
def _model_de_antrenare(n: int, seed: int, doar_cazarile: Optional[frozenset]):
    return cf.construieste_model(date_de_antrenare(set_de_test(n, seed, doar_cazarile)))


@contextmanager
def _candidati_memorati():
    """La evaluare candidatii sunt toate cazarile din oras (calculate o data pe oras).

    candidati() filtreaza dupa disponibilitatea din perioada cautata; sejurul ascuns e din trecut, deci ar fi
    eliminat in ~50% din cazuri si niciun sistem nu l-ar mai putea gasi. Cazarile din istoric le scoate evalueaza().
    """
    original = hibrid.gaseste_candidati
    memorie = {}

    def cu_memorie(context):
        if context["oras"] not in memorie:
            memorie[context["oras"]] = incarca_listings(context["oras"])["listing_id"].tolist()
        return memorie[context["oras"]]

    hibrid.gaseste_candidati = cu_memorie
    try:
        yield
    finally:
        hibrid.gaseste_candidati = original


def evalueaza(recomanda: Callable[[Context, int], pd.DataFrame], k: int = 10) -> dict:
    """Primeste orice functie de recomandare (ex. hibrid.recomanda) si intoarce metricile."""
    cazuri = set_de_test(N_UTILIZATORI, SEED, _doar_cazarile)
    ascunse = pd.Series([c["ascunsa"] for c in cazuri]).value_counts()

    cf.foloseste_model(_model_de_antrenare(N_UTILIZATORI, SEED, _doar_cazarile))
    popularitate.exclude_recenzii(ascunse)
    pozitii = []  # pozitia cazarii ascunse in top k (0 = prima) sau None
    try:
        with _candidati_memorati():
            for caz in cazuri:
                # datele sejurului sunt fixe: nu filtram dupa disponibilitate in trecut, iar meteo poate fi cache-uit
                context = context_exemplu()
                context.update(oras=caz["oras"], persoane=1, buget_max=None, istoric=caz["istoric"])
                context["user_id"] = caz["user_id"]  # folosit doar de Recombee
                vazute = set(caz["istoric"])
                top = recomanda(context, k + len(vazute))["listing_id"]
                top = [i for i in top if i not in vazute][:k]
                pozitii.append(top.index(caz["ascunsa"]) if caz["ascunsa"] in top else None)
    finally:
        cf.foloseste_model(None)
        popularitate.exclude_recenzii(None)

    def metrici(masca) -> dict:
        alese = [p for p, ok in zip(pozitii, masca) if ok]
        if not alese:
            return {"n": 0}
        gasite = [p for p in alese if p is not None]
        return {
            "n": len(alese),
            f"precision@{k}": len(gasite) / (k * len(alese)),
            f"recall@{k}": len(gasite) / len(alese),  # o singura cazare relevanta per utilizator
            f"ndcg@{k}": float(sum(1 / np.log2(p + 2) for p in gasite) / len(alese)),
        }

    lungimi = [len(c["istoric"]) for c in cazuri]
    return {
        **metrici([True] * len(cazuri)),
        "istoric 1-4": metrici([n < 5 for n in lungimi]),
        "istoric 5+": metrici([n >= 5 for n in lungimi]),
    }


# --- sistemele comparate ---

def _top(context: Context, k: int, scoruri: pd.DataFrame) -> pd.DataFrame:
    return scoruri.sort_values("scor", ascending=False, kind="stable").head(k)


def recomanda_popularitate(context: Context, k: int = 10) -> pd.DataFrame:
    """Baseline: rating bayesian."""
    cand = hibrid.gaseste_candidati(context)
    return _top(context, k, popularitate.scor_popularitate(context, cand))


def recomanda_cele_mai_recenzate(context: Context, k: int = 10) -> pd.DataFrame:
    """Al doilea baseline: cele mai multe recenzii (din datele de antrenare)."""
    cand = hibrid.gaseste_candidati(context)
    numar = incarca_cazari(context["oras"])["number_of_reviews"].reindex(cand).fillna(0)
    if popularitate._recenzii_excluse is not None:
        numar = numar - popularitate._recenzii_excluse.reindex(cand, fill_value=0)
    scoruri = scor_gol(cand)
    scoruri["scor"] = numar.to_numpy() / max(numar.max(), 1)
    return _top(context, k, scoruri)


def recomanda_cf(context: Context, k: int = 10) -> pd.DataFrame:
    cand = hibrid.gaseste_candidati(context)
    return _top(context, k, cf.scor_cf(context, cand))


SISTEME = {
    "popularitate (bayesian)": recomanda_popularitate,
    "cele mai recenzate": recomanda_cele_mai_recenzate,
    "item-item CF": recomanda_cf,
    "hibrid": lambda context, k=10: hibrid.recomanda(context, k),
}


def main() -> None:
    global N_UTILIZATORI, _doar_cazarile
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--utilizatori", type=int, default=N_UTILIZATORI)
    parser.add_argument("--recombee", action="store_true", help="adauga Recombee (baza de evaluare, deja incarcata)")
    args = parser.parse_args()
    N_UTILIZATORI = args.utilizatori

    sisteme = dict(SISTEME)
    if args.recombee:
        from catalin import recombee_io

        _doar_cazarile = frozenset(recombee_io.esantion())
        sisteme["Recombee"] = lambda context, k=10: recombee_io.recomanda_recombee(context, k, evaluare=True)

    rezultate = {}
    for nume, functie in sisteme.items():
        rezultate[nume] = evalueaza(functie)
        total = {m: v for m, v in rezultate[nume].items() if not m.startswith("istoric")}
        print(f"{nume:28s}", "  ".join(f"{m}={v:.4f}" if m != "n" else f"n={v}" for m, v in total.items()), flush=True)
    REZULTATE.write_text(json.dumps(rezultate, indent=2), encoding="utf-8")
    print("salvat in", REZULTATE)


if __name__ == "__main__":
    main()
