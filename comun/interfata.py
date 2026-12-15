"""Formatul comun al functiilor. Il respectam amandoi ca piesele sa se potriveasca la unire.

Context (primit de toate functiile):
    {
        "oras": "barcelona",                 # sau "amsterdam"
        "check_in": "2026-12-20",            # YYYY-MM-DD
        "check_out": "2026-12-23",
        "persoane": 2,
        "buget_max": 150,                    # euro / noapte; None = fara limita
        "chestionar": {...} sau None,        # raspunsurile, daca le-a completat
        "istoric": [30760852, ...],          # id-urile cazarilor la care a stat; poate fi gol
    }

Functie de scor:
    def scor_X(context, candidati: list[int]) -> pd.DataFrame
        coloane: listing_id (int), scor (float in [0, 1]), motiv (str scurt, poate fi "")
        cate un rand pentru fiecare candidat

listing_id = coloana `id` din listings.csv = `listing_id` din reviews.csv
"""
from typing import Optional, TypedDict

import pandas as pd

COLOANE_SCOR = ["listing_id", "scor", "motiv"]


class Context(TypedDict):
    oras: str
    check_in: str
    check_out: str
    persoane: int
    buget_max: Optional[float]
    chestionar: Optional[dict]
    istoric: list[int]


def context_exemplu() -> Context:
    return {
        "oras": "barcelona",
        "check_in": "2026-12-20",
        "check_out": "2026-12-23",
        "persoane": 2,
        "buget_max": 150,
        "chestionar": None,
        "istoric": [],
    }


def scor_gol(candidati: list[int], motiv: str = "") -> pd.DataFrame:
    """Scor 0 pentru toti candidatii; util cat timp o componenta nu e gata."""
    return pd.DataFrame({"listing_id": candidati, "scor": 0.0, "motiv": motiv})


def verifica_scor(df: pd.DataFrame, candidati: list[int], nume: str = "scor") -> None:
    """Ridica AssertionError daca rezultatul nu respecta formatul comun. Rulati-o in testele voastre."""
    assert list(df.columns) == COLOANE_SCOR, f"{nume}: coloanele trebuie sa fie {COLOANE_SCOR}, sunt {list(df.columns)}"
    assert set(df["listing_id"]) == set(candidati), f"{nume}: trebuie cate un rand pentru fiecare candidat"
    assert df["listing_id"].is_unique, f"{nume}: listing_id duplicat"
    assert df["scor"].between(0, 1).all(), f"{nume}: scorurile trebuie sa fie intre 0 si 1"
    assert df["motiv"].map(lambda m: isinstance(m, str)).all(), f"{nume}: motiv trebuie sa fie text"
