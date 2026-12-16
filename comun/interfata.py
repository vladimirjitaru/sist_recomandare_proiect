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
    return pd.DataFrame({"listing_id": candidati, "scor": 0.0, "motiv": motiv})


def verifica_scor(df: pd.DataFrame, candidati: list[int], nume: str = "scor") -> None:
    assert list(df.columns) == COLOANE_SCOR, f"{nume}: coloanele trebuie sa fie {COLOANE_SCOR}, sunt {list(df.columns)}"
    assert set(df["listing_id"]) == set(candidati), f"{nume}: trebuie cate un rand pentru fiecare candidat"
    assert df["listing_id"].is_unique, f"{nume}: listing_id duplicat"
    assert df["scor"].between(0, 1).all(), f"{nume}: scorurile trebuie sa fie intre 0 si 1"
    assert df["motiv"].map(lambda m: isinstance(m, str)).all(), f"{nume}: motiv trebuie sa fie text"
