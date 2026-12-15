"""Disponibilitatea pe zile din calendar.csv. (Vladimir)

calendar.csv are cate un rand pe cazare si zi (liber/ocupat + minimum/maximum_nights valabile pentru check-in in acea zi),
pentru ~365 de zile de la data descarcarii (septembrie 2026). Il pastram compact ca matrice cazare x zi in cache/.
Limita: e o fotografie din momentul descarcarii; rezervarile facute ulterior nu apar.
"""
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from comun.config import CACHE_DIR, DATA_DIR


def cale_calendar(oras: str):
    return DATA_DIR / oras / "calendar.csv.gz"


def _construieste(oras: str) -> dict:
    c = pd.read_csv(cale_calendar(oras), usecols=["listing_id", "date", "available", "minimum_nights", "maximum_nights"])
    c["date"] = pd.to_datetime(c["date"])
    start = c["date"].min()
    ids = np.sort(c["listing_id"].unique())
    rand = np.searchsorted(ids, c["listing_id"].values)
    zi = (c["date"] - start).dt.days.values
    n_zile = zi.max() + 1
    liber = np.zeros((len(ids), n_zile), dtype=bool)
    min_n = np.zeros((len(ids), n_zile), dtype=np.int32)
    max_n = np.zeros((len(ids), n_zile), dtype=np.int32)
    liber[rand, zi] = c["available"].eq("t").values
    min_n[rand, zi] = c["minimum_nights"].fillna(1).values
    max_n[rand, zi] = c["maximum_nights"].fillna(10_000).clip(upper=100_000).values
    return {"ids": ids, "start": start.date(), "liber": liber, "min_nopti": min_n, "max_nopti": max_n}


@lru_cache(maxsize=None)  # in memorie: la evaluare se apeleaza de mii de ori
def incarca_calendar(oras: str) -> dict:
    cache = CACHE_DIR / f"calendar_{oras}.npz"
    if cache.exists() and cache.stat().st_mtime > cale_calendar(oras).stat().st_mtime:
        z = np.load(cache)
        return {"ids": z["ids"], "start": date.fromisoformat(str(z["start"])), "liber": z["liber"],
                "min_nopti": z["min_nopti"], "max_nopti": z["max_nopti"]}
    cal = _construieste(oras)
    np.savez_compressed(cache, **{**cal, "start": str(cal["start"])})
    return cal


def disponibilitate(oras: str, check_in: str, check_out: str) -> pd.DataFrame | None:
    """Pentru fiecare cazare: daca toate noptile [check_in, check_out) sunt libere si daca durata respecta
    regula de minimum/maximum nopti valabila la check-in. None daca perioada iese din calendar."""
    cal = incarca_calendar(oras)
    i0 = (date.fromisoformat(check_in) - cal["start"]).days
    i1 = (date.fromisoformat(check_out) - cal["start"]).days
    if i0 < 0 or i1 > cal["liber"].shape[1] or i1 <= i0:
        return None
    nopti = i1 - i0
    return pd.DataFrame({
        "listing_id": cal["ids"],
        "libera": cal["liber"][:, i0:i1].all(axis=1),
        "durata_ok": (cal["min_nopti"][:, i0] <= nopti) & (cal["max_nopti"][:, i0] >= nopti),
    })
