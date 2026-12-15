"""Incarcarea datelor folosite de partea mea. (Catalin)"""
from functools import lru_cache

import pandas as pd

from comun.config import CACHE_DIR, ORASE, cale_listings, cale_reviews

COLOANE_CAZARI = [
    "id", "name", "price", "review_scores_rating", "number_of_reviews", "accommodates",
    "room_type", "neighbourhood_cleansed", "latitude", "longitude", "listing_url",
]


@lru_cache(maxsize=None)
def incarca_cazari(oras: str) -> pd.DataFrame:
    """Cazarile unui oras, indexate dupa listing_id. price devine numar (EUR / noapte).

    TODO: de inlocuit cu vladimir.listings.incarca_listings cand primim fisierul.
    """
    df = pd.read_csv(cale_listings(oras), usecols=COLOANE_CAZARI)
    df["price"] = pd.to_numeric(df["price"].str.replace(r"[$,]", "", regex=True), errors="coerce")
    return df.rename(columns={"id": "listing_id"}).set_index("listing_id")


@lru_cache(maxsize=1)
def toate_cazarile() -> pd.DataFrame:
    return pd.concat([incarca_cazari(oras).assign(oras=oras) for oras in ORASE])


@lru_cache(maxsize=1)
def incarca_interactiuni() -> pd.DataFrame:
    """Toate recenziile din ambele orase: reviewer_id, listing_id, date. O recenzie = o sedere.

    Citirea CSV-urilor dureaza, asa ca rezultatul e salvat in cache/.
    """
    cache = CACHE_DIR / "interactiuni.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    df = pd.concat(
        [
            pd.read_csv(cale_reviews(oras), usecols=["reviewer_id", "listing_id", "date"], parse_dates=["date"])
            for oras in ORASE
        ],
        ignore_index=True,
    )
    df.to_pickle(cache)
    return df
