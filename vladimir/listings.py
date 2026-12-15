"""Curatarea listings.csv. (Vladimir)

Rezultatul se salveaza in cache/listings_<oras>.pkl si se refoloseste pana se schimba fisierul sursa.
Pastram si listarile inactive (fara pret / fara zile libere): nu le recomandam, dar apar in istoricul utilizatorilor.
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from comun.config import CACHE_DIR, COORDONATE_CENTRU, ORASE, cale_listings

COLOANE_SURSA = [
    "id", "name", "description", "neighbourhood_cleansed", "latitude", "longitude", "property_type", "room_type",
    "accommodates", "bathrooms_text", "bedrooms", "beds", "amenities", "price", "minimum_nights", "maximum_nights",
    "availability_365", "number_of_reviews", "review_scores_rating", "review_scores_cleanliness",
    "review_scores_location", "review_scores_value", "instant_bookable",
]


def distanta_km(lat1, lon1, lat2, lon2):
    """Distanta haversine in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _bai(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'1.5 baths' -> 1.5, 'Half-bath' -> 0.5; plus daca baia e comuna ('shared')."""
    t = text.fillna("").str.lower()
    nr = t.str.extract(r"([\d.]+)")[0].astype(float)
    nr = nr.where(nr.notna(), np.where(t.str.contains("half"), 0.5, np.nan))
    return nr, t.str.contains("shared")


def curata(oras: str) -> pd.DataFrame:
    df = pd.read_csv(cale_listings(oras), usecols=COLOANE_SURSA)
    df["oras"] = oras
    df["price"] = df["price"].str.replace(r"[$,]", "", regex=True).astype(float)
    df["bai"], df["baie_comuna"] = _bai(df.pop("bathrooms_text"))
    df["amenities"] = df["amenities"].map(lambda s: [a.strip().lower() for a in json.loads(s)] if isinstance(s, str) else [])
    df["description"] = df["description"].fillna("").str.replace(r"<[^>]+>", " ", regex=True)  # descrierile contin <br />
    df["instant_bookable"] = df["instant_bookable"].eq("t")
    lat_c, lon_c = COORDONATE_CENTRU[oras]
    df["dist_centru_km"] = distanta_km(df["latitude"], df["longitude"], lat_c, lon_c)
    df["activ"] = df["price"].notna() & (df["availability_365"] > 0)
    return df.rename(columns={"id": "listing_id", "neighbourhood_cleansed": "cartier", "price": "pret"})


@lru_cache(maxsize=None)  # in memorie: la evaluare se apeleaza de mii de ori
def incarca_listings(oras: str) -> pd.DataFrame:
    """Listarile curatate pentru un oras (din cache daca e la zi)."""
    cache = CACHE_DIR / f"listings_{oras}.pkl"
    if cache.exists() and cache.stat().st_mtime > cale_listings(oras).stat().st_mtime:
        return pd.read_pickle(cache)
    df = curata(oras)
    df.to_pickle(cache)
    return df


def incarca_toate() -> pd.DataFrame:
    return pd.concat([incarca_listings(o) for o in ORASE], ignore_index=True)


if __name__ == "__main__":
    for o in ORASE:
        df = incarca_listings(o)
        print(f"{o}: {len(df)} listari, {df['activ'].sum()} active, pret median activ {df.loc[df['activ'], 'pret'].median():.0f} €")
