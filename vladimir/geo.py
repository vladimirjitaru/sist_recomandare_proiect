import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

from comun.config import CACHE_DIR, DATA_DIR, ROOT, cale_listings
from vladimir.listings import incarca_listings

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://lz4.overpass-api.de/api/interpreter",
            "https://z.overpass-api.de/api/interpreter"]
RAZA_PAMANT_M = 6_371_000

CATEGORII = {
    "transport": (['nwr["railway"~"^(station|halt|subway_entrance|tram_stop)$"]',
                   'nwr["public_transport"="station"]'], 500),
    "noapte": (['nwr["amenity"~"^(bar|pub|nightclub|biergarten)$"]'], 300),
    "restaurante": (['nwr["amenity"~"^(restaurant|cafe|fast_food)$"]'], 300),
    "cultura": (['nwr["tourism"~"^(museum|attraction|gallery|viewpoint)$"]'], 1000),
    "parcuri": (['nwr["leisure"~"^(park|garden)$"]["access"!="private"]'], 500),
    "magazine": (['nwr["shop"~"^(supermarket|convenience)$"]'], 300),
}
SCORURI = ["transport", "viata_noapte", "restaurante", "cultura", "verdeata", "magazine"]


def cale_poi(oras: str):
    return DATA_DIR / oras / "poi.csv.gz"


def _categorie(tags: dict) -> str | None:
    if tags.get("railway") in {"station", "halt", "subway_entrance", "tram_stop"} or tags.get("public_transport") == "station":
        return "transport"
    if tags.get("amenity") in {"bar", "pub", "nightclub", "biergarten"}:
        return "noapte"
    if tags.get("amenity") in {"restaurant", "cafe", "fast_food"}:
        return "restaurante"
    if tags.get("tourism") in {"museum", "attraction", "gallery", "viewpoint"}:
        return "cultura"
    if tags.get("leisure") in {"park", "garden"}:
        return "parcuri"
    if tags.get("shop") in {"supermarket", "convenience"}:
        return "magazine"
    return None


def descarca_poi(oras: str) -> pd.DataFrame:
    df = incarca_listings(oras)
    s, v = df["latitude"].min() - 0.01, df["longitude"].min() - 0.01
    n, e = df["latitude"].max() + 0.01, df["longitude"].max() + 0.01
    filtre = "".join(f"{f}({s},{v},{n},{e});" for filtre_cat, _ in CATEGORII.values() for f in filtre_cat)
    interogare = f"[out:json][timeout:300];({filtre});out center tags;"
    for incercare in range(6):
        url = OVERPASS[incercare % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": interogare}, timeout=360,
                              headers={"User-Agent": "proiect-master-sisteme-recomandare/1.0"})
            if r.ok:
                elemente = r.json()["elements"]
                break
        except (requests.RequestException, ValueError):
            pass
        time.sleep(10 * (incercare + 1))
    else:
        raise RuntimeError("Overpass nu raspunde; incearca mai tarziu")
    randuri = []
    for el in elemente:
        cat = _categorie(el.get("tags", {}))
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        if cat and lat is not None:
            randuri.append((cat, el.get("tags", {}).get("name", ""), lat, lon))
    poi = pd.DataFrame(randuri, columns=["categorie", "nume", "lat", "lon"]).drop_duplicates()
    cale_poi(oras).parent.mkdir(parents=True, exist_ok=True)
    poi.to_csv(cale_poi(oras), index=False, compression="gzip")
    return poi


def incarca_poi(oras: str) -> pd.DataFrame:
    if not cale_poi(oras).exists():
        return descarca_poi(oras)
    return pd.read_csv(cale_poi(oras), keep_default_na=False)


def _calculeaza(oras: str) -> pd.DataFrame:
    df = incarca_listings(oras)
    poi = incarca_poi(oras)
    cazari = np.radians(df[["latitude", "longitude"]].values)
    rez = pd.DataFrame(index=pd.Index(df["listing_id"].values, name="listing_id"))
    for cat, (_, raza) in CATEGORII.items():
        p = poi[poi["categorie"] == cat]
        if cat == "parcuri":
            p = p[p["nume"] != ""]
        arbore = BallTree(np.radians(p[["lat", "lon"]].values), metric="haversine")
        rez[f"n_{cat}"] = arbore.query_radius(cazari, r=raza / RAZA_PAMANT_M, count_only=True)
        if cat == "transport":
            dist, idx = arbore.query(cazari, k=1)
            rez["dist_statie_m"] = (dist[:, 0] * RAZA_PAMANT_M).round()
            rez["statie"] = p["nume"].values[idx[:, 0]]

    def percentila(x):
        return x.rank(pct=True).values

    rez["transport"] = percentila(-rez["dist_statie_m"])
    rez["viata_noapte"] = percentila(rez["n_noapte"] + 0.3 * rez["n_restaurante"])
    rez["restaurante"] = percentila(rez["n_restaurante"])
    rez["cultura"] = percentila(rez["n_cultura"])
    rez["verdeata"] = percentila(rez["n_parcuri"])
    rez["magazine"] = percentila(rez["n_magazine"])
    rez["liniste"] = 1 - rez["viata_noapte"]
    return rez


@lru_cache(maxsize=None)
def imprejurimi(oras: str) -> pd.DataFrame:
    cache = CACHE_DIR / f"imprejurimi_{oras}.pkl"
    surse = [cale_listings(oras), cale_poi(oras)]
    if cache.exists() and all(s.exists() and cache.stat().st_mtime > s.stat().st_mtime for s in surse):
        return pd.read_pickle(cache)
    rez = _calculeaza(oras)
    rez.to_pickle(cache)
    return rez


def descriere(rand: pd.Series) -> str:
    parti = []
    statie = f" ({rand['statie']})" if rand["statie"] else ""
    parti.append(f"stație de metrou/tren/tramvai la {rand['dist_statie_m']:.0f} m{statie}")
    parti.append(f"{rand['n_noapte']} baruri și {rand['n_restaurante']} restaurante/cafenele pe 300 m")
    parti.append(f"{rand['n_cultura']} muzee/obiective pe 1 km")
    if rand["n_parcuri"]:
        parti.append(f"{rand['n_parcuri']} parcuri pe 500 m")
    return "; ".join(parti)


def _cheie_geoapify() -> str | None:
    cale = ROOT / "cheie_geoapify.txt"
    return cale.read_text(encoding="utf-8").strip() if cale.exists() else None


def detalii_live(oras: str, listing_id: int) -> dict | None:
    cache = CACHE_DIR / "geoapify" / f"{listing_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    cheie = _cheie_geoapify()
    if not cheie:
        return None
    rand = incarca_listings(oras).set_index("listing_id").loc[listing_id]
    lat, lon = rand["latitude"], rand["longitude"]
    categorii = {"public_transport": "transport", "catering.restaurant": "restaurante", "catering.cafe": "cafenele",
                 "catering.bar": "baruri", "tourism.sights": "obiective", "leisure.park": "parcuri",
                 "commercial.supermarket": "supermarketuri"}
    try:
        locuri = requests.get("https://api.geoapify.com/v2/places", timeout=30, params={
            "categories": ",".join(categorii), "filter": f"circle:{lon},{lat},500", "bias": f"proximity:{lon},{lat}",
            "limit": 200, "apiKey": cheie}).json()
        izocrona = requests.get("https://api.geoapify.com/v1/isoline", timeout=30, params={
            "lat": lat, "lon": lon, "type": "time", "mode": "walk", "range": 600, "apiKey": cheie}).json()
    except (requests.RequestException, ValueError):
        return None
    pe_categorii: dict[str, list[str]] = {}
    for f in locuri.get("features", []):
        nume = f["properties"].get("name")
        for c, eticheta in categorii.items():
            if nume and any(x.startswith(c) for x in f["properties"]["categories"]):
                lista = pe_categorii.setdefault(eticheta, [])
                if nume not in lista and len(lista) < 5:
                    lista.append(nume)
    rez = {"locuri": pe_categorii, "izocrona": izocrona}
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(rez, ensure_ascii=False), encoding="utf-8")
    return rez


if __name__ == "__main__":
    for o in ["barcelona", "amsterdam"]:
        im = imprejurimi(o)
        poi = incarca_poi(o)
        print(f"\n{o}: {len(poi)} puncte de interes", poi["categorie"].value_counts().to_dict())
        print(im[[f"n_{c}" for c in CATEGORII] + ["dist_statie_m"]].median().round(0).to_dict())
        for eticheta, col in [("cea mai animată", "viata_noapte"), ("cea mai liniștită", "liniste")]:
            lid = im[col].idxmax()
            print(f"  {eticheta}: {lid} -> {descriere(im.loc[lid])}")
