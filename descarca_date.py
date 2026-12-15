"""Descarca listings, reviews, calendar (Inside Airbnb) si punctele de interes (OpenStreetMap) in data/ (doar ce lipseste)."""
import requests

from comun.config import DATA_DIR, ORASE, SURSE

for oras in ORASE:
    (DATA_DIR / oras).mkdir(parents=True, exist_ok=True)
    for fisier in ["listings.csv.gz", "reviews.csv.gz", "calendar.csv.gz"]:
        dest = DATA_DIR / oras / fisier
        if dest.exists():
            print("exista deja:", dest)
            continue
        print("descarc:", dest)
        with requests.get(f"{SURSE[oras]}/{fisier}", stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for bucata in r.iter_content(1 << 20):
                    f.write(bucata)

# punctele de interes din OpenStreetMap pentru imprejurimi (vladimir/geo.py); au nevoie de listings
from vladimir.geo import cale_poi, descarca_poi  # noqa: E402

for oras in ORASE:
    if cale_poi(oras).exists():
        print("exista deja:", cale_poi(oras))
    else:
        print("descarc punctele de interes:", cale_poi(oras))
        descarca_poi(oras)
