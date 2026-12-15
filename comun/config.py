"""Cai si constante comune. Nu se modifica fara acordul amandurora."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"  # rezultate intermediare (similaritati, features); fiecare isi pune fisierele aici
CACHE_DIR.mkdir(exist_ok=True)

ORASE = ["barcelona", "amsterdam"]

SURSE = {
    "barcelona": "https://data.insideairbnb.com/spain/catalonia/barcelona/2026-09-17/data",
    "amsterdam": "https://data.insideairbnb.com/the-netherlands/north-holland/amsterdam/2026-09-16/data",
}

COORDONATE_CENTRU = {
    "barcelona": (41.387, 2.170),
    "amsterdam": (52.373, 4.893),
}

TOP_K = 10


def cale_listings(oras: str) -> Path:
    return DATA_DIR / oras / "listings.csv.gz"


def cale_reviews(oras: str) -> Path:
    return DATA_DIR / oras / "reviews.csv.gz"
