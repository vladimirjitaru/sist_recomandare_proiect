"""Integrarea cu Recombee: items, users, purchases, interactiuni live si recomandari. (Catalin)

Credentialele stau in .env, in radacina proiectului (vezi .env.example).

Incarcare (din folderul proiectului):
    python catalin/recombee_io.py incarca                 # baza de demo
    python catalin/recombee_io.py incarca --evaluare      # baza de evaluare (fara sederile ascunse)
"""
import argparse
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from recombee_api_client.api_client import RecombeeClient, Region  # noqa: E402
from recombee_api_client.api_requests import (  # noqa: E402
    AddBookmark,
    AddDetailView,
    AddItemProperty,
    AddPurchase,
    Batch,
    RecommendItemsToUser,
    SetItemValues,
)

from catalin.incarcare import incarca_interactiuni, toate_cazarile  # noqa: E402
from comun.config import CACHE_DIR, ROOT  # noqa: E402
from comun.interfata import Context  # noqa: E402

load_dotenv(ROOT / ".env")

MAX_ITEME = 18000  # limita planului gratuit e de cca. 20.000
SEED = 42
FISIER_ESANTION = CACHE_DIR / "recombee_esantion.csv"
UTILIZATOR_DEMO = 10881160

PROPRIETATI = {
    "nume": "string",
    "oras": "string",
    "tip_camera": "string",
    "cartier": "string",
    "persoane": "int",
    "pret": "double",
    "rating": "double",
    "nr_recenzii": "int",
}


def _variabile(evaluare: bool) -> tuple[str, str]:
    prefix = "RECOMBEE_EVAL_" if evaluare else "RECOMBEE_"
    return os.getenv(prefix + "DB_ID", ""), os.getenv(prefix + "PRIVATE_TOKEN", "")


def configurat(evaluare: bool = False) -> bool:
    return all(_variabile(evaluare))


@lru_cache(maxsize=2)
def client(evaluare: bool = False) -> RecombeeClient:
    baza, token = _variabile(evaluare)
    if not baza or not token:
        raise RuntimeError("Lipsesc credentialele Recombee din .env (vezi .env.example).")
    return RecombeeClient(baza, token, region=Region[os.getenv("RECOMBEE_REGION", "EU_WEST")])


def esantion() -> list[int]:
    """Cazarile urcate in Recombee: esantion stratificat pe oras, tip de camera si numar de recenzii.

    Se face o singura data si se salveaza, ca baza de demo si cea de evaluare sa aiba aceleasi items.
    """
    if FISIER_ESANTION.exists():
        return pd.read_csv(FISIER_ESANTION)["listing_id"].tolist()
    cazari = toate_cazarile()
    grupe = pd.cut(cazari["number_of_reviews"], [-1, 0, 10, 100, float("inf")], labels=["0", "1-10", "11-100", "100+"])
    fractie = min(1.0, MAX_ITEME / len(cazari))
    ales = cazari.groupby(["oras", "room_type", grupe], observed=True).sample(frac=fractie, random_state=SEED)
    ids = sorted(int(i) for i in ales.index)
    pd.DataFrame({"listing_id": ids}).to_csv(FISIER_ESANTION, index=False)
    return ids


def _trimite(c: RecombeeClient, cereri: list, eticheta: str, lot: int = 1000) -> None:
    erori = []
    for inceput in range(0, len(cereri), lot):
        raspunsuri = c.send(Batch(cereri[inceput:inceput + lot]))
        erori += [r for r in raspunsuri if r["code"] not in (200, 201, 409)]  # 409 = exista deja
        print(f"  {eticheta}: {min(inceput + lot, len(cereri))}/{len(cereri)}", flush=True)
    if erori:
        raise RuntimeError(f"{len(erori)} cereri esuate la {eticheta}; prima: {erori[0]}")


def _valori(rand: pd.Series) -> dict:
    brut = {
        "nume": rand["name"],
        "oras": rand["oras"],
        "tip_camera": rand["room_type"],
        "cartier": rand["neighbourhood_cleansed"],
        "persoane": rand["accommodates"],
        "pret": rand["price"],
        "rating": rand["review_scores_rating"],
        "nr_recenzii": rand["number_of_reviews"],
    }
    converteste = {"string": str, "int": int, "double": float}
    return {nume: converteste[PROPRIETATI[nume]](v) for nume, v in brut.items() if pd.notna(v)}


def _sederi_de_incarcat(iteme: list[int], evaluare: bool, max_utilizatori: int, utilizatori_test: int) -> pd.DataFrame:
    """Sederile (pe cazarile din esantion) ale unui numar limitat de utilizatori cu cel putin 2 sederi."""
    obligatorii = {UTILIZATOR_DEMO}
    if evaluare:
        from catalin import evaluare as ev

        cazuri = ev.set_de_test(utilizatori_test, ev.SEED, frozenset(iteme))
        sederi = ev.date_de_antrenare(cazuri)
        obligatorii = {c["user_id"] for c in cazuri}
    else:
        sederi = incarca_interactiuni()

    sederi = sederi[sederi["listing_id"].isin(iteme)]
    numar = sederi.groupby("reviewer_id").size()
    ceilalti = numar[(numar >= 2) & ~numar.index.isin(obligatorii)]
    extra = ceilalti.sample(min(len(ceilalti), max(0, max_utilizatori - len(obligatorii))), random_state=SEED)
    return sederi[sederi["reviewer_id"].isin(obligatorii | set(extra.index))]


def incarca(evaluare: bool = False, max_utilizatori: int = 5000, utilizatori_test: int = 2000) -> None:
    c = client(evaluare)
    iteme = esantion()
    print(f"{len(iteme)} items")
    _trimite(c, [AddItemProperty(nume, tip) for nume, tip in PROPRIETATI.items()], "proprietati")

    cazari = toate_cazarile().loc[iteme]
    _trimite(c, [SetItemValues(str(i), _valori(r), cascade_create=True) for i, r in cazari.iterrows()], "items")

    sederi = _sederi_de_incarcat(iteme, evaluare, max_utilizatori, utilizatori_test)
    print(f"{sederi['reviewer_id'].nunique()} utilizatori, {len(sederi)} sederi")
    cereri = [
        AddPurchase(str(u), str(i), timestamp=d.strftime("%Y-%m-%dT00:00:00Z"), cascade_create=True)
        for u, i, d in zip(sederi["reviewer_id"], sederi["listing_id"], sederi["date"])
    ]
    _trimite(c, cereri, "purchases")


# --- interactiuni live (din UI) ---

def log_view(user_id: str, listing_id: int) -> None:
    client().send(AddDetailView(str(user_id), str(listing_id), cascade_create=True))


def log_bookmark(user_id: str, listing_id: int) -> None:
    client().send(AddBookmark(str(user_id), str(listing_id), cascade_create=True))


def log_purchase(user_id: str, listing_id: int) -> None:
    client().send(AddPurchase(str(user_id), str(listing_id), cascade_create=True))


def recomanda_recombee(context: Context, k: int = 10, evaluare: bool = False, user_id: str = None) -> pd.DataFrame:
    """Top k de la Recombee, in formatul listing_id, scor, motiv. Scorul reflecta doar pozitia in lista."""
    utilizator = user_id or context.get("user_id") or "anonim"
    conditii = [f"'oras' == \"{context['oras']}\"", f"'persoane' >= {int(context['persoane'])}"]
    if context["buget_max"] is not None:
        conditii.append(f"'pret' <= {float(context['buget_max'])}")

    raspuns = client(evaluare).send(
        RecommendItemsToUser(str(utilizator), k, filter=" and ".join(conditii), cascade_create=True)
    )
    ids = [int(r["id"]) for r in raspuns["recomms"]]
    return pd.DataFrame({
        "listing_id": ids,
        "scor": [1 - pozitie / len(ids) for pozitie in range(len(ids))],
        "motiv": "recomandat de Recombee",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incarca datele in Recombee.")
    parser.add_argument("comanda", choices=["incarca"])
    parser.add_argument("--evaluare", action="store_true")
    parser.add_argument("--utilizatori", type=int, default=5000)
    parser.add_argument("--utilizatori-test", type=int, default=2000, help="acelasi numar ca la evaluare.py")
    args = parser.parse_args()
    incarca(args.evaluare, args.utilizatori, args.utilizatori_test)
