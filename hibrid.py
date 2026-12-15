"""Combinarea celor 4 scoruri: scor = a*content + b*CF + c*popularitate + d*meteo.

Ponderile depind de cat stim despre utilizator. Cele pentru utilizatorii cu istoric sunt calibrate cu calibrare_ponderi.py
pe 1.760 de utilizatori de validare (alti decat cei din catalin/evaluare.py): cea mai buna combinatie dupa NDCG@10.
Cele pentru utilizatorul nou nu se pot calibra offline (nu avem raspunsuri reale la chestionar).
"""
import pandas as pd

from catalin.cf import scor_cf
from catalin.popularitate import scor_popularitate
from comun.config import TOP_K
from comun.interfata import Context, verifica_scor
from vladimir.candidati import candidati as gaseste_candidati
from vladimir.content import scor_content
from vladimir.meteo import scor_meteo

COMPONENTE = {
    "content": scor_content,
    "cf": scor_cf,
    "popularitate": scor_popularitate,
    "meteo": scor_meteo,
}


def ponderi(context: Context) -> dict[str, float]:
    n = len(context["istoric"])
    if n == 0 and not context["chestionar"]:
        return {"content": 0.0, "cf": 0.0, "popularitate": 0.8, "meteo": 0.2}
    if n == 0:
        return {"content": 0.6, "cf": 0.0, "popularitate": 0.2, "meteo": 0.2}
    if n < 5:
        return {"content": 0.6, "cf": 0.1, "popularitate": 0.2, "meteo": 0.1}  # validare: NDCG@10 1,18% -> 1,64%
    return {"content": 0.5, "cf": 0.1, "popularitate": 0.2, "meteo": 0.2}  # validare: NDCG@10 0,37% -> 0,61%


def recomanda(context: Context, k: int = TOP_K) -> pd.DataFrame:
    """Top k cazari: listing_id, scor, motiv + scorul fiecarei componente."""
    cand = gaseste_candidati(context)
    w = ponderi(context)
    total = pd.DataFrame({"listing_id": cand, "scor": 0.0, "motiv": ""})
    contributie_max = pd.Series(0.0, index=total.index)
    for nume, functie in COMPONENTE.items():
        df = functie(context, cand)
        verifica_scor(df, cand, nume)
        df = df.set_index("listing_id").reindex(total["listing_id"]).reset_index()
        contributie = w[nume] * df["scor"]
        total[nume] = df["scor"]
        total["scor"] += contributie
        # motivul afisat = al componentei care a contribuit cel mai mult
        mai_mare = (contributie > contributie_max) & (df["motiv"] != "")
        total.loc[mai_mare, "motiv"] = df.loc[mai_mare, "motiv"]
        contributie_max = contributie_max.where(~mai_mare, contributie)
    return total.sort_values("scor", ascending=False).head(k).reset_index(drop=True)


if __name__ == "__main__":
    from comun.interfata import context_exemplu

    print(recomanda(context_exemplu()))
