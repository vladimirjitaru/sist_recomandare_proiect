"""Chestionarul de onboarding -> tinte pentru profilul content-based. (Vladimir)

Formatul raspunsurilor (context["chestionar"]), de folosit si in formularul din app.py:
    {
        "tip_calatorie": "cuplu",                 # una din OPTIUNI["tip_calatorie"]
        "facilitati": ["ac", "balcon_terasa"],    # chei din vladimir.facilitati.FACILITATI (eticheta = FACILITATI[k][0])
        "zona": "animata",                        # una din OPTIUNI["zona"]
        "interese": ["cultura", "gastronomie"],   # chei din OPTIUNI["interese"] (oricate)
    }
Orice camp poate lipsi. Bugetul si numarul de persoane vin din context, nu din chestionar.
"""
import numpy as np

from vladimir.facilitati import FACILITATI

OPTIUNI = {
    "tip_calatorie": {"solo": "Singur(ă)", "cuplu": "În cuplu", "familie": "Familie cu copii",
                      "prieteni": "Cu prietenii", "business": "Interes de serviciu"},
    "zona": {"animata": "Zonă animată, aproape de centru", "linistita": "Zonă liniștită", "indiferent": "Nu contează"},
    "interese": {"cultura": "Muzee și obiective turistice", "natura": "Parcuri și natură",
                 "gastronomie": "Restaurante și cafenele", "noapte": "Viață de noapte"},
    "facilitati": {k: eticheta for k, (eticheta, _) in FACILITATI.items()},
}

CHESTIONAR_EXEMPLU = {"tip_calatorie": "cuplu", "facilitati": ["ac", "balcon_terasa"], "zona": "animata",
                      "interese": ["cultura"]}

# ce inseamna fiecare tip de calatorie, in caracteristicile din content.PONDERI (unitati reale)
_TIP_CALATORIE = {
    "solo": {"tip_camera_privata": 1, "tip_intreg": 0},
    "cuplu": {"tip_intreg": 1, "dormitoare": 1},
    "familie": {"tip_intreg": 1, "dormitoare": 2, "copii": 1, "bucatarie": 1, "masina_spalat": 1},
    "prieteni": {"tip_intreg": 1, "dormitoare": 2, "bai": 2},
    "business": {"spatiu_lucru": 1, "wifi": 1, "self_checkin": 1, "transport": 0.85},
}
# scorurile de imprejurimi (geo.py) sunt percentile in oras: 0.85 = mai mult decat la 85% din cazari
_ZONA = {"animata": {"viata_noapte": 0.85, "dist_centru_km": 1.5}, "linistita": {"viata_noapte": 0.15}}
_INTERESE = {"cultura": {"cultura": 0.85}, "natura": {"verdeata": 0.85},
             "gastronomie": {"restaurante": 0.85}, "noapte": {"viata_noapte": 0.9}}


def tinte_chestionar(chestionar: dict | None, context: dict) -> dict[str, float]:
    """Valorile dorite pentru caracteristicile pe care chestionarul le precizeaza; {} daca nu e completat."""
    if not chestionar:
        return {}
    t: dict[str, float] = {"persoane": context["persoane"]}
    if context.get("buget_max"):
        t["pret_log"] = float(np.log(0.8 * context["buget_max"]))  # tinta: putin sub plafon
    t.update(_TIP_CALATORIE.get(chestionar.get("tip_calatorie"), {}))
    t.update(_ZONA.get(chestionar.get("zona"), {}))
    for i in chestionar.get("interese", []):
        t.update(_INTERESE.get(i, {}))
    for f in chestionar.get("facilitati", []):
        if f in FACILITATI:
            t[f] = 1.0
    return t
