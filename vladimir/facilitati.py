"""Grupuri de facilitati: cele ~4.300 de denumiri din amenities -> 20 de caracteristici. (Vladimir)"""
import re

import pandas as pd

# cheie -> (eticheta pentru utilizator, expresie cautata in fiecare amenity, scris cu litere mici)
FACILITATI = {
    "wifi": ("Wi-Fi", r"\bwifi\b"),
    "bucatarie": ("bucătărie", r"^kitchen$|kitchenette"),
    "ac": ("aer condiționat", r"air conditioning|^ac -|central air"),
    "incalzire": ("încălzire", r"heating"),
    "masina_spalat": ("mașină de spălat", r"(?<!dish)washer"),
    "masina_vase": ("mașină de spălat vase", r"dishwasher"),
    "balcon_terasa": ("balcon / terasă", r"balcony|patio|terrace"),
    "lift": ("lift", r"elevator"),
    "piscina": ("piscină", r"\bpool\b(?! table)"),
    "parcare": ("parcare", r"parking"),
    "spatiu_lucru": ("spațiu de lucru", r"workspace"),
    "tv": ("TV", r"\btv\b|hdtv"),
    "self_checkin": ("self check-in", r"self check-in"),
    "animale": ("animale acceptate", r"pets allowed"),
    "copii": ("dotări pentru copii", r"crib|high chair|children|pack .?n play"),
    "cada": ("cadă", r"bathtub"),
    "vedere": ("vedere frumoasă", r"view"),
    "plaja": ("aproape de apă / plajă", r"beach access|beachfront|waterfront"),
    "gradina": ("grădină", r"backyard|garden(?! view)"),
    "cafea": ("espressor / cafea", r"coffee|cafe"),
}

_REGEX = {k: re.compile(rx) for k, (_, rx) in FACILITATI.items()}


def are_facilitati(amenities: pd.Series) -> pd.DataFrame:
    """Coloane 0/1, cate una pentru fiecare grup din FACILITATI."""
    return pd.DataFrame(
        {k: amenities.map(lambda lista, r=r: any(r.search(a) for a in lista)).astype(float) for k, r in _REGEX.items()},
        index=amenities.index,
    )
