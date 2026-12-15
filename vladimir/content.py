"""Content-based: profilul utilizatorului vs. vectorii cazarilor, similaritate cosinus. (Vladimir)

Vector cazare = caracteristici structurate (pret, distanta la centru, capacitate, scoruri, tip, 20 de facilitati,
5 scoruri de imprejurimi din geo.py),
standardizate (medie 0, abatere 1) si ponderate pe grupuri, plus TF-IDF pe titlu + descriere.
Profil utilizator = media vectorilor cazarilor din istoric si/sau tintele din chestionar.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from comun.config import CACHE_DIR, ORASE, cale_listings
from comun.interfata import Context, scor_gol
from vladimir.chestionar import tinte_chestionar
from vladimir.facilitati import FACILITATI, are_facilitati
from vladimir.geo import cale_poi, imprejurimi
from vladimir.listings import incarca_toate

TIPURI = {"Entire home/apt": "tip_intreg", "Private room": "tip_camera_privata",
          "Shared room": "tip_camera_comuna", "Hotel room": "tip_hotel"}
# scoruri de imprejurimi din geo.py (percentile in oras, intre 0 si 1)
GEO = ["transport", "viata_noapte", "restaurante", "cultura", "verdeata"]
# standardizate in cadrul orasului: "ieftin" in Amsterdam nu inseamna acelasi pret ca in Barcelona
PE_ORAS = ["pret_log", "dist_centru_km"]

PONDERI = {
    "pret_log": 1.5, "dist_centru_km": 1.0, "persoane": 0.7, "dormitoare": 0.7, "bai": 0.5,
    "rating": 0.5, "curatenie": 0.4, "locatie": 0.4, "valoare": 0.4,
    "transport": 0.4, "viata_noapte": 0.6, "restaurante": 0.3, "cultura": 0.4, "verdeata": 0.4,
    **{t: 1.0 for t in TIPURI.values()},
    **{k: 0.4 for k in FACILITATI},
}
PONDERE_TEXT = 0.3  # cat conteaza descrierea fata de caracteristicile structurate (doar cand exista istoric)
# cuvinte prea generale ca sa explice o recomandare
STOP_EXTRA = {"barcelona", "amsterdam", "apartment", "apartments", "flat", "room", "rooms", "bedroom", "bedrooms",
              "located", "city", "center", "centre", "br", "apt", "studio", "home", "house", "place", "stay",
              "fee", "fees", "additional", "tax", "bed", "beds", "guest", "guests", "connections", "minutes",
              "walk", "walking", "perfect", "enjoy", "available", "just", "min", "license", "registration",
              "check", "cost", "costs", "price", "night", "nights", "newly", "new", "time", "free", "paid",
              "included", "maximum", "number", "charged", "booked", "scheduled", "hour", "note", "floor", "area",
              "hutb", "nra", "esfcntp", "hut"}  # ultimele: prefixe ale numerelor de licenta


def caracteristici_brute(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame({
        "oras": df["oras"].values,
        "pret_log": np.log(df["pret"]).values,
        "dist_centru_km": df["dist_centru_km"].values,
        "persoane": df["accommodates"].values,
        "dormitoare": df["bedrooms"].values,
        "bai": df["bai"].values,
        "rating": df["review_scores_rating"].values,
        "curatenie": df["review_scores_cleanliness"].values,
        "locatie": df["review_scores_location"].values,
        "valoare": df["review_scores_value"].values,
    }, index=pd.Index(df["listing_id"].values, name="listing_id"))
    for tip, col in TIPURI.items():
        f[col] = (df["room_type"] == tip).astype(float).values
    geo = pd.concat([imprejurimi(o)[GEO] for o in df["oras"].unique()])
    f[GEO] = geo[~geo.index.duplicated()].reindex(f.index).values
    return f.join(are_facilitati(df.set_index("listing_id")["amenities"]))


def _statistici(brut: pd.DataFrame) -> dict:
    num = brut.drop(columns="oras")
    st = {"medie": num.mean(), "abatere": num.std().replace(0, 1), "oras": {}}
    for oras, g in brut.groupby("oras"):
        st["oras"][oras] = (g[PE_ORAS].mean(), g[PE_ORAS].std())
    return st


def standardizeaza(brut: pd.DataFrame, st: dict, oras: pd.Series) -> pd.DataFrame:
    """(x - medie) / abatere; valorile lipsa devin 0 = media (neutru)."""
    z = (brut[list(PONDERI)] - st["medie"]) / st["abatere"]
    for o, (m, s) in st["oras"].items():
        rand = (oras == o).values
        z.loc[rand, PE_ORAS] = ((brut.loc[rand, PE_ORAS] - m) / s).values
    return z.fillna(0.0)


def _construieste_model() -> dict:
    df = incarca_toate()
    brut = caracteristici_brute(df)
    st = _statistici(brut)
    z = standardizeaza(brut, st, brut["oras"]).astype(np.float32)
    tfidf = TfidfVectorizer(max_features=20_000, min_df=3, sublinear_tf=True, strip_accents="unicode",
                            stop_words=list(ENGLISH_STOP_WORDS | STOP_EXTRA), token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    text = tfidf.fit_transform((df["name"].fillna("") + ". " + df["description"]).values)
    return {"z": z, "oras": brut["oras"], "st": st, "text": text.tocsr(), "termeni": tfidf.get_feature_names_out(),
            "poz": pd.Series(np.arange(len(z)), index=z.index)}


@lru_cache(maxsize=None)  # in memorie: la evaluare se apeleaza de mii de ori
def incarca_model() -> dict:
    """Modelul se reconstruieste cand se schimba datele sau codul care il produce."""
    cache = CACHE_DIR / "content_model.pkl"
    cod = Path(__file__).parent
    surse = ([cale_listings(o) for o in ORASE] + [cale_poi(o) for o in ORASE]
             + [cod / f for f in ("content.py", "facilitati.py", "geo.py", "listings.py")])
    sursa = max(s.stat().st_mtime for s in surse if s.exists())
    if cache.exists() and cache.stat().st_mtime > sursa:
        return pd.read_pickle(cache)
    model = _construieste_model()
    pd.to_pickle(model, cache)
    return model


def profil_istoric(model: dict, istoric: list[int]):
    """Media vectorilor (structurati si text) ai cazarilor din istoric care exista in date."""
    ids = [i for i in istoric if i in model["poz"].index]
    if not ids:
        return None, None
    poz = model["poz"][ids].values
    text = np.asarray(model["text"][poz].mean(axis=0)).ravel()
    return model["z"].iloc[poz].mean().values, (text if text.any() else None)


def profil_chestionar(model: dict, context: Context):
    """Tintele din chestionar (in unitati reale) trecute in acelasi spatiu standardizat; restul = 0 (neutru)."""
    tinte = tinte_chestionar(context.get("chestionar"), context)
    if not tinte:
        return None
    brut = pd.DataFrame([tinte], columns=list(PONDERI), dtype=float)
    return standardizeaza(brut, model["st"], pd.Series([context["oras"]])).iloc[0].values


_TEXTE = {  # caracteristica -> (text cand e peste medie, text cand e sub medie)
    "pret_log": ("segment premium", "preț avantajos"),
    "dist_centru_km": ("", "aproape de centru"),  # "departe" se exprima prin "zona linistita" (viata_noapte)
    "persoane": ("spațioasă, pentru grupuri", "potrivită pentru 1–2 persoane"),
    "dormitoare": ("mai multe dormitoare", ""),
    "bai": ("mai multe băi", ""),
    "rating": ("rating foarte bun", ""),
    "curatenie": ("curățenie apreciată", ""),
    "locatie": ("locație apreciată de oaspeți", ""),
    "valoare": ("raport calitate-preț bun", ""),
    "tip_intreg": ("apartament întreg", ""),
    "tip_camera_privata": ("cameră privată", ""),
    "tip_camera_comuna": ("cameră comună, buget mic", ""),
    "tip_hotel": ("cameră de hotel", ""),
    "transport": ("aproape de metrou/tramvai", ""),
    "viata_noapte": ("zonă animată, cu baruri și restaurante", "zonă liniștită"),
    "restaurante": ("multe restaurante și cafenele în jur", ""),
    "cultura": ("aproape de muzee și obiective", ""),
    "verdeata": ("aproape de parcuri", ""),
}


def _motiv(dim: str, x: float) -> str:
    """Explicatia pentru caracteristica ce contribuie cel mai mult la similaritate (x = valoarea standardizata)."""
    if dim in FACILITATI:
        return f"are {FACILITATI[dim][0]}" if x > 0 else ""
    return _TEXTE[dim][0 if x > 0 else 1]


def _motive(contributii: np.ndarray, x: np.ndarray, dims: list[str], cate: int = 2) -> list[str]:
    """Primele `cate` caracteristici care apropie cazarea de profil, ca text."""
    ordine = np.argsort(-contributii, axis=1)[:, :cate + 4]  # cateva in plus: unele nu au text
    rezultat = []
    for c, v, rand in zip(contributii, x, ordine):
        motive = []
        for j in rand:
            if c[j] <= 0 or len(motive) == cate:
                break
            m = _motiv(dims[j], v[j])
            if m and m not in motive:
                motive.append(m)
        rezultat.append(", ".join(motive))
    return rezultat


def _termeni_comuni(randuri, p_text: np.ndarray, termeni: np.ndarray, cate: int = 2, din_top: int = 30) -> list[str]:
    """Cuvintele din descriere care conteaza cel mai mult si la cazare, si in profil (ex. "terrace, penthouse").

    Doar dintre primele `din_top` cuvinte ale profilului, ca explicatia sa arate ce e caracteristic utilizatorului.
    """
    p_top = np.zeros_like(p_text)
    idx = np.argsort(-p_text)[:din_top]
    p_top[idx] = p_text[idx]
    prod = randuri.tocsr(copy=True)
    prod.data *= p_top[prod.indices]  # greutate in descriere x greutate in profil
    prod.eliminate_zeros()  # raman doar cuvintele comune
    rezultat = []
    for i in range(prod.shape[0]):
        a, b = prod.indptr[i], prod.indptr[i + 1]
        top = np.argsort(-prod.data[a:b])[:cate]
        rezultat.append(", ".join(termeni[prod.indices[a:b][top]]))
    return rezultat


def scor_content(context: Context, candidati: list[int]) -> pd.DataFrame:
    if not candidati:
        return scor_gol(candidati)
    model = incarca_model()
    p_ist, p_text = profil_istoric(model, context.get("istoric") or [])
    p_ch = profil_chestionar(model, context)
    profile = [p for p in (p_ist, p_ch) if p is not None]
    if not profile:
        return scor_gol(candidati)

    w = np.array([PONDERI[d] for d in model["z"].columns], dtype=np.float32)
    pw = np.mean(profile, axis=0) * w
    poz = model["poz"].reindex(candidati)
    x = np.zeros((len(candidati), len(w)), dtype=np.float32)
    gasit = poz.notna().values
    x[gasit] = model["z"].values[poz[gasit].astype(int)]
    xw = x * w
    cos = xw @ pw / (np.linalg.norm(xw, axis=1) * np.linalg.norm(pw) + 1e-9)
    scor = (cos + 1) / 2

    motive = _motive(xw * pw, x, list(model["z"].columns))

    if p_text is not None:
        randuri = model["text"][poz[gasit].astype(int)]
        t = np.zeros(len(candidati))
        t[gasit] = randuri @ p_text / (np.linalg.norm(p_text) + 1e-9)
        scor = (1 - PONDERE_TEXT) * scor + PONDERE_TEXT * t
        cuvinte = iter(_termeni_comuni(randuri, p_text, model["termeni"]))
        for i in np.flatnonzero(gasit):
            c = next(cuvinte)
            if c:
                motive[i] = f"descriere asemănătoare ({c})" + (f", {motive[i]}" if motive[i] else "")
    return pd.DataFrame({"listing_id": candidati, "scor": np.clip(scor, 0, 1).astype(float), "motiv": motive})
