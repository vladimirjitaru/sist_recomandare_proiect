"""Context meteo: vremea din perioada sejurului favorizeaza anumite cazari. (Vladimir)

Sursa: Open-Meteo (gratuit, fara cheie).
- sejur in urmatoarele 16 zile -> prognoza (api.open-meteo.com/v1/forecast)
- mai tarziu -> media acelorasi zile din ultimii 3 ani (archive-api.open-meteo.com), adica vremea "obisnuita"

Vremea se reduce la conditii (canicula, cald, placut, racoros, frig + ploaie), iar fiecare conditie cere anumite
caracteristici ale cazarii: canicula -> aer conditionat, piscina; ploaie -> statie de metrou si muzee aproape;
vreme frumoasa -> terasa, parcuri; frig -> incalzire, cada.
scor = media ponderata a caracteristicilor cerute (facilitati 0/1 + scoruri de imprejurimi din geo.py).
"""
import json
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

from comun.config import CACHE_DIR, COORDONATE_CENTRU
from comun.interfata import Context, scor_gol
from vladimir.facilitati import FACILITATI, are_facilitati
from vladimir.geo import imprejurimi
from vladimir.listings import incarca_listings

ZILE_PROGNOZA = 16
ANI_ISTORIC = 3
PRAG_PLOAIE_MM = 1.0  # o zi cu cel putin 1 mm conteaza ca zi ploioasa

# conditie -> {caracteristica: pondere}; caracteristicile sunt chei din FACILITATI sau scoruri din geo.py
CERINTE = {
    "canicula": {"ac": 1.0, "piscina": 0.5, "plaja": 0.3, "verdeata": 0.2},
    "cald": {"ac": 0.6, "piscina": 0.4, "plaja": 0.4, "balcon_terasa": 0.3},
    "placut": {"balcon_terasa": 0.6, "gradina": 0.3, "verdeata": 0.4, "vedere": 0.3},
    "racoros": {"incalzire": 0.6, "cultura": 0.3, "restaurante": 0.2},
    "frig": {"incalzire": 1.0, "cada": 0.4, "cultura": 0.3},
    "ploaie": {"transport": 0.8, "cultura": 0.6},
}
DESCRIERE_CONDITIE = {"canicula": "caniculă", "cald": "vreme caldă", "placut": "vreme frumoasă",
                      "racoros": "vreme răcoroasă", "frig": "frig", "ploaie": "ploaie"}
ETICHETE_GEO = {"transport": "aproape de metrou/tramvai", "cultura": "aproape de muzee și obiective",
                "verdeata": "aproape de parcuri", "restaurante": "multe restaurante și cafenele în jur"}


# ---------------------------------------------------------------- vremea
def _cere(url: str, oras: str, start: date, sfarsit: date) -> pd.DataFrame:
    lat, lon = COORDONATE_CENTRU[oras]
    r = requests.get(url, timeout=30, params={
        "latitude": lat, "longitude": lon, "timezone": "auto",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "start_date": start.isoformat(), "end_date": sfarsit.isoformat()})
    r.raise_for_status()
    d = pd.DataFrame(r.json()["daily"])
    return d.rename(columns={"time": "data", "temperature_2m_max": "tmax", "temperature_2m_min": "tmin",
                             "precipitation_sum": "precipitatii"})


def vremea(oras: str, check_in: str, check_out: str, azi: date | None = None) -> dict:
    """{"sursa": "prognoza"/"istoric", "zile": [{data, tmax, tmin, precipitatii}, ...]} pentru noptile sejurului."""
    azi = azi or date.today()
    ci, co = date.fromisoformat(check_in), date.fromisoformat(check_out)
    ultima = co - timedelta(days=1)
    prognoza = azi <= ci and ultima < azi + timedelta(days=ZILE_PROGNOZA)
    # prognoza se schimba de la o zi la alta, deci intra si ziua de azi in numele fisierului
    cheie = f"{oras}_{check_in}_{check_out}" + (f"_prognoza_{azi}" if prognoza else "_istoric")
    cache = CACHE_DIR / "meteo" / f"{cheie}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    if prognoza:
        zile = _cere("https://api.open-meteo.com/v1/forecast", oras, ci, ultima)
        zile["ploaie"] = (zile["precipitatii"] >= PRAG_PLOAIE_MM).astype(float)
    else:
        # aceleasi zile din ultimii ani incheiati (arhiva are date doar pana acum ~5 zile)
        primul = 1
        while ultima - pd.DateOffset(years=primul) > pd.Timestamp(azi - timedelta(days=6)):
            primul += 1
        ani = []
        for n in range(primul, primul + ANI_ISTORIC):
            s, f = (ci - pd.DateOffset(years=n)).date(), (ultima - pd.DateOffset(years=n)).date()
            an = _cere("https://archive-api.open-meteo.com/v1/archive", oras, s, f).drop(columns="data")
            an["ploaie"] = (an["precipitatii"] >= PRAG_PLOAIE_MM).astype(float)
            ani.append(an)
        zile = sum(ani) / len(ani)  # ploaie = in ce parte din ani a plouat in ziua respectiva
        zile.insert(0, "data", pd.date_range(ci, ultima).strftime("%Y-%m-%d"))
    rez = {"sursa": "prognoza" if prognoza else "istoric", "zile": zile.round(1).to_dict("records")}
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(rez), encoding="utf-8")
    return rez


def conditii(v: dict) -> list[str]:
    """Vremea sejurului -> conditiile care influenteaza alegerea cazarii."""
    z = pd.DataFrame(v["zile"])
    tmax = z["tmax"].mean()
    if tmax >= 30:
        rez = ["canicula"]
    elif tmax >= 24:
        rez = ["cald"]
    elif tmax >= 17:
        rez = ["placut"]
    elif tmax >= 10:
        rez = ["racoros"]
    else:
        rez = ["frig"]
    if z["ploaie"].mean() >= 0.4:
        rez.append("ploaie")
        if "placut" in rez:
            rez.remove("placut")  # terasa nu mai e un argument daca ploua
    return rez


def rezumat(context: Context) -> str:
    """Text pentru utilizator, de ex. "Prognoză 20–22.12: 13–16°C, fără ploaie → vreme răcoroasă"."""
    try:
        v = vremea(context["oras"], context["check_in"], context["check_out"])
    except requests.RequestException:
        return "Vremea nu este disponibilă acum."
    z = pd.DataFrame(v["zile"])
    if v["sursa"] == "prognoza":
        sursa = "Prognoză"
        ploioase = int(z["ploaie"].sum())
        ploaie = f"ploaie în {ploioase} din {len(z)} zile" if ploioase else "fără ploaie"
    else:
        sursa = f"De obicei (media ultimilor {ANI_ISTORIC} ani)"
        ploaie = f"șanse de ploaie {z['ploaie'].mean():.0%} pe zi"
    perioada = f"{z['data'].iloc[0][8:10]}.{z['data'].iloc[0][5:7]}–{z['data'].iloc[-1][8:10]}.{z['data'].iloc[-1][5:7]}"
    cond = ", ".join(DESCRIERE_CONDITIE[c] for c in conditii(v))
    return f"{sursa} {perioada}: {z['tmin'].min():.0f}–{z['tmax'].max():.0f}°C, {ploaie} → {cond}"


# ---------------------------------------------------------------- scorul
@lru_cache(maxsize=None)
def _caracteristici(oras: str) -> pd.DataFrame:
    """Facilitatile (0/1) si scorurile de imprejurimi ale tuturor cazarilor din oras, calculate o singura data."""
    df = incarca_listings(oras).set_index("listing_id")
    return are_facilitati(df["amenities"]).join(imprejurimi(oras)[list(ETICHETE_GEO)])


def _eticheta(caracteristica: str) -> str:
    if caracteristica in FACILITATI:
        return f"are {FACILITATI[caracteristica][0]}"
    return ETICHETE_GEO[caracteristica]


def scor_meteo(context: Context, candidati: list[int]) -> pd.DataFrame:
    if not candidati:
        return scor_gol(candidati)
    try:
        v = vremea(context["oras"], context["check_in"], context["check_out"])
    except requests.RequestException:
        return scor_gol(candidati)  # fara retea: meteo nu influenteaza recomandarea
    cond = conditii(v)
    cerinte: dict[str, float] = {}
    for c in cond:
        for car, w in CERINTE[c].items():
            cerinte[car] = max(cerinte.get(car, 0.0), w)

    coloane = list(cerinte)
    valori = _caracteristici(context["oras"]).reindex(candidati)[coloane]
    valori = valori.fillna({c: (0.5 if c in ETICHETE_GEO else 0.0) for c in coloane}).values  # lipsa = neutru
    w = np.array([cerinte[c] for c in coloane])
    contributii = valori * w
    scor = contributii.sum(axis=1) / w.sum()

    temp = pd.DataFrame(v["zile"])["tmax"].mean()
    prefix = ("prognoză" if v["sursa"] == "prognoza" else "de obicei") + f" {temp:.0f}°C"
    if "ploaie" in cond:
        prefix += " și ploaie"
    etichete = [_eticheta(c) for c in coloane]
    ordine = np.argsort(-contributii, axis=1)[:, :2]
    motive = []
    for v, rand in zip(valori, ordine):
        bune = [etichete[j] for j in rand if v[j] >= 0.5]  # doar ce are cazarea cu adevarat
        motive.append(f"{prefix}: " + ", ".join(bune) if bune else "")
    return pd.DataFrame({"listing_id": candidati, "scor": np.clip(scor, 0, 1), "motiv": motive})


if __name__ == "__main__":
    from comun.interfata import context_exemplu, verifica_scor
    from vladimir.candidati import candidati

    for ctx in [context_exemplu(),
                {**context_exemplu(), "oras": "amsterdam"},
                {**context_exemplu(), "check_in": "2027-07-20", "check_out": "2027-07-24"},
                {**context_exemplu(), "oras": "amsterdam", "check_in": "2027-04-10", "check_out": "2027-04-13"}]:
        cand = candidati(ctx)
        rez = scor_meteo(ctx, cand)
        verifica_scor(rez, cand, "meteo")
        print(f"\n{ctx['oras']} {ctx['check_in']}→{ctx['check_out']}: {rezumat(ctx)}")
        print(rez.sort_values("scor", ascending=False).head(3).to_string(index=False))
