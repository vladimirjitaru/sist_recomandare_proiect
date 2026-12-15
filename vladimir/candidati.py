"""Filtrarea candidatilor: constrangerile dure ale cautarii. (Vladimir)"""
from datetime import date

import pandas as pd

from comun.interfata import Context
from vladimir.disponibilitate import disponibilitate
from vladimir.listings import incarca_listings


def nopti(context: Context) -> int:
    return (date.fromisoformat(context["check_out"]) - date.fromisoformat(context["check_in"])).days


def pasi_filtrare(context: Context) -> list[tuple[str, pd.DataFrame]]:
    """Fiecare pas de filtrare cu listarile ramase; util pentru a arata cat elimina fiecare constrangere."""
    df = incarca_listings(context["oras"])
    n = nopti(context)
    pasi = [("toate listările", df)]
    df = df[df["pret"].notna()]
    pasi.append(("au preț", df))
    if context.get("istoric"):
        df = df[~df["listing_id"].isin(context["istoric"])]
        pasi.append(("fără cele din istoric", df))
    df = df[df["accommodates"] >= context["persoane"]]
    pasi.append((f"≥ {context['persoane']} persoane", df))
    if context.get("buget_max"):
        df = df[df["pret"] <= context["buget_max"]]
        pasi.append((f"≤ {context['buget_max']} € / noapte", df))
    disp = disponibilitate(context["oras"], context["check_in"], context["check_out"])
    if disp is not None:
        df = df.merge(disp, on="listing_id")
        df = df[df["libera"]]
        pasi.append(("libere în toate nopțile", df))
        df = df[df["durata_ok"]]
        pasi.append((f"acceptă {n} nopți la check-in", df))
        df = df.drop(columns=["libera", "durata_ok"])
    else:
        # perioada iese din calendar (> ~1 an de la descarcare): doar regulile generale din listings
        df = df[(df["availability_365"] > 0) & ~(df["minimum_nights"] > n) & ~(df["maximum_nights"] < n)]
        pasi.append((f"acceptă {n} nopți (fără calendar)", df))
    return pasi


def candidati(context: Context) -> list[int]:
    """Id-urile cazarilor rezervabile: oras, persoane, buget, toate noptile libere, durata acceptata."""
    return pasi_filtrare(context)[-1][1]["listing_id"].tolist()


if __name__ == "__main__":
    from comun.interfata import context_exemplu

    for oras in ["barcelona", "amsterdam"]:
        ctx = {**context_exemplu(), "oras": oras}
        print(f"\n{oras}: {ctx['check_in']} → {ctx['check_out']} ({nopti(ctx)} nopți), {ctx['persoane']} pers., buget {ctx['buget_max']} €")
        for pas, df in pasi_filtrare(ctx):
            print(f"  {pas:<35} {len(df):>6}")
