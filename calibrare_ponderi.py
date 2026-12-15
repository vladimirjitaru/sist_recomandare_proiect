"""Calibrarea ponderilor din hibrid.py pe utilizatori de validare (alti utilizatori decat cei din evaluare).

Pentru fiecare utilizator de validare se ascunde ultima sedere (aceeasi regula ca in catalin/evaluare.py), se calculeaza
o singura data scorurile celor 4 componente pentru toate cazarile din oras, apoi se incearca toate combinatiile de
ponderi (pas 0.1, suma 1) si se masoara Recall@10 si NDCG@10. Se calibreaza separat stadiile "1-4" si "5+" sejururi.

Rulare (din folderul proiectului):  python calibrare_ponderi.py [--utilizatori 1000]
Rezultat: cache/calibrare_ponderi.json
"""
import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

from catalin import cf, evaluare as ev, popularitate
from comun.config import CACHE_DIR
from comun.interfata import context_exemplu
from hibrid import COMPONENTE
from vladimir.listings import incarca_listings

SEED_VALIDARE = 7
K = 10
NUME = list(COMPONENTE)


def grila(pas: float = 0.1) -> np.ndarray:
    """Toate combinatiile de ponderi cu pasul dat si suma 1 (coloanele = COMPONENTE)."""
    n = round(1 / pas)
    return np.array([c for c in itertools.product(range(n + 1), repeat=len(NUME)) if sum(c) == n]) / n


def cazuri_validare(n: int) -> list[dict]:
    """Utilizatori care NU sunt in setul de test al evaluarii (seed 42), jumatate cu 1-4 sejururi, jumatate cu 5+."""
    ultima, sederi = ev._toate_cazurile()
    test = {c["user_id"] for c in ev.set_de_test(ev.N_UTILIZATORI, ev.SEED)}
    ultima = ultima[~ultima["reviewer_id"].isin(test)]
    nr_ist = sederi.groupby("reviewer_id").size().reindex(ultima["reviewer_id"]).values - 1
    mici = ultima[nr_ist < 5].sample(min(n // 2, (nr_ist < 5).sum()), random_state=SEED_VALIDARE)
    mari = ultima[nr_ist >= 5].sample(min(n // 2, (nr_ist >= 5).sum()), random_state=SEED_VALIDARE)
    ales = pd.concat([mici, mari])
    istorice = sederi[sederi["reviewer_id"].isin(ales["reviewer_id"])].drop(ales.index)
    istorice = istorice.groupby("reviewer_id")["listing_id"].agg(list)
    oras = pd.concat([incarca_listings(o)[["listing_id", "oras"]] for o in ["barcelona", "amsterdam"]]).set_index("listing_id")["oras"]
    return [{"user_id": int(r.reviewer_id), "ascunsa": int(r.listing_id), "oras": oras[r.listing_id],
             "istoric": [int(i) for i in istorice[r.reviewer_id]]} for r in ales.itertuples()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--utilizatori", type=int, default=1000)
    args = parser.parse_args()

    cazuri = cazuri_validare(args.utilizatori)
    W = grila()
    # ca la evaluare: CF antrenat fara sederile ascunse, popularitatea fara recenziile lor
    cf.foloseste_model(cf.construieste_model(ev.date_de_antrenare(cazuri)))
    popularitate.exclude_recenzii(pd.Series([c["ascunsa"] for c in cazuri]).value_counts())
    toate = {o: incarca_listings(o)["listing_id"].to_numpy() for o in ["barcelona", "amsterdam"]}

    pozitii = {"1-4": [], "5+": []}  # pentru fiecare caz: pozitia cazarii ascunse sub fiecare combinatie
    start = time.time()
    for nr, caz in enumerate(cazuri, 1):
        vazute = set(caz["istoric"])
        cand = [int(i) for i in toate[caz["oras"]] if i not in vazute]
        context = {**context_exemplu(), "oras": caz["oras"], "persoane": 1, "buget_max": None, "istoric": caz["istoric"]}
        S = np.column_stack([f(context, cand).set_index("listing_id")["scor"].reindex(cand).to_numpy() for f in COMPONENTE.values()])
        h = cand.index(caz["ascunsa"])
        T = S @ W.T                                # scorul hibrid al fiecarui candidat, pentru fiecare combinatie
        mai_sus = (T > T[h]).sum(axis=0) + (T[:h] == T[h]).sum(axis=0)  # sortare stabila, ca in hibrid.recomanda
        pozitii["5+" if len(caz["istoric"]) >= 5 else "1-4"].append(mai_sus)
        if nr % 100 == 0:
            print(f"  {nr}/{len(cazuri)} ({time.time() - start:.0f} s)", flush=True)
    cf.foloseste_model(None)
    popularitate.exclude_recenzii(None)

    rezultat = {}
    for stadiu, p in pozitii.items():
        p = np.array(p)                            # cazuri x combinatii
        recall = (p < K).mean(axis=0)
        ndcg = np.where(p < K, 1 / np.log2(p + 2), 0).mean(axis=0)
        ordine = np.lexsort((-recall, -ndcg))      # dupa NDCG@10, apoi Recall@10
        top = [{**dict(zip(NUME, W[i].round(2).tolist())), "recall@10": round(float(recall[i]), 4),
                "ndcg@10": round(float(ndcg[i]), 4)} for i in ordine[:10]]
        actuale = {"1-4": [0.5, 0.2, 0.1, 0.2], "5+": [0.3, 0.5, 0.0, 0.2]}[stadiu]
        i_act = int(np.flatnonzero(np.all(np.isclose(W, actuale), axis=1))[0])
        rezultat[stadiu] = {"n": len(p), "cele_mai_bune": top,
                            "actuale": {**dict(zip(NUME, actuale)), "recall@10": round(float(recall[i_act]), 4),
                                        "ndcg@10": round(float(ndcg[i_act]), 4)},
                            "doar_o_componenta": {n: {"recall@10": round(float(recall[j]), 4), "ndcg@10": round(float(ndcg[j]), 4)}
                                                  for n in NUME for j in [int(np.flatnonzero(W[:, NUME.index(n)] == 1)[0])]}}
        print(f"\nistoric {stadiu} (n={len(p)}):")
        print("  actuale:      ", rezultat[stadiu]["actuale"])
        for t in top[:5]:
            print("  ", t)
    (CACHE_DIR / "calibrare_ponderi.json").write_text(json.dumps(rezultat, indent=2), encoding="utf-8")
    print("salvat in", CACHE_DIR / "calibrare_ponderi.json")


if __name__ == "__main__":
    main()
