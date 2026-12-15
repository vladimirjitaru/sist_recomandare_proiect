"""Item-item collaborative filtering pe reviews.csv. (Catalin)"""
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
from scipy import sparse

from catalin.incarcare import incarca_interactiuni, toate_cazarile
from comun.config import CACHE_DIR
from comun.interfata import Context, scor_gol

CACHE_SIMILARITATI = CACHE_DIR / "cf_similaritati.npz"
CACHE_IDS = CACHE_DIR / "cf_listing_ids.npy"


class Model(NamedTuple):
    listing_ids: pd.Index       # pozitia in matrice -> listing_id
    sim: sparse.csr_matrix      # cazare x cazare, diagonala 0


_model: Optional[Model] = None


def construieste_model(interactiuni: pd.DataFrame) -> Model:
    """sim(i, j) = |U_i ∩ U_j| / sqrt(|U_i| * |U_j|)."""
    perechi = interactiuni[["reviewer_id", "listing_id"]].drop_duplicates()
    useri, _ = pd.factorize(perechi["reviewer_id"])
    iteme, listing_ids = pd.factorize(perechi["listing_id"], sort=True)

    x = sparse.csr_matrix((np.ones(len(perechi), dtype=np.float32), (useri, iteme)))
    numar_useri = np.asarray(x.sum(axis=0)).ravel()  # |U_i|, cu tot cu userii cu o singura recenzie

    # userii cu o singura cazare nu creeaza co-aparitii, asa ca ii scoatem din produs
    x = x[np.diff(x.indptr) >= 2]
    comune = (x.T @ x).tocsr()
    comune.setdiag(0)
    comune.eliminate_zeros()

    norma = sparse.diags(1.0 / np.sqrt(numar_useri))
    return Model(pd.Index(listing_ids), (norma @ comune @ norma).tocsr())


def incarca_model() -> Model:
    """Modelul pe toate datele, din cache/ daca exista (stergeti cache/ daca se schimba datele)."""
    global _model
    if _model is None:
        if CACHE_SIMILARITATI.exists() and CACHE_IDS.exists():
            _model = Model(pd.Index(np.load(CACHE_IDS)), sparse.load_npz(CACHE_SIMILARITATI))
        else:
            _model = construieste_model(incarca_interactiuni())
            sparse.save_npz(CACHE_SIMILARITATI, _model.sim)
            np.save(CACHE_IDS, _model.listing_ids.to_numpy())
    return _model


def foloseste_model(model: Optional[Model]) -> None:
    """Inlocuieste modelul (la evaluare: model antrenat fara sederile ascunse). None = revine la cel complet."""
    global _model
    _model = model


def _nume(listing_id: int) -> str:
    cazari = toate_cazarile()
    nume = str(cazari.at[listing_id, "name"]) if listing_id in cazari.index else str(listing_id)
    return nume if len(nume) <= 45 else nume[:44].rstrip() + "…"


def scor_cf(context: Context, candidati: list[int]) -> pd.DataFrame:
    """Suma similaritatilor fata de cazarile din context["istoric"], normalizata in [0, 1]."""
    if not candidati or not context["istoric"]:
        return scor_gol(candidati)

    model = incarca_model()
    istoric = [i for i in dict.fromkeys(context["istoric"]) if i in model.listing_ids]
    if not istoric:
        return scor_gol(candidati)

    pozitii = model.listing_ids.get_indexer(candidati)
    cunoscute = pozitii >= 0
    randuri = model.sim[model.listing_ids.get_indexer(istoric)]
    sim = randuri[:, pozitii[cunoscute]].toarray()  # istoric x candidati cunoscuti

    total = np.zeros(len(candidati))
    total[cunoscute] = sim.sum(axis=0)
    maxim = total.max()
    if maxim <= 0:
        return scor_gol(candidati)

    motiv = np.full(len(candidati), "", dtype=object)
    cel_mai_similar = sim.argmax(axis=0)
    for coloana, i in enumerate(np.flatnonzero(cunoscute)):
        if total[i] > 0:
            motiv[i] = f"au stat aici și cei care au stat la {_nume(istoric[cel_mai_similar[coloana]])}"

    return pd.DataFrame({"listing_id": candidati, "scor": (total / maxim).clip(0, 1), "motiv": motiv})
