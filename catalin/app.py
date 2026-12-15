"""Interfata Streamlit. (Catalin)  Rulare: streamlit run catalin/app.py  (din folderul proiectului)"""
import datetime as dt
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import hibrid  # noqa: E402
from catalin import recombee_io  # noqa: E402
from catalin.incarcare import incarca_interactiuni, toate_cazarile  # noqa: E402
from comun.config import CACHE_DIR, ORASE, TOP_K  # noqa: E402

from vladimir import geo, meteo  # noqa: E402
from vladimir.chestionar import OPTIUNI  # noqa: E402


def eticheta(intrebare: str):
    """Textul afisat pentru o optiune din chestionar (cheia ramane in context)."""
    return lambda cheie: OPTIUNI[intrebare][cheie]


@st.cache_data(show_spinner=False)
def istoric_utilizator(reviewer_id: int) -> list[int]:
    sederi = incarca_interactiuni()
    ale_lui = sederi[sederi["reviewer_id"] == reviewer_id].sort_values("date")
    return [int(i) for i in ale_lui["listing_id"].drop_duplicates()]


def inregistreaza(actiune: str, listing_id: int) -> None:
    """Callback pentru butoanele de pe o cazare."""
    if actiune == "sedere":
        st.session_state.adaugate.append(listing_id)
    else:
        st.session_state.salvate.add(listing_id)
    if recombee_io.configurat():
        try:
            scrie = recombee_io.log_purchase if actiune == "sedere" else recombee_io.log_bookmark
            scrie(st.session_state.utilizator, listing_id)
        except Exception as eroare:  # interfata merge si fara Recombee
            st.session_state.eroare_recombee = str(eroare)


def pret_text(pret: float) -> str:
    return "preț nespecificat" if pd.isna(pret) else f"{pret:.0f} € / noapte"


def arata_rezultate(rezultate: pd.DataFrame, prefix: str, cu_componente: bool) -> None:
    cazari = toate_cazarile()
    for pozitie, rand in enumerate(rezultate.itertuples(), start=1):
        if rand.listing_id not in cazari.index:
            continue
        c = cazari.loc[rand.listing_id]
        with st.container(border=True):
            text, butoane = st.columns([4, 1])
            with text:
                st.markdown(f"**#{pozitie} · [{c['name']}]({c['listing_url']})**")
                rating = "fără rating" if pd.isna(c["review_scores_rating"]) else f"{c['review_scores_rating']:.2f}★"
                st.caption(
                    f"{pret_text(c['price'])} · {rating} ({int(c['number_of_reviews'])} recenzii) · "
                    f"{c['neighbourhood_cleansed']} · {c['room_type']} · {int(c['accommodates'])} pers."
                )
                if rand.motiv:
                    st.write(f"De ce: {rand.motiv}")
                st.caption("În jur: " + geo.descriere(geo.imprejurimi(c["oras"]).loc[rand.listing_id]))
                if cu_componente:
                    componente = " · ".join(f"{n} {getattr(rand, n):.2f}" for n in hibrid.COMPONENTE)
                    st.caption(f"scor {rand.scor:.3f}  ({componente})")
            with butoane:
                st.button("Am stat aici", key=f"{prefix}_s_{rand.listing_id}",
                          on_click=inregistreaza, args=("sedere", rand.listing_id))
                st.button("Salvează", key=f"{prefix}_b_{rand.listing_id}",
                          on_click=inregistreaza, args=("salvare", rand.listing_id),
                          disabled=rand.listing_id in st.session_state.salvate)


st.set_page_config(page_title="Recomandări de cazări", layout="wide")
st.title("Recomandări de cazări")
st.session_state.setdefault("adaugate", [])
st.session_state.setdefault("salvate", set())
st.session_state.setdefault("sesiune", f"nou_{uuid.uuid4().hex[:12]}")

# --- formularul ---
with st.sidebar:
    tip = st.radio("Utilizator", ["Nou", "Existent (reviewer_id)"])
    with st.form("cautare"):
        reviewer = ""
        if tip != "Nou":
            reviewer = st.text_input("reviewer_id", "10881160")
        oras = st.selectbox("Oraș", ORASE, format_func=str.title)
        azi = dt.date.today()
        check_in = st.date_input("Check-in", azi + dt.timedelta(days=7), min_value=azi)
        check_out = st.date_input("Check-out", azi + dt.timedelta(days=10), min_value=azi)
        persoane = st.number_input("Persoane", 1, 16, 2)
        buget = st.number_input("Buget maxim (€/noapte, 0 = fără limită)", 0, 5000, 150, step=10)
        with st.expander("Chestionar (opțional)"):
            foloseste = st.checkbox("Folosește răspunsurile")
            calatorie = st.selectbox("Tipul călătoriei", OPTIUNI["tip_calatorie"], format_func=eticheta("tip_calatorie"))
            facilitati = st.multiselect("Facilități importante", OPTIUNI["facilitati"],
                                        max_selections=5, format_func=eticheta("facilitati"))
            zona = st.selectbox("Zona", OPTIUNI["zona"], format_func=eticheta("zona"))
            interese = st.multiselect("Ce te interesează", OPTIUNI["interese"], format_func=eticheta("interese"))
        cauta = st.form_submit_button("Caută", type="primary")

if cauta:
    if check_out <= check_in:
        st.error("Check-out trebuie să fie după check-in.")
        st.stop()
    if tip != "Nou" and not reviewer.strip().isdigit():
        st.error("reviewer_id trebuie să fie un număr.")
        st.stop()
    utilizator = reviewer.strip() if tip != "Nou" else st.session_state.sesiune
    if utilizator != st.session_state.get("utilizator"):
        st.session_state.adaugate, st.session_state.salvate = [], set()
    st.session_state.utilizator = utilizator
    st.session_state.parametri = {
        "oras": oras,
        "check_in": check_in.isoformat(),
        "check_out": check_out.isoformat(),
        "persoane": int(persoane),
        "buget_max": int(buget) or None,
        "chestionar": ({"tip_calatorie": calatorie, "facilitati": facilitati, "zona": zona, "interese": interese}
                       if foloseste else None),
    }

if "parametri" not in st.session_state:
    st.info("Completează formularul din stânga și apasă „Caută”.")
    st.stop()

utilizator = st.session_state.utilizator
istoric = istoric_utilizator(int(utilizator)) if utilizator.isdigit() else []
istoric = list(dict.fromkeys(istoric + st.session_state.adaugate))
context = {**st.session_state.parametri, "istoric": istoric}

if "eroare_recombee" in st.session_state:
    st.warning(f"Recombee nu a răspuns: {st.session_state.pop('eroare_recombee')}")

tab_hibrid, tab_istoric, tab_recombee, tab_evaluare = st.tabs(["Recomandări", "Istoric", "Recombee", "Evaluare"])

with tab_hibrid:
    st.info("Vremea: " + meteo.rezumat(context))
    ponderi = hibrid.ponderi(context)
    st.caption("Ponderi: " + " · ".join(f"{n} {v:.1f}" for n, v in ponderi.items())
               + f"  (istoric: {len(istoric)} cazări)")
    with st.spinner("Calculez recomandările..."):
        top = hibrid.recomanda(context, TOP_K + len(istoric))
        top = top[~top["listing_id"].isin(istoric)].head(TOP_K)
    if top.empty:
        st.warning("Nicio cazare nu respectă filtrele.")
    else:
        cazari = toate_cazarile()
        st.map(cazari.loc[top["listing_id"], ["latitude", "longitude"]], size=40)
        arata_rezultate(top, "h", cu_componente=True)

with tab_istoric:
    if not istoric:
        st.write("Niciun sejur încă. Apasă „Am stat aici” pe o cazare ca să simulezi unul.")
    else:
        coloane = ["name", "oras", "neighbourhood_cleansed", "price", "review_scores_rating"]
        st.dataframe(toate_cazarile().reindex(istoric)[coloane], hide_index=True)

with tab_recombee:
    if not recombee_io.configurat():
        st.info("Recombee nu e configurat: completează `.env` (vezi `.env.example`), apoi rulează "
                "`python catalin/recombee_io.py incarca`.")
    else:
        try:
            top_recombee = recombee_io.recomanda_recombee(context, TOP_K, user_id=utilizator)
            arata_rezultate(top_recombee, "r", cu_componente=False)
        except Exception as eroare:
            st.error(f"Recombee nu a răspuns: {eroare}")

with tab_evaluare:
    fisier = CACHE_DIR / "evaluare.json"
    if not fisier.exists():
        st.info("Rulează `python catalin/evaluare.py` ca să generezi rezultatele.")
    else:
        rezultate = json.loads(fisier.read_text(encoding="utf-8"))
        tabel = pd.DataFrame(
            {nume: {m: v for m, v in r.items() if not m.startswith("istoric")} for nume, r in rezultate.items()}
        ).T
        st.dataframe(tabel)
        metrica = st.selectbox("Metrica", [m for m in tabel.columns if m != "n"])
        st.bar_chart(tabel[metrica], horizontal=True)
