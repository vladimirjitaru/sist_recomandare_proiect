# Sistem de recomandare pentru cazări — Barcelona & Amsterdam

Vladimir Jitaru · Cătălin Giuglan · Sisteme de recomandare, 2026

Pentru un oraș, o perioadă, un număr de persoane și un buget, sistemul recomandă **top 10 cazări libere în toate nopțile**,
fiecare cu **motivul** recomandării. Este un sistem **hibrid**, implementat de la zero în Python:

```
scor = α·content + β·CF + γ·popularitate + δ·meteo
```

Ponderile depind de cât știm despre utilizator (`ponderi()` în `hibrid.py`):

| Utilizator | α content | β CF | γ popularitate | δ meteo |
|---|---|---|---|---|
| nou, fără chestionar | 0.0 | 0.0 | 0.8 | 0.2 |
| nou, cu chestionar | 0.6 | 0.0 | 0.2 | 0.2 |
| 1–4 sejururi | 0.6 | 0.1 | 0.2 | 0.1 |
| 5+ sejururi | 0.5 | 0.1 | 0.2 | 0.2 |

Rândurile cu istoric sunt calibrate cu `calibrare_ponderi.py` pe 1.760 de utilizatori de validare (NDCG@10: 1,18% → 1,64% la 1–4 sejururi, 0,37% → 0,61% la 5+).

## Cum funcționează

1. **Filtrare** (`vladimir/candidati.py`): oraș, persoane, buget, toate nopțile libere în calendar, nopțile minime/maxime cerute la check-in.
2. **Content-based** (`vladimir/content.py`): fiecare cazare e un vector de 38 de caracteristici standardizate (preț, distanță, capacitate,
   rating-uri, tip, 20 de grupuri de facilități, 5 scoruri de împrejurimi) + TF-IDF pe titlu și descriere. Profilul utilizatorului =
   media vectorilor din istoric și/sau țintele din chestionar (`vladimir/chestionar.py`); scor = similaritate cosinus ponderată.
3. **Împrejurimi** (`vladimir/geo.py`): puncte de interes OpenStreetMap (Overpass), numărate pe rază pentru fiecare cazare → scoruri
   pentru transport, viață de noapte, restaurante, cultură, verdeață. Geoapify pentru detaliile unei cazări în aplicație.
4. **Item-item CF** (`catalin/cf.py`): `sim(i, j) = |U_i ∩ U_j| / √(|U_i|·|U_j|)` pe recenzii (feedback implicit).
5. **Popularitate** (`catalin/popularitate.py`): rating bayesian `(v·R + m·C) / (v + m)`, m = 50.
6. **Meteo** (`vladimir/meteo.py`): prognoza Open-Meteo (≤ 16 zile) sau vremea obișnuită din ultimii 3 ani; caniculă → aer condiționat,
   ploaie → metrou și muzee aproape, vreme frumoasă → terasă.

Toate componentele respectă același format (`comun/interfata.py`):
`scor_X(context, candidati) -> DataFrame[listing_id, scor ∈ [0, 1], motiv]`, verificat cu `verifica_scor`.

## Date și API-uri

| Sursă | Ce folosim |
|---|---|
| [Inside Airbnb](https://insideairbnb.com/get-the-data/) | `listings`, `reviews`, `calendar` — Barcelona (17.09.2026) și Amsterdam (16.09.2026) |
| [OpenStreetMap / Overpass API](https://overpass-api.de/) | stații, baruri, restaurante, muzee, parcuri, magazine |
| [Geoapify](https://www.geoapify.com/) | Places + Isoline pentru detaliile unei cazări (cheie gratuită) |
| [Open-Meteo](https://open-meteo.com/) | prognoză și arhivă meteo (fără cheie) |

## Instalare și rulare

Necesită Python 3.11+. Toate comenzile se rulează din folderul proiectului.

```bash
pip install -r requirements.txt -r catalin/requirements.txt
python descarca_date.py            # date Inside Airbnb (~250 MB) + puncte de interes OSM în data/
python hibrid.py                   # top 10 pentru contextul de exemplu, în terminal
streamlit run catalin/app.py       # aplicația web
python catalin/evaluare.py         # evaluare offline (2.000 de utilizatori)
python calibrare_ponderi.py        # calibrarea ponderilor pe utilizatori de validare
```

Prima rulare calculează și salvează în `cache/` matricele de calendar, vectorii, similaritățile și împrejurimile (câteva minute);
următoarele recomandări durează sub o secundă.

### Chei (opționale)

- **Geoapify**: pune cheia într-un fișier `cheie_geoapify.txt` în rădăcina proiectului. Fără ea, aplicația merge, dar fără numele locurilor din jur.
- **Recombee**: copiază `.env.example` în `.env` și completează valorile, apoi `python catalin/recombee_io.py incarca`.

`cheie_geoapify.txt`, `.env`, `data/` și `cache/` sunt excluse prin `.gitignore`.

## Evaluare

Pentru fiecare dintre 2.000 de utilizatori se ascunde ultima cazare (dacă e la ≥ 30 de zile după precedenta) și se verifică dacă
apare în top 10, dintre toate cazările orașului. CF e reantrenat fără sejururile ascunse, iar popularitatea nu le numără recenziile.
Ponderile hibridului sunt calibrate pe alți utilizatori (validare), nu pe cei de test.

| Sistem | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| popularitate (bayesian) | 0.08% | 0.85% | 0.35% |
| cele mai recenzate | 0.19% | 1.95% | 1.01% |
| item-item CF | 0.07% | 0.75% | 0.44% |
| hibrid | 0.19% | 1.90% | 1.20% |

Rândul „hibrid” e măsurat cu ponderile inițiale (0,5 / 0,2 / 0,1 / 0,2 la 1–4 sejururi); pentru ponderile calibrate rulați din nou `python catalin/evaluare.py`.

## Structura

```
proiect_cazari/
├─ hibrid.py               scorul hibrid și ponderile
├─ calibrare_ponderi.py    calibrarea ponderilor
├─ descarca_date.py        descărcarea datelor
├─ comun/                  configurare + formatul comun
├─ vladimir/               listings, disponibilitate, candidati, facilitati, content, chestionar, geo, meteo
└─ catalin/                cf, popularitate, evaluare, recombee_io, app (Streamlit)
```
