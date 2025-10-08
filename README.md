## Spotify Valence Explorer & Similar Songs (Streamlit)

This project explores how Spotify audio features (e.g., valence, energy, acousticness, tempo) relate to each other and provides a lightweight, content-based recommender to find similar songs within the provided dataset. It includes reproducible notebooks, reusable `src/` utilities, and a Streamlit app for interactive exploration.

### Real‑world problem framing
- **Problem**: When you like a track, finding other songs with a similar "feel" is tedious. Standard playlist radios can be hit-or-miss and biased by popularity and catalog rules.
- **What this app does**: Given a song from the dataset, it retrieves songs whose audio profiles are closest in feature space. You can inspect a track’s feature radar and see neighbors ranked by distance.
- **Scope constraint**: The app uses a local dataset (Kaggle) and does not call the Spotify API. That means recommendations are limited to the tracks present in the dataset snapshot; your exact favorites might not exist here.

### Why not use the Spotify API?
Using the API could let us pull your library and a much larger candidate set. However, it would add auth flows, rate‑limit handling, and API-specific data shapes. For this project’s goals (reproducible analysis + deployable demo), we use a static dataset. The design intentionally keeps the recommender logic modular so we could later swap the candidate set to an API-backed catalog without rewriting the core.

---

## Project structure
```
data/
  raw/         # Kaggle CSV
  processed/   # cleaned parquet
  sample/      # small sample for fast dev
models/        # persisted scaler and nearest-neighbor index
notebooks/     # analysis notebooks
src/
  data_utils.py  # ingest and clean helpers
  recommend.py   # NN index build + query
  viz.py         # plotting helpers (radar, heatmap, scatter)
streamlit_app.py # interactive app
```

Dataset citation: [Ultimate Spotify Tracks DB (Kaggle)](https://www.kaggle.com/datasets/zaheenhamidani/ultimate-spotify-tracks-db)

---

## How it works
- **Data ingest & clean**: `src/data_utils.py` reads `data/raw/spotify_tracks.csv`, applies minimal cleaning (trim genre, parse dates, drop duplicate `track_id`, filter tiny durations), and writes `data/processed/spotify_clean.parquet` plus a `data/sample/sample_10k.parquet` for quick iteration.
- **EDA**: Notebooks (e.g., `02_eda_valence.ipynb`) inspect distributions and correlations, focusing on valence.
- **Recommendation**: Content-based using standardized audio features and Euclidean distance.
  - Features: `['danceability','energy','loudness','speechiness','acousticness','instrumentalness','liveness','valence','tempo']`
  - Scale with `StandardScaler`, build a `NearestNeighbors(metric='euclidean')` index.
  - Query by `track_id` to return the nearest neighbors (skipping the song itself).
  - Code: see `src/recommend.py` (`build_nn_index`, `find_similar`).
- **App**: `streamlit_app.py` loads the parquet, loads or builds the scaler and NN index, lets you pick a track, shows a radar chart (`src/viz.py`), and lists similar tracks with distances.

---

## Setup
Prereqs: Python 3.9+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
python -m pip install --upgrade pip
pip install -r requirements.txt  # if present; else install packages listed below
```

If you don’t have a `requirements.txt`, start with:
```
pandas
numpy
matplotlib
seaborn
plotly
scikit-learn
scipy
statsmodels
streamlit
joblib
pyarrow
```

Place the Kaggle CSV at `data/raw/spotify_tracks.csv`. If needed, regenerate processed files using the approach described in `notebooks/01_data_ingest_and_clean.ipynb` (or replicate in Python with `src/data_utils.py`).

---

## Running the app
```bash
streamlit run streamlit_app.py
```

What you can do:
- Select a track from the sidebar.
- View its audio feature radar (optionally normalized to robust percentiles).
- Fetch top‑N similar tracks by feature proximity and inspect distances.

Artifacts used by the app:
- `data/processed/spotify_clean.parquet` — cleaned dataset
- `models/scaler.joblib` — fitted `StandardScaler`
- `models/nn_euclidean.joblib` — fitted `NearestNeighbors`

If models are missing, the app will fit them on the fly (and persist to `models/`).

---

## Usage from code
Minimal example for recommendations once you have a dataframe and models:
```python
from src.recommend import find_similar
neighbors = find_similar(track_id, df, scaler, nn, top_n=10)
```

---

## Limitations and assumptions
- **Catalog coverage**: Recommendations are limited to tracks contained in the Kaggle snapshot; your personal library might not be fully represented.
- **Feature-only similarity**: We don’t use lyrics, mood tags, or collaborative signals; neighbors reflect proximity in audio feature space only.
- **Valence meaning**: Spotify’s valence is a learned score approximating “musical positiveness,” not a direct measure of listener happiness. Avoid causal claims.
- **Popularity confounds**: Popularity is driven by many non-audio factors; expect low R² if predicting popularity from features alone.
- **Performance**: On large datasets, building indices at runtime can be slow on small machines or free hosting. This repo persists artifacts in `models/` to avoid refitting.

---

## Extending to your real listening data (future work)
- **Spotify API integration**: Authenticate a user, fetch their saved tracks/playlists, compute features via the API, and use the same recommender to suggest within their personal catalog and/or the full API search results.
- **Approximate nearest neighbors**: Replace sklearn with `annoy` or `faiss` to scale to millions of tracks.
- **Hybrid signals**: Blend content similarity with popularity or lightweight collaborative signals if you have play/playlist co-occurrence data.
- **Better UX**: Add filters (genre/year/popularity), hover previews, and batch add to playlist (requires API scope).

---

## Reproducibility notes
- Keep data I/O paths stable (`data/raw`, `data/processed`).
- Commit notebooks and key figures; prefer parquet over CSV for speed.
- Document any sampling and random seeds; `data_utils.save_processed` uses a fixed seed for samples.

---

## Acknowledgements
- Dataset: [Kaggle — Ultimate Spotify Tracks DB](https://www.kaggle.com/datasets/zaheenhamidani/ultimate-spotify-tracks-db)
- Spotify audio features reference: [Spotify Web API docs](https://developer.spotify.com/documentation/web-api/reference/tracks/get-audio-features/)


