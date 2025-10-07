import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

from src.recommend import find_similar, build_nn_index
from src.viz import radar_for_features, compute_feature_scale

DATA_PATH = Path('data/processed/spotify_clean.parquet')
SCALER_PATH = Path('models/scaler.joblib')
NN_PATH = Path('models/nn_euclidean.joblib')

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        st.error('Processed dataset not found. Run notebooks to create data/processed/spotify_clean.parquet')
        return pd.DataFrame()
    return pd.read_parquet(DATA_PATH)

@st.cache_resource
def load_models(df: pd.DataFrame):
    # Try loading existing
    if SCALER_PATH.exists() and NN_PATH.exists():
        scaler = joblib.load(SCALER_PATH)
        nn = joblib.load(NN_PATH)
        return scaler, nn

    # Otherwise, build from data
    features = ['danceability','energy','loudness','speechiness','acousticness',
                'instrumentalness','liveness','valence','tempo']
    if not set(features).issubset(df.columns):
        st.warning('Required feature columns missing; cannot build recommendation model.')
        return None, None

    X = df[features].fillna(0).values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    nn = build_nn_index(Xs, n_neighbors=11)

    # Persist
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(nn, NN_PATH)
    return scaler, nn

st.title('Spotify Valence Explorer')
df = load_data()
scaler, nn = load_models(df)

if df.empty:
    st.stop()

features = ['danceability','energy','loudness','speechiness','acousticness','instrumentalness','liveness','valence','tempo']
feature_scale = compute_feature_scale(df, features)

df['display_name'] = df['track_name'] + ' — ' + df['artist_name']

with st.sidebar:
    st.header('Select a track')
    track_label = st.selectbox('Choose a track', df['display_name'])
    top_n = st.slider('Number of recommendations', min_value=5, max_value=20, value=10)
    analyze = st.button('Analyze')

if analyze:
    row = df.loc[df['display_name'] == track_label].iloc[0]
    st.subheader('Selected track')
    st.write({
        'track_name': row['track_name'],
        'artist_name': row['artist_name'],
        'genre': row.get('genre', None),
        'release_date': str(row.get('release_date', '')),
        'popularity': int(row.get('popularity', 0)) if not pd.isna(row.get('popularity', None)) else None,
    })

    fig = radar_for_features(row['track_name'], row[features].values, features, scale=feature_scale)
    st.plotly_chart(fig, use_container_width=True)

    if scaler is None or nn is None:
        st.warning('Recommendation model not found. Generate and save models with src.recommend utilities.')
    else:
        neighbors = find_similar(row['track_id'], df, scaler, nn, top_n=top_n)
        st.subheader('Similar tracks')
        st.dataframe(neighbors[['track_name','artist_name','genre','distance']])
