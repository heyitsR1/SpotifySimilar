from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.neighbors import NearestNeighbors


def build_nn_index(X, n_neighbors: int = 11) -> NearestNeighbors:
    """Build a NearestNeighbors index; default returns +1 self neighbor.
    Caller should persist with joblib if needed.
    """
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto', metric='euclidean')
    nn.fit(X)
    return nn


def find_similar(track_id: str, df: pd.DataFrame, scaler, nn: NearestNeighbors, top_n: int = 10, feature_cols: List[str] | None = None) -> pd.DataFrame:
    """Given a track_id, return top-N similar tracks by Euclidean distance.

    - scaler: fitted transformer with transform()
    - nn: fitted NearestNeighbors
    - feature_cols: if None, infers common audio feature set
    Returns a dataframe with neighbors and a 'distance' column.
    """
    if feature_cols is None:
        feature_cols = [
            'danceability','energy','loudness','speechiness','acousticness',
            'instrumentalness','liveness','valence','tempo'
        ]

    row = df.loc[df['track_id'] == track_id]
    if row.empty:
        raise ValueError(f"track_id {track_id} not found in dataframe")

    vec = scaler.transform(row[feature_cols])
    distances, indices = nn.kneighbors(vec, n_neighbors=top_n + 1)
    neighbors = df.iloc[indices[0]].copy()
    neighbors['distance'] = distances[0]
    # drop the self match (distance 0) if present
    neighbors = neighbors[neighbors['track_id'] != track_id]
    return neighbors.head(top_n)


