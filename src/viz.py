from __future__ import annotations

from typing import List, Dict, Tuple

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go


def plot_corr_heatmap(df: pd.DataFrame, cols: List[str], method: str = 'pearson') -> plt.Axes:
    """Plot a correlation heatmap for given columns.

    Returns matplotlib Axes for further tweaking.
    """
    corr = df[cols].corr(method=method)
    ax = sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)
    ax.set_title(f'{method.title()} Correlation Heatmap')
    return ax


def scatter_with_regression(df: pd.DataFrame, x: str, y: str, sample: int | None = 20000) -> plt.Axes:
    """Scatter with regression line; optional row sampling for speed/clarity.

    Returns matplotlib Axes.
    """
    data = df
    if sample is not None and len(df) > sample:
        data = df.sample(sample, random_state=42)
    ax = sns.regplot(data=data, x=x, y=y, scatter_kws={'s': 8, 'alpha': 0.3}, line_kws={'color': 'black'})
    ax.set_title(f'{y} vs {x}')
    return ax


def compute_feature_scale(df: pd.DataFrame, features: List[str]) -> Dict[str, Tuple[float, float]]:
    """Return per-feature (low, high) using robust percentiles to reduce outlier effects."""
    scale: Dict[str, Tuple[float, float]] = {}
    for col in features:
        s = df[col].dropna()
        if s.empty:
            scale[col] = (0.0, 1.0)
            continue
        low = float(s.quantile(0.01))
        high = float(s.quantile(0.99))
        if high <= low:
            high = float(s.max())
            low = float(s.min())
            if high == low:
                high = low + 1.0
        scale[col] = (low, high)
    return scale


def radar_for_features(name: str, values, features: List[str], scale: Dict[str, Tuple[float, float]] | None = None) -> go.Figure:
    """Create a radar chart (Plotly) for a single track's features.

    If scale is provided, values are min-max normalized per feature using the given
    (low, high) bounds and clipped to [0, 1].
    """
    vals = list(values)
    if scale is not None:
        normalized: List[float] = []
        for v, f in zip(vals, features):
            low, high = scale.get(f, (0.0, 1.0))
            denom = max(high - low, 1e-9)
            normalized.append(max(0.0, min(1.0, (float(v) - low) / denom)))
        vals = normalized

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=vals, theta=features, fill='toself', name=name))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1] if scale is not None else None),
            angularaxis=dict(tickfont=dict(size=12), rotation=90, direction='clockwise')
        ),
        showlegend=True,
        margin=dict(l=40, r=40, t=40, b=60)
    )
    return fig


