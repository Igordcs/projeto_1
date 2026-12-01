from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from core.data import (
    FEATURE_LABELS,
    FEATURE_UNIT,
    FEATURES,
    GROUP_TEAMS,
    RANDOM_STATE,
    scale_features,
)

__all__ = [
    "CLUSTER_COLORS",
    "TEAM_COLORS",
    "cluster_name",
    "scatter_clusters",
    "scatter_pca",
    "boxplot_by_cluster",
    "radar_profiles",
    "histogram_feature",
    "line_evolution",
    "bar_games_per_cluster",
    "k_comparison",
    "silhouette_bar",
    "elbow_chart",
    "k_distance_chart",
    "dendrogram_chart",
    "gmm_bic_chart",
    "algorithms_metrics_chart",
    "algorithms_agreement_heatmap",
    "team_distribution_chart",
]

CLUSTER_COLORS: dict[int, str] = {
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
    4: "#CC79A7",
    5: "#56B4E9",
    6: "#D55E00",
    -1: "#999999",
}

TEAM_COLORS: dict[str, str] = {
    "Boston Celtics": "#007A33",
    "New Orleans Pelicans": "#0C2340",
}

_PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}
_FONT_FAMILY = "Segoe UI, Roboto, 'Helvetica Neue', Arial, sans-serif"
_DEFAULT_HEIGHT = 450

_EXTRA_COLORS = ["#F0E442", "#000000", "#8C564B", "#7F7F7F"]
_COLOR_MAIN = CLUSTER_COLORS[1]
_COLOR_LIGHT = CLUSTER_COLORS[5]
_COLOR_ACCENT = CLUSTER_COLORS[6]
_COLOR_REFERENCE = "#333333"
_COLOR_NOTE = "#555555"

_TEAM_SYMBOLS: dict[str, str] = {
    "Boston Celtics": "circle",
    "New Orleans Pelicans": "diamond",
}

_ALGO_SHORT: dict[str, str] = {
    "K-Means": "K-Means",
    "Hierarchical Clustering (Ward)": "Hierarchical (Ward)",
    "DBSCAN": "DBSCAN",
    "Gaussian Mixture Model (GMM)": "GMM",
    "Spectral Clustering": "Spectral",
}
_ALGO_COLORS = [CLUSTER_COLORS[i] for i in (1, 2, 3, 4, 5, 6)]

_PT_MONTH_NUM: dict[str, int] = {
    "Jan": 1, "Fev": 2, "Mar": 3, "Abr": 4, "Mai": 5, "Jun": 6,
    "Jul": 7, "Ago": 8, "Set": 9, "Out": 10, "Nov": 11, "Dez": 12,
}


def cluster_name(label: int) -> str:
    lbl = int(label)
    return "Ruído" if lbl == -1 else f"Cluster {lbl}"


def _cluster_color(label: int) -> str:
    lbl = int(label)
    if lbl in CLUSTER_COLORS:
        return CLUSTER_COLORS[lbl]
    return _EXTRA_COLORS[abs(lbl) % len(_EXTRA_COLORS)]


def _label_from_name(name: str) -> int:
    text = str(name).strip()
    if text == "Ruído":
        return -1
    digits = "".join(ch for ch in text if ch.isdigit() or ch == "-")
    try:
        return int(digits)
    except ValueError:
        return 0


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    r, g, b = int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _fmt(value, decimals: int = 2) -> str:
    if _is_missing(value):
        return "n/d"
    return f"{float(value):.{decimals}f}".replace(".", ",")


def _join_pt(items: list) -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " e " + items[-1]


def _with_context(title: str, context: str | None) -> str:
    if context and str(context).strip():
        return f"{title} — {str(context).strip()}"
    return title


def _feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def _axis_label(feature: str) -> str:
    return f"{_feature_label(feature)} ({FEATURE_UNIT})"


def _is_game_view(df: pd.DataFrame) -> bool:
    return "MATCHUP" in df.columns


def _unit(df: pd.DataFrame) -> str:
    return "jogos" if _is_game_view(df) else "times"


def _as_labels(labels, n: int | None = None) -> np.ndarray:
    arr = np.asarray(labels).astype(int).ravel()
    if n is not None and len(arr) != n:
        raise ValueError(
            f"labels tem {len(arr)} elementos, mas o DataFrame tem {n} linhas."
        )
    return arr


def _ordered_labels(labels) -> list[int]:
    arr = np.asarray(labels).astype(int).ravel()
    ordered = sorted(int(lbl) for lbl in np.unique(arr) if int(lbl) != -1)
    if np.any(arr == -1):
        ordered.append(-1)
    return ordered


def _short_algo(name: str) -> str:
    return _ALGO_SHORT.get(str(name), str(name))


def _finalize(
    fig: go.Figure,
    title: str,
    x_title: str | None,
    y_title: str | None,
    legend_title: str | None,
    height: int = _DEFAULT_HEIGHT,
    hovermode: str | bool = "closest",
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        separators=",.",
        title=dict(
            text=title,
            x=0.5,
            xanchor="center",
            y=0.97,
            yanchor="top",
            yref="container",
            font=dict(size=16),
        ),
        font=dict(family=_FONT_FAMILY, size=13, color="#222222"),
        height=height,
        margin=dict(l=75, r=30, t=95, b=75),
        legend=dict(
            title=dict(text=legend_title or ""),
            tracegroupgap=6,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        hovermode=hovermode,
        hoverlabel=dict(font=dict(size=12, family=_FONT_FAMILY)),
    )
    if x_title is not None:
        fig.update_layout(xaxis=dict(title=dict(text=x_title)))
    if y_title is not None:
        fig.update_layout(yaxis=dict(title=dict(text=y_title)))
    return fig


def _add_note(
    fig: go.Figure, text: str, position: str = "top", bottom_shift: int = 62
) -> go.Figure:
    margin = fig.layout.margin
    if position == "bottom":
        fig.add_annotation(
            text=text, xref="paper", yref="paper", x=0.5, y=0, yshift=-bottom_shift,
            xanchor="center", yanchor="top", showarrow=False,
            font=dict(size=11.5, color=_COLOR_NOTE),
        )
        fig.update_layout(margin=dict(b=max(margin.b or 75, bottom_shift + 40)))
    else:
        fig.add_annotation(
            text=text, xref="paper", yref="paper", x=0.5, y=1, yshift=8,
            xanchor="center", yanchor="bottom", showarrow=False,
            font=dict(size=11.5, color=_COLOR_NOTE),
        )
        fig.update_layout(margin=dict(t=max(margin.t or 95, 110)))
    return fig


def _notice_figure(title: str, message: str, legend_title: str = "Legenda") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        font=dict(size=14, color=_COLOR_NOTE),
    )
    _finalize(fig, title, "—", "—", legend_title, height=320)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _notice_html(message: str) -> str:
    return (
        '<div class="alert alert-secondary aviso-grafico" role="note">'
        f"{html.escape(message)}</div>"
    )


def _to_html(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config=_PLOTLY_CONFIG)


def _hover_data(df: pd.DataFrame) -> tuple[np.ndarray, str]:
    n = len(df)
    columns: list[np.ndarray] = []
    if _is_game_view(df):
        if "TEAM_ABBR" in df.columns:
            team = df["TEAM_ABBR"].astype(str).to_numpy()
        elif "TEAM_NAME" in df.columns:
            team = df["TEAM_NAME"].astype(str).to_numpy()
        else:
            team = np.full(n, "", dtype=object)
        if "GAME_DATE" in df.columns:
            dates = (
                pd.to_datetime(df["GAME_DATE"], errors="coerce")
                .dt.strftime("%d/%m/%Y")
                .fillna("")
                .to_numpy()
            )
        else:
            dates = np.full(n, "", dtype=object)
        columns += [team, dates, df["MATCHUP"].astype(str).to_numpy()]
        lines = ["%{customdata[0]} · %{customdata[1]}", "%{customdata[2]}"]
    else:
        if "TEAM_NAME" in df.columns:
            names = df["TEAM_NAME"].astype(str).to_numpy()
        else:
            names = df.index.astype(str).to_numpy()
        columns.append(names)
        lines = ["%{customdata[0]}"]

    for feat in FEATURES:
        if feat in df.columns:
            idx = len(columns)
            columns.append(df[feat].to_numpy(dtype=float))
            lines.append(f"{_feature_label(feat)}: %{{customdata[{idx}]:.2f}}")

    custom = np.empty((n, len(columns)), dtype=object)
    for j, col in enumerate(columns):
        custom[:, j] = np.asarray(col, dtype=object)
    return custom, "<br>".join(lines)


def _team_symbols(df: pd.DataFrame) -> np.ndarray | None:
    if not _is_game_view(df) or "TEAM_NAME" not in df.columns:
        return None
    teams = set(df["TEAM_NAME"].dropna().unique())
    if len(teams) != 2 or not teams.issubset(set(GROUP_TEAMS)):
        return None
    return df["TEAM_NAME"].map(_TEAM_SYMBOLS).fillna("circle").to_numpy(dtype=object)


def _add_team_symbol_legend(fig: go.Figure, df: pd.DataFrame, row=None, col=None) -> None:
    if _team_symbols(df) is None:
        return
    for team, symbol in _TEAM_SYMBOLS.items():
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="markers", name=team,
                marker=dict(
                    symbol=symbol, size=11, color="rgba(0,0,0,0)",
                    line=dict(color=TEAM_COLORS[team], width=2),
                ),
                legendgroup="times", legendgrouptitle=dict(text="Time (símbolo)"),
                hoverinfo="skip",
            ),
            row=row, col=col,
        )


def _add_cluster_points(
    fig: go.Figure,
    df: pd.DataFrame,
    labels: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    coord_hover: str = "",
    row=None,
    col=None,
    legend_seen: set | None = None,
    marker_size: int | None = None,
) -> None:
    custom, body = _hover_data(df)
    team_view = not _is_game_view(df)
    symbols = _team_symbols(df)
    abbr = (
        df["TEAM_ABBR"].astype(str).to_numpy()
        if team_view and "TEAM_ABBR" in df.columns
        else None
    )
    size = marker_size or (12 if team_view else 9)
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    for lbl in _ordered_labels(labels):
        mask = labels == lbl
        name = cluster_name(lbl)
        show = True
        if legend_seen is not None:
            show = name not in legend_seen
            legend_seen.add(name)
        if symbols is not None:
            if show:
                fig.add_trace(
                    go.Scatter(
                        x=[None], y=[None], mode="markers", name=name, legendgroup=name,
                        marker=dict(color=_cluster_color(lbl), size=10, symbol="circle"),
                        hoverinfo="skip",
                    ),
                    row=row, col=col,
                )
            show = False
        fig.add_trace(
            go.Scatter(
                x=xs[mask],
                y=ys[mask],
                mode="markers+text" if abbr is not None else "markers",
                name=name,
                legendgroup=name,
                showlegend=show,
                marker=dict(
                    color=_cluster_color(lbl),
                    size=size if lbl != -1 else max(size - 2, 5),
                    opacity=0.9 if lbl != -1 else 0.65,
                    symbol=symbols[mask] if symbols is not None else "circle",
                    line=dict(color="white", width=0.8),
                ),
                text=abbr[mask] if abbr is not None else None,
                textposition="top center",
                textfont=dict(size=10, color="#333333"),
                customdata=custom[mask],
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>" + body + coord_hover + "<extra></extra>"
                ),
            ),
            row=row, col=col,
        )


def _add_centroids(
    fig: go.Figure,
    labels: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    x_name: str,
    y_name: str,
    row=None,
    col=None,
) -> None:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    for lbl in _ordered_labels(labels):
        if lbl == -1:
            continue
        mask = labels == lbl
        name = cluster_name(lbl)
        fig.add_trace(
            go.Scatter(
                x=[float(np.mean(xs[mask]))],
                y=[float(np.mean(ys[mask]))],
                mode="markers",
                name=f"Centroide — {name}",
                legendgroup=name,
                showlegend=False,
                marker=dict(
                    symbol="x", size=22, color=_cluster_color(lbl),
                    line=dict(color="#222222", width=1.5),
                ),
                hovertemplate=(
                    f"<b>Centroide do {name}</b><br>"
                    f"{x_name}: %{{x:.2f}}<br>{y_name}: %{{y:.2f}}<extra></extra>"
                ),
            ),
            row=row, col=col,
        )


def _pca_projection(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X_scaled, _ = scale_features(df, FEATURES)
    n_comp = min(2, X_scaled.shape[0], X_scaled.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
        coords = pca.fit_transform(X_scaled)
        ratios = np.nan_to_num(np.asarray(pca.explained_variance_ratio_, dtype=float))
    if n_comp < 2:
        coords = np.column_stack([coords, np.zeros(len(coords))])
        ratios = np.append(ratios, 0.0)
    return coords, ratios


def _pca_axis(component: int, ratio: float, short: bool = False, two_lines: bool = False) -> str:
    pct = _fmt(ratio * 100.0, 1)
    head = f"CP{component}" if short else f"Componente principal {component}"
    sep = "<br>" if two_lines else " "
    return f"{head}{sep}({pct}% da variância explicada)"


def _build_scatter_clusters(
    df: pd.DataFrame, labels, x: str = "PTS", y: str = "AST", title_context: str = ""
) -> go.Figure:
    x = x if x in FEATURES else "PTS"
    y = y if y in FEATURES else "AST"
    title = _with_context(
        f"{_feature_label(x)} vs {_feature_label(y)} por cluster", title_context
    )
    if len(df) == 0:
        return _notice_figure(title, "Não há dados para exibir.", "Cluster")
    arr = _as_labels(labels, len(df))
    fig = go.Figure()
    xs, ys = df[x].to_numpy(dtype=float), df[y].to_numpy(dtype=float)
    _add_cluster_points(fig, df, arr, xs, ys)
    _add_centroids(fig, arr, xs, ys, _feature_label(x), _feature_label(y))
    _add_team_symbol_legend(fig, df)
    _finalize(fig, title, _axis_label(x), _axis_label(y), "Cluster")
    note = "× = centroide do cluster (média das duas variáveis)"
    if _team_symbols(df) is not None:
        note += " · ● Boston Celtics · ◆ New Orleans Pelicans"
    _add_note(fig, note)
    return fig


def scatter_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    x: str = "PTS",
    y: str = "AST",
    title_context: str = "",
) -> str:
    return _to_html(_build_scatter_clusters(df, labels, x, y, title_context))


def _build_scatter_pca(df: pd.DataFrame, labels, title_context: str = "") -> go.Figure:
    title = _with_context(
        "Clusters na projeção PCA (2 componentes do z-score das 7 variáveis)", title_context
    )
    if len(df) < 2:
        return _notice_figure(
            title, "São necessárias ao menos 2 observações para a PCA.", "Cluster"
        )
    arr = _as_labels(labels, len(df))
    coords, ratios = _pca_projection(df)
    fig = go.Figure()
    coord_hover = "<br>CP1: %{x:.2f}<br>CP2: %{y:.2f}"
    _add_cluster_points(fig, df, arr, coords[:, 0], coords[:, 1], coord_hover)
    _add_centroids(fig, arr, coords[:, 0], coords[:, 1], "CP1", "CP2")
    _add_team_symbol_legend(fig, df)
    _finalize(
        fig, title, _pca_axis(1, ratios[0]), _pca_axis(2, ratios[1], two_lines=True), "Cluster"
    )
    fig.update_layout(margin=dict(l=90))
    total = _fmt((ratios[0] + ratios[1]) * 100.0, 1)
    _add_note(
        fig,
        f"Os 2 componentes explicam {total}% da variância total · × = centroide do cluster",
    )
    return fig


def scatter_pca(df: pd.DataFrame, labels: np.ndarray, title_context: str = "") -> str:
    return _to_html(_build_scatter_pca(df, labels, title_context))


def _build_boxplot_by_cluster(df: pd.DataFrame, labels, feature: str) -> go.Figure:
    feature = feature if feature in FEATURES else "PTS"
    title = f"Distribuição de {_feature_label(feature)} por cluster"
    if len(df) == 0:
        return _notice_figure(title, "Não há dados para exibir.", "Cluster")
    arr = _as_labels(labels, len(df))
    values = df[feature].to_numpy(dtype=float)
    unit = _unit(df)
    fig = go.Figure()
    for lbl in _ordered_labels(arr):
        mask = arr == lbl
        color = _cluster_color(lbl)
        fig.add_trace(
            go.Box(
                y=values[mask],
                name=cluster_name(lbl),
                marker=dict(color=color, size=6, outliercolor=color),
                line=dict(color=color),
                fillcolor=_hex_to_rgba(color, 0.35),
                boxmean=True,
                boxpoints="outliers",
                yhoverformat=".2f",
                hoverlabel=dict(namelength=-1),
            )
        )
    _finalize(fig, title, "Cluster", _axis_label(feature), "Cluster")
    _add_note(
        fig,
        "Linha = mediana; tracejado = média; pontos = valores atípicos (regra de 1,5 × IQR)"
        f" · cada box resume os {unit} do cluster",
    )
    return fig


def boxplot_by_cluster(df: pd.DataFrame, labels: np.ndarray, feature: str) -> str:
    return _to_html(_build_boxplot_by_cluster(df, labels, feature))


def _build_radar_profiles(profile_z: pd.DataFrame) -> go.Figure:
    title = "Perfil estatístico dos clusters (médias em z-score das 7 variáveis)"
    radial_title = "z-score (desvios-padrão em relação à média)"
    radial_note = f"Escala radial: {radial_title}"
    feats = [f for f in FEATURES if profile_z is not None and f in profile_z.columns]
    if profile_z is None or profile_z.empty or not feats or "Cluster" not in profile_z.columns:
        fig = _notice_figure(
            title,
            "Nenhum cluster válido para o radar (por exemplo, todos os pontos são ruído).",
            "Cluster",
        )
        return fig

    theta = [_feature_label(f) for f in feats]
    theta_closed = theta + theta[:1]
    count_col = next((c for c in ("Jogos", "Times") if c in profile_z.columns), None)
    unit = "times" if count_col == "Times" else "jogos"

    rows = profile_z.copy()
    rows["_lbl"] = rows["Cluster"].map(_label_from_name)
    rows = rows.sort_values("_lbl", key=lambda s: s.where(s != -1, 10**6))

    fig = go.Figure()
    max_abs = 0.0
    for _, row in rows.iterrows():
        lbl = int(row["_lbl"])
        color = _cluster_color(lbl)
        r = [float(row[f]) for f in feats]
        max_abs = max(max_abs, max((abs(v) for v in r if not math.isnan(v)), default=0.0))
        extra = ""
        if count_col is not None:
            extra = f"<br>{int(row[count_col])} {unit}"
            if "% do total" in rows.columns:
                extra += f" ({_fmt(row['% do total'])}% do total)"
        fig.add_trace(
            go.Scatterpolar(
                r=r + r[:1],
                theta=theta_closed,
                mode="lines+markers",
                name=str(row["Cluster"]),
                line=dict(color=color, width=2.5),
                marker=dict(color=color, size=6),
                fill="toself",
                fillcolor=_hex_to_rgba(color, 0.15),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>%{theta}: %{r:.2f} desvios-padrão"
                    + extra + "<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatterpolar(
            r=[0.0] * len(theta_closed),
            theta=theta_closed,
            mode="lines",
            name="Média geral (z = 0)",
            line=dict(color=_COLOR_REFERENCE, width=2, dash="dash"),
            hoverinfo="skip",
        )
    )
    limit = max(0.5, math.ceil(max_abs * 1.15 * 4) / 4)
    _finalize(fig, title, None, None, "Cluster", height=520)
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                range=[-limit, limit],
                tickformat=".1f",
                angle=0,
                tickangle=0,
                gridcolor="#DDDDDD",
            ),
            angularaxis=dict(direction="clockwise", rotation=90),
        ),
        margin=dict(l=80, r=80),
    )
    _add_note(
        fig,
        f"{radial_note}<br>Tracejado preto = média geral do conjunto (z = 0); "
        "fora dele = acima da média, dentro = abaixo",
        position="bottom", bottom_shift=30,
    )
    return fig


def radar_profiles(profile_z: pd.DataFrame) -> str:
    return _to_html(_build_radar_profiles(profile_z))


def _hist_bins(values: np.ndarray) -> dict:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return dict(start=0, end=1, size=1)
    vmin, vmax = float(values.min()), float(values.max())
    if vmax == vmin:
        return dict(start=vmin - 0.5, end=vmax + 0.5, size=1)
    edges = np.histogram_bin_edges(values, bins="auto")
    n_bins = int(np.clip(len(edges) - 1, 5, 30))
    size = (vmax - vmin) / n_bins
    if np.allclose(values, np.round(values)):
        size = max(1.0, float(math.ceil(size)))
        return dict(start=math.floor(vmin) - 0.5, end=math.ceil(vmax) + 0.5, size=size)
    return dict(start=vmin, end=vmax + size * 1e-6, size=size)


def _build_histogram_feature(df: pd.DataFrame, feature: str, labels=None) -> go.Figure:
    feature = feature if feature in FEATURES else "PTS"
    unit = _unit(df)
    y_title = f"Número de {unit}"
    by_cluster = labels is not None
    title = f"Distribuição de {_feature_label(feature)}" + (" por cluster" if by_cluster else "")
    title += f" ({len(df)} {unit})"
    if len(df) == 0:
        return _notice_figure(title, "Não há dados para exibir.", "Cluster")

    values = df[feature].to_numpy(dtype=float)
    bins = _hist_bins(values)
    fig = go.Figure()
    hover = (
        "<b>%{fullData.name}</b><br>" + _feature_label(feature)
        + ": %{x}<br>" + y_title + ": %{y}<extra></extra>"
    )
    if by_cluster:
        arr = _as_labels(labels, len(df))
        for lbl in _ordered_labels(arr):
            mask = arr == lbl
            color = _cluster_color(lbl)
            fig.add_trace(
                go.Histogram(
                    x=values[mask], name=cluster_name(lbl), xbins=bins,
                    marker=dict(color=color, line=dict(color="white", width=0.5)),
                    opacity=0.6, legendgroup=cluster_name(lbl), hovertemplate=hover,
                )
            )
            fig.add_vline(
                x=float(np.mean(values[mask])), line=dict(color=color, width=2, dash="dot")
            )
        fig.update_layout(barmode="overlay")
        legend_title = "Cluster"
        note = "Linhas pontilhadas = média de cada cluster; linha tracejada preta = média geral"
    else:
        fig.add_trace(
            go.Histogram(
                x=values, name=unit.capitalize(), xbins=bins,
                marker=dict(color=_COLOR_MAIN, line=dict(color="white", width=0.5)),
                opacity=0.85, hovertemplate=hover,
            )
        )
        legend_title = "Série"
        note = "Linha tracejada = média geral"

    mean = float(np.nanmean(values))
    fig.add_vline(x=mean, line=dict(color=_COLOR_REFERENCE, width=2, dash="dash"))
    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="lines", name=f"Média geral = {_fmt(mean)}",
            line=dict(color=_COLOR_REFERENCE, width=2, dash="dash"), hoverinfo="skip",
        )
    )
    _finalize(fig, title, _axis_label(feature), y_title, legend_title)
    fig.update_layout(bargap=0.05)
    _add_note(fig, note)
    return fig


def histogram_feature(df: pd.DataFrame, feature: str, labels=None) -> str:
    return _to_html(_build_histogram_feature(df, feature, labels))


def _month_order(df: pd.DataFrame) -> list[str]:
    labels = df["MONTH_LABEL"].astype(str)
    if "MONTH" in df.columns:
        keys = df.groupby(labels)["MONTH"].min()
    elif "GAME_DATE" in df.columns:
        keys = pd.to_datetime(df["GAME_DATE"], errors="coerce").groupby(labels).min()
    else:
        def _key(text: str) -> tuple[int, int]:
            mon, _, year = text.partition("/")
            return (int(year) if year.isdigit() else 0, _PT_MONTH_NUM.get(mon, 0))

        return sorted(labels.unique().tolist(), key=_key)
    return keys.sort_values().index.tolist()


def _build_line_evolution(df: pd.DataFrame, labels) -> go.Figure | None:
    if "MONTH_LABEL" not in df.columns:
        return None
    title = "Evolução dos clusters ao longo da temporada (% dos jogos de cada mês)"
    if len(df) == 0:
        return _notice_figure(title, "Não há dados para exibir.", "Cluster")
    arr = _as_labels(labels, len(df))
    months = _month_order(df)
    temp = pd.DataFrame(
        {"mes": df["MONTH_LABEL"].astype(str).to_numpy(), "cluster": arr}
    )
    counts = pd.crosstab(temp["mes"], temp["cluster"]).reindex(
        index=months, columns=_ordered_labels(arr), fill_value=0
    )
    totals = counts.sum(axis=1)
    pct = counts.div(totals.replace(0, np.nan), axis=0).fillna(0.0) * 100.0

    fig = go.Figure()
    for lbl in _ordered_labels(arr):
        color = _cluster_color(lbl)
        custom = np.column_stack([counts[lbl].to_numpy(), totals.to_numpy()])
        fig.add_trace(
            go.Scatter(
                x=months,
                y=pct[lbl].to_numpy(dtype=float),
                mode="lines+markers",
                name=cluster_name(lbl),
                line=dict(color=color, width=2.5, dash="dot" if lbl == -1 else "solid"),
                marker=dict(color=color, size=8),
                customdata=custom,
                hovertemplate=(
                    "<b>%{fullData.name}</b>: %{y:.2f}% "
                    "(%{customdata[0]} de %{customdata[1]} jogos)<extra></extra>"
                ),
            )
        )
    _finalize(
        fig, title, "Mês da temporada", "Percentual dos jogos do mês (%)", "Cluster",
        hovermode="x unified",
    )
    fig.update_xaxes(categoryorder="array", categoryarray=months)
    fig.update_yaxes(rangemode="tozero", ticksuffix="%")
    _add_note(fig, "Em cada mês, as linhas somam 100% · passe o mouse para ver o número de jogos")
    return fig


def line_evolution(df: pd.DataFrame, labels: np.ndarray) -> str:
    fig = _build_line_evolution(df, labels)
    if fig is None:
        return _notice_html("Gráfico disponível apenas na visão por jogo.")
    return _to_html(fig)


def _build_bar_games_per_cluster(labels, unit: str = "jogos") -> go.Figure:
    unit = unit or "jogos"
    arr = _as_labels(labels)
    total = len(arr)
    title = f"Quantidade de {unit} por cluster (total = {total} {unit})"
    if total == 0:
        return _notice_figure(title, "Não há dados para exibir.", "Cluster")
    fig = go.Figure()
    max_count = 0
    for lbl in _ordered_labels(arr):
        count = int(np.sum(arr == lbl))
        max_count = max(max_count, count)
        fig.add_trace(
            go.Bar(
                x=[cluster_name(lbl)],
                y=[count],
                name=cluster_name(lbl),
                marker=dict(color=_cluster_color(lbl)),
                text=[count],
                texttemplate="%{y}",
                textposition="outside",
                customdata=[[count / total * 100.0]],
                hovertemplate=(
                    "<b>%{x}</b><br>%{y} " + unit
                    + "<br>%{customdata[0]:.2f}% do total<extra></extra>"
                ),
            )
        )
    _finalize(fig, title, "Cluster", f"Número de {unit}", "Cluster")
    fig.update_layout(barmode="overlay", bargap=0.35)
    fig.update_yaxes(range=[0, max_count * 1.15 + 1])
    return fig


def bar_games_per_cluster(labels: np.ndarray, unit: str = "jogos") -> str:
    return _to_html(_build_bar_games_per_cluster(labels, unit))


def _build_k_comparison(
    df: pd.DataFrame,
    labels_by_k: dict[int, np.ndarray],
    silhouettes: dict[int, float | None],
) -> go.Figure:
    ks = sorted(int(k) for k in (labels_by_k or {}))
    title = (
        f"Comparação dos agrupamentos para K = {_join_pt(ks)} (mesma projeção PCA)"
        if ks else "Comparação dos agrupamentos por K (mesma projeção PCA)"
    )
    if not ks or len(df) < 2:
        return _notice_figure(
            title, "São necessários ao menos 1 valor de K e 2 observações.", "Cluster"
        )
    labels_map = {int(k): v for k, v in labels_by_k.items()}
    sil = {int(k): v for k, v in (silhouettes or {}).items()}
    valid = [float(sil[k]) for k in ks if not _is_missing(sil.get(k))]
    best = max(valid) if valid else None

    panel_titles = []
    for k in ks:
        text = f"K = {k} — Silhouette = {_fmt(sil.get(k))}"
        if best is not None and not _is_missing(sil.get(k)) and math.isclose(float(sil[k]), best):
            text += " (maior)"
        panel_titles.append(text)

    coords, ratios = _pca_projection(df)
    fig = make_subplots(
        rows=1, cols=len(ks), subplot_titles=panel_titles,
        shared_yaxes=True, horizontal_spacing=0.035,
    )
    seen: set[str] = set()
    coord_hover = "<br>CP1: %{x:.2f}<br>CP2: %{y:.2f}"
    for i, k in enumerate(ks, start=1):
        arr = _as_labels(labels_map[k], len(df))
        _add_cluster_points(
            fig, df, arr, coords[:, 0], coords[:, 1], coord_hover,
            row=1, col=i, legend_seen=seen, marker_size=8 if _is_game_view(df) else 10,
        )
        _add_centroids(fig, arr, coords[:, 0], coords[:, 1], "CP1", "CP2", row=1, col=i)
        fig.update_xaxes(title_text=_pca_axis(1, ratios[0], short=True), row=1, col=i)
    _add_team_symbol_legend(fig, df, row=1, col=1)
    fig.update_yaxes(title_text=_pca_axis(2, ratios[1], short=True), row=1, col=1)
    for ann in fig.layout.annotations:
        ann.font = dict(size=13)
    _finalize(fig, title, None, None, "Cluster", height=500)
    _add_note(
        fig,
        "Mesma projeção PCA nos painéis; muda apenas o agrupamento · × = centroide · "
        "maior Silhouette = clusters mais coesos e separados",
        position="bottom",
    )
    return fig


def k_comparison(
    df: pd.DataFrame,
    labels_by_k: dict[int, np.ndarray],
    silhouettes: dict[int, float | None],
) -> str:
    return _to_html(_build_k_comparison(df, labels_by_k, silhouettes))


def _build_silhouette_bar(table: pd.DataFrame, x_col: str = "K") -> go.Figure:
    by_k = x_col == "K"
    title = (
        "Silhouette Score por número de clusters K (maior é melhor)"
        if by_k else f"Silhouette Score por {x_col.lower()} (maior é melhor)"
    )
    x_title = "Número de clusters (K)" if by_k else x_col
    if table is None or table.empty or x_col not in table.columns or "Silhouette" not in table.columns:
        return _notice_figure(title, "Tabela sem dados de Silhouette.", "Destaque")

    cats = [
        f"K = {int(v)}" if by_k else _short_algo(v) for v in table[x_col].tolist()
    ]
    full = [str(v) for v in table[x_col].tolist()]
    sil = pd.to_numeric(table["Silhouette"], errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(sil)
    best_mask = np.zeros(len(sil), dtype=bool)
    if valid.any():
        best_mask = valid & np.isclose(sil, np.nanmax(sil))
    texts = np.array([_fmt(v) for v in sil], dtype=object)
    y = np.nan_to_num(sil, nan=0.0)

    fig = go.Figure()
    for is_best, name, color in ((True, "Maior Silhouette", _COLOR_MAIN), (False, "Demais", _COLOR_LIGHT)):
        sel = best_mask == is_best
        if not sel.any():
            continue
        fig.add_trace(
            go.Bar(
                x=np.array(cats, dtype=object)[sel],
                y=y[sel],
                name=name,
                marker=dict(color=color),
                text=texts[sel],
                textposition="outside",
                customdata=np.array(full, dtype=object)[sel],
                hovertemplate="<b>%{customdata}</b><br>Silhouette: %{text}<extra></extra>",
            )
        )
    lo = min(0.0, float(np.nanmin(sil)) - 0.08) if valid.any() else 0.0
    hi = min(1.08, max(0.1, float(np.nanmax(sil)) + 0.08)) if valid.any() else 1.0
    _finalize(fig, title, x_title, "Silhouette Score (−1 a 1)", "Destaque")
    fig.update_layout(barmode="overlay", bargap=0.4)
    fig.update_xaxes(categoryorder="array", categoryarray=cats)
    fig.update_yaxes(range=[lo, hi], zeroline=True, zerolinecolor="#888888")
    if (~valid).any():
        _add_note(fig, "n/d = Silhouette indefinida (menos de 2 clusters válidos)")
    return fig


def silhouette_bar(table: pd.DataFrame, x_col: str = "K") -> str:
    return _to_html(_build_silhouette_bar(table, x_col))


def _build_elbow_chart(table: pd.DataFrame) -> go.Figure:
    title = "Método do cotovelo (K-Means): inércia por número de clusters K"
    x_title = "Número de clusters (K)"
    y_title = "Inércia (soma dos quadrados intra-cluster, z-score)"
    if table is None or table.empty or not {"K", "Inércia"}.issubset(table.columns):
        return _notice_figure(title, "Tabela sem dados de inércia.", "Série")
    fig = go.Figure(
        go.Scatter(
            x=table["K"].astype(int).to_numpy(),
            y=pd.to_numeric(table["Inércia"], errors="coerce").to_numpy(dtype=float),
            mode="lines+markers",
            name="Inércia (K-Means)",
            line=dict(color=_COLOR_MAIN, width=2.5),
            marker=dict(color=_COLOR_MAIN, size=9),
            hovertemplate="K = %{x}<br>Inércia: %{y:.2f}<extra></extra>",
        )
    )
    _finalize(fig, title, x_title, y_title, "Série")
    fig.update_xaxes(dtick=1)
    _add_note(fig, "Procure o “cotovelo”: o K a partir do qual a queda da inércia desacelera")
    return fig


def elbow_chart(table: pd.DataFrame) -> str:
    return _to_html(_build_elbow_chart(table))


def _build_k_distance_chart(distances: np.ndarray, eps: float | None) -> go.Figure:
    title = "Curva k-distância para escolha do ε (DBSCAN)"
    x_title = "Pontos ordenados pela distância (posição)"
    y_title = "Distância ao k-ésimo vizinho (z-score)"
    d = np.sort(np.asarray(distances, dtype=float).ravel()) if distances is not None else np.array([])
    if len(d) == 0:
        return _notice_figure(title, "Não há distâncias para exibir.", "Série")
    xs = np.arange(1, len(d) + 1)
    fig = go.Figure(
        go.Scatter(
            x=xs, y=d, mode="lines", name="Distância ao k-ésimo vizinho",
            line=dict(color=_COLOR_MAIN, width=2.5),
            hovertemplate="Posição %{x}<br>Distância: %{y:.2f}<extra></extra>",
        )
    )
    if not _is_missing(eps):
        label = f"ε escolhido = {_fmt(eps)}"
        fig.add_trace(
            go.Scatter(
                x=[xs[0], xs[-1]], y=[float(eps), float(eps)], mode="lines", name=label,
                line=dict(color=_COLOR_ACCENT, width=2, dash="dash"),
                hovertemplate=label + "<extra></extra>",
            )
        )
        fig.add_annotation(
            x=xs[0], y=float(eps), text=label, showarrow=False, xanchor="left",
            yanchor="bottom", font=dict(color=_COLOR_ACCENT, size=12),
        )
    _finalize(fig, title, x_title, y_title, "Série")
    _add_note(fig, "Pontos com distância acima de ε tendem a virar ruído · o ε costuma ficar perto do “joelho” da curva")
    return fig


def k_distance_chart(distances: np.ndarray, eps: float) -> str:
    return _to_html(_build_k_distance_chart(distances, eps))


def _leaf_labels(df: pd.DataFrame) -> list[str]:
    n = len(df)
    abbr = (
        df["TEAM_ABBR"].astype(str).tolist() if "TEAM_ABBR" in df.columns
        else (df["TEAM_NAME"].astype(str).tolist() if "TEAM_NAME" in df.columns
              else [str(i) for i in range(n)])
    )
    if _is_game_view(df) and "GAME_DATE" in df.columns:
        dates = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.strftime("%d/%m").fillna("")
        return [f"{a} {d}".strip() for a, d in zip(abbr, dates)]
    return abbr


def _build_dendrogram_chart(df: pd.DataFrame, max_leaves: int = 60) -> go.Figure:
    n = len(df)
    unit = _unit(df)
    max_leaves = max(2, int(max_leaves))
    truncated = n > max_leaves
    title = f"Dendrograma (Ward) — {n} {unit}"
    if truncated:
        title += f", truncado nos {max_leaves} últimos grupos"
    y_title = "Distância de ligação (Ward)"
    x_title = (
        "Times (sigla)" if unit == "times"
        else ("Jogos (folhas: jogo ou grupo de n jogos)" if truncated else "Jogos (sigla e data)")
    )
    if n < 2:
        return _notice_figure(title, "São necessárias ao menos 2 observações.", "Elemento")

    X_scaled, _ = scale_features(df, FEATURES)
    Z = linkage(X_scaled, method="ward")
    dendro = dendrogram(
        Z,
        no_plot=True,
        labels=_leaf_labels(df),
        truncate_mode="lastp" if truncated else None,
        p=max_leaves,
    )
    xs: list = []
    ys: list = []
    for ic, dc in zip(dendro["icoord"], dendro["dcoord"]):
        xs += list(ic) + [None]
        ys += list(dc) + [None]
    fig = go.Figure(
        go.Scatter(
            x=xs, y=ys, mode="lines", name="Fusões (ligações Ward)",
            line=dict(color="#444444", width=1.4),
            hovertemplate="Distância de ligação: %{y:.2f}<extra></extra>",
        )
    )

    leaves = [
        f"{lf[1:-1]} {unit}" if lf.startswith("(") and lf.endswith(")") else lf
        for lf in dendro["ivl"]
    ]
    x_max = 10 * len(leaves)
    for k, dash in ((2, "dot"), (3, "dash"), (4, "dashdot")):
        if k > n:
            continue
        hi = float(Z[n - k, 2])
        lo = float(Z[n - k - 1, 2]) if n - k - 1 >= 0 else 0.0
        cut = (hi + lo) / 2.0
        fig.add_trace(
            go.Scatter(
                x=[0, x_max], y=[cut, cut], mode="lines", name=f"Corte para K = {k}",
                line=dict(color=_COLOR_ACCENT, width=1.6, dash=dash),
                hovertemplate=f"Corte para K = {k}: altura %{{y:.2f}}<extra></extra>",
            )
        )

    _finalize(fig, title, x_title, y_title, "Elemento", height=520)
    fig.update_xaxes(
        tickmode="array",
        tickvals=[5 + 10 * i for i in range(len(leaves))],
        ticktext=leaves,
        tickangle=-90,
        tickfont=dict(size=9 if len(leaves) > 40 else 11),
        range=[0, x_max],
        showgrid=False,
    )
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(margin=dict(b=120))
    note = "Linhas tracejadas = altura de corte que produz K clusters"
    if truncated:
        note += f" · folhas “n {unit}” juntam n {unit} fundidos abaixo do truncamento"
    _add_note(fig, note)
    return fig


def dendrogram_chart(df: pd.DataFrame, max_leaves: int = 60) -> str:
    return _to_html(_build_dendrogram_chart(df, max_leaves))


def _build_gmm_bic_chart(table: pd.DataFrame) -> go.Figure:
    title = "BIC do GMM por número de componentes K (menor é melhor)"
    x_title = "Número de componentes (K)"
    y_title = "BIC (Bayesian Information Criterion)"
    if table is None or table.empty or not {"K", "BIC"}.issubset(table.columns):
        return _notice_figure(title, "Tabela sem dados de BIC.", "Série")
    ks = table["K"].astype(int).to_numpy()
    bic = pd.to_numeric(table["BIC"], errors="coerce").to_numpy(dtype=float)
    fig = go.Figure(
        go.Scatter(
            x=ks, y=bic, mode="lines+markers", name="BIC (GMM)",
            line=dict(color=_COLOR_MAIN, width=2.5), marker=dict(color=_COLOR_MAIN, size=9),
            hovertemplate="K = %{x}<br>BIC: %{y:.2f}<extra></extra>",
        )
    )
    if (~np.isnan(bic)).any():
        i = int(np.nanargmin(bic))
        fig.add_trace(
            go.Scatter(
                x=[ks[i]], y=[bic[i]], mode="markers", name=f"Menor BIC (K = {ks[i]})",
                marker=dict(symbol="star", size=18, color=_COLOR_ACCENT,
                            line=dict(color="#222222", width=1)),
                hovertemplate="Menor BIC<br>K = %{x}<br>BIC: %{y:.2f}<extra></extra>",
            )
        )
    _finalize(fig, title, x_title, y_title, "Série")
    fig.update_xaxes(dtick=1)
    _add_note(fig, "O BIC equilibra ajuste e complexidade: o menor valor indica o K preferido pelo GMM")
    return fig


def gmm_bic_chart(table: pd.DataFrame) -> str:
    return _to_html(_build_gmm_bic_chart(table))


_METRICS = [
    ("Silhouette", "Silhouette (↑ maior é melhor)", "Silhouette (−1 a 1)", "max"),
    ("Davies-Bouldin", "Davies-Bouldin (↓ menor é melhor)", "Índice Davies-Bouldin (≥ 0)", "min"),
    ("Calinski-Harabasz", "Calinski-Harabasz (↑ maior é melhor)", "Índice Calinski-Harabasz (≥ 0)", "max"),
]


def _build_algorithms_metrics_chart(table: pd.DataFrame) -> go.Figure:
    title = "Comparação dos algoritmos por métricas internas de qualidade"
    needed = {"Algoritmo"} | {m[0] for m in _METRICS}
    if table is None or table.empty or not needed.issubset(table.columns):
        return _notice_figure(title, "Tabela sem as métricas dos algoritmos.", "Algoritmo")

    algos = [str(a) for a in table["Algoritmo"].tolist()]
    short = [_short_algo(a) for a in algos]
    colors = {a: _ALGO_COLORS[i % len(_ALGO_COLORS)] for i, a in enumerate(algos)}
    extra_cols = [c for c in ("Clusters encontrados", "% ruído") if c in table.columns]

    fig = make_subplots(
        rows=1, cols=3, subplot_titles=[m[1] for m in _METRICS], horizontal_spacing=0.08
    )
    for c, (col, _, y_title, best_rule) in enumerate(_METRICS, start=1):
        vals = pd.to_numeric(table[col], errors="coerce").to_numpy(dtype=float)
        best_i = None
        if (~np.isnan(vals)).any():
            best_i = int(np.nanargmax(vals) if best_rule == "max" else np.nanargmin(vals))
        for i, algo in enumerate(algos):
            v = vals[i]
            text = _fmt(v) + (" ★" if i == best_i else "")
            extra = ""
            for ec in extra_cols:
                ev = table[ec].iloc[i]
                extra += f"<br>{ec}: " + (
                    f"{_fmt(ev)}%" if ec == "% ruído" else f"{int(ev)}"
                )
            fig.add_trace(
                go.Bar(
                    x=[short[i]], y=[0.0 if np.isnan(v) else v], name=algo,
                    legendgroup=algo, showlegend=(c == 1),
                    marker=dict(
                        color=colors[algo],
                        line=dict(color="#222222", width=2.5 if i == best_i else 0),
                    ),
                    text=[text], textposition="outside", cliponaxis=False,
                    hovertemplate=(
                        f"<b>{algo}</b><br>{col}: {_fmt(v)}" + extra + "<extra></extra>"
                    ),
                ),
                row=1, col=c,
            )
        finite = vals[~np.isnan(vals)]
        top = float(finite.max()) if len(finite) else 1.0
        bottom = min(0.0, float(finite.min())) if len(finite) else 0.0
        fig.update_yaxes(title_text=y_title, range=[bottom * 1.2, top * 1.2 if top > 0 else 1.0],
                         row=1, col=c)
        fig.update_xaxes(title_text="Algoritmo", tickangle=-30, row=1, col=c)
    for ann in fig.layout.annotations:
        ann.font = dict(size=13)
    _finalize(fig, title, None, None, "Algoritmo", height=500)
    fig.update_layout(barmode="overlay", bargap=0.25)
    _add_note(fig, "★ e contorno preto = melhor valor em cada métrica (DBSCAN: métricas calculadas sem o ruído)",
              position="bottom", bottom_shift=125)
    return fig


def algorithms_metrics_chart(table: pd.DataFrame) -> str:
    return _to_html(_build_algorithms_metrics_chart(table))


def _build_algorithms_agreement_heatmap(labels_by_algo: dict[str, np.ndarray]) -> go.Figure:
    title = "Concordância entre algoritmos (Adjusted Rand Index)"
    names = list((labels_by_algo or {}).keys())
    if not names:
        return _notice_figure(title, "Nenhum algoritmo informado.", "ARI")
    arrays = [_as_labels(labels_by_algo[n]) for n in names]
    if len({len(a) for a in arrays}) > 1:
        raise ValueError("Todos os vetores de rótulos precisam ter o mesmo tamanho.")
    m = len(names)
    ari = np.ones((m, m), dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            ari[i, j] = ari[j, i] = float(adjusted_rand_score(arrays[i], arrays[j]))
    short = [_short_algo(n) for n in names]
    fig = go.Figure(
        go.Heatmap(
            z=ari, x=short, y=short, zmin=0, zmax=1, colorscale="Blues",
            texttemplate="%{z:.2f}", textfont=dict(size=13),
            colorbar=dict(title=dict(text="ARI (0 a 1)")),
            hovertemplate="%{y} × %{x}<br>ARI = %{z:.2f}<extra></extra>",
        )
    )
    _finalize(fig, title, "Algoritmo", "Algoritmo", "ARI", height=500)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-30)
    _add_note(fig, "1 = mesmas partições; 0 = concordância equivalente ao acaso · ruído do DBSCAN conta como um grupo próprio")
    return fig


def algorithms_agreement_heatmap(labels_by_algo: dict[str, np.ndarray]) -> str:
    return _to_html(_build_algorithms_agreement_heatmap(labels_by_algo))


def _build_team_distribution_chart(dist: pd.DataFrame) -> go.Figure:
    title = "Distribuição dos jogos de cada time pelos clusters (100% por time)"
    x_title = "Percentual dos jogos do time (%)"
    if dist is None or dist.empty:
        return _notice_figure(title, "Não há dados para exibir.", "Cluster")
    data = dist.set_index("TEAM_NAME") if "TEAM_NAME" in dist.columns else dist.copy()
    cluster_cols = [c for c in data.columns if str(c).startswith("Cluster") or str(c) == "Ruído"]
    cluster_cols.sort(key=lambda c: (_label_from_name(c) == -1, _label_from_name(c)))
    if not cluster_cols:
        return _notice_figure(title, "Tabela sem colunas de cluster.", "Cluster")
    data = data[cluster_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    dominant = data.to_numpy().argmax(axis=1)
    share = data.to_numpy().max(axis=1)
    order = sorted(range(len(data)), key=lambda i: (dominant[i], -share[i], str(data.index[i])))
    teams = [str(data.index[i]) for i in order]
    data = data.iloc[order]
    ticktext = [f"<b>{t}</b>" if t in GROUP_TEAMS else t for t in teams]

    fig = go.Figure()
    for col in cluster_cols:
        vals = data[col].to_numpy(dtype=float)
        fig.add_trace(
            go.Bar(
                y=teams, x=vals, orientation="h", name=str(col),
                marker=dict(color=_cluster_color(_label_from_name(col)),
                            line=dict(color="white", width=0.5)),
                text=[f"{_fmt(v)}%" if v >= 12 else "" for v in vals],
                textposition="inside", insidetextanchor="middle",
                textfont=dict(color="white", size=11),
                hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:.2f}% dos jogos<extra></extra>",
            )
        )
    height = max(380, 24 * len(teams) + 190)
    _finalize(fig, title, x_title, "Time", "Cluster", height=height)
    fig.update_layout(barmode="stack", bargap=0.2, margin=dict(l=170), legend_traceorder="normal")
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_yaxes(
        categoryorder="array", categoryarray=teams, autorange="reversed",
        tickmode="array", tickvals=teams, ticktext=ticktext,
    )
    _add_note(fig, "Times ordenados pelo cluster predominante; times do grupo em negrito")
    return fig


def team_distribution_chart(dist: pd.DataFrame) -> str:
    return _to_html(_build_team_distribution_chart(dist))
