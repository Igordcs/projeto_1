"""Stub temporário da Etapa 0 (dono: Pessoa 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def cluster_name(label: int) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def scatter_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    x: str = "PTS",
    y: str = "AST",
    title_context: str = "",
) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def scatter_pca(
    df: pd.DataFrame, labels: np.ndarray, title_context: str = ""
) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def boxplot_by_cluster(
    df: pd.DataFrame, labels: np.ndarray, feature: str
) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def radar_profiles(profile_z: pd.DataFrame) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def histogram_feature(
    df: pd.DataFrame, feature: str, labels=None
) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def line_evolution(df: pd.DataFrame, labels: np.ndarray) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def bar_games_per_cluster(
    labels: np.ndarray, unit: str = "jogos"
) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def k_comparison(
    df: pd.DataFrame,
    labels_by_k: dict[int, np.ndarray],
    silhouettes: dict[int, float | None],
) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def silhouette_bar(table: pd.DataFrame, x_col: str = "K") -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def elbow_chart(table: pd.DataFrame) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def k_distance_chart(distances: np.ndarray, eps: float) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def dendrogram_chart(df: pd.DataFrame, max_leaves: int = 60) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def gmm_bic_chart(table: pd.DataFrame) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def algorithms_metrics_chart(table: pd.DataFrame) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def algorithms_agreement_heatmap(
    labels_by_algo: dict[str, np.ndarray]
) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")


def team_distribution_chart(dist: pd.DataFrame) -> str:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 3.")
