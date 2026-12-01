"""Stub temporário da Etapa 0 (dono: Pessoa 2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.data import FEATURES

ALGORITHMS: dict[str, str] = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical Clustering (Ward)",
    "dbscan": "DBSCAN",
    "gmm": "Gaussian Mixture Model (GMM)",
    "spectral": "Spectral Clustering",
}


@dataclass
class ClusterResult:
    algorithm: str
    labels: np.ndarray
    n_clusters: int
    silhouette: float | None
    params: dict
    extra: dict


def run_clustering(
    df: pd.DataFrame,
    algorithm: str = "kmeans",
    k: int = 3,
    eps: float | None = None,
    min_samples: int | None = None,
    features: list[str] = FEATURES,
) -> ClusterResult:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def compare_k(
    df: pd.DataFrame, algorithm: str, ks=(2, 3, 4)
) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def compare_algorithms(
    df: pd.DataFrame, k: int = 3, eps=None, min_samples=None
) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def all_labels(
    df: pd.DataFrame, k: int = 3, eps=None, min_samples=None
) -> dict[str, np.ndarray]:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def suggest_dbscan_params(X_scaled: np.ndarray) -> dict:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def k_distance_curve(df: pd.DataFrame, min_samples: int) -> np.ndarray:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def elbow_curve(df: pd.DataFrame, ks=range(1, 11)) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")
