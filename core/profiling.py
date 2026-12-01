"""Stub temporário da Etapa 0 (dono: Pessoa 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def cluster_profile_z(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def highlight_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def name_clusters(df: pd.DataFrame, labels: np.ndarray) -> dict[int, dict]:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def describe_by_cluster(
    df: pd.DataFrame, labels: np.ndarray, feature: str
) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")


def team_distribution(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    raise NotImplementedError("Stub da Etapa 0 — a implementar pela Pessoa 2.")
