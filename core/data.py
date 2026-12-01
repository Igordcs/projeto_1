"""Módulo de carregamento, filtragem e padronização dos dados de clustering."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURES: list[str] = ["PTS", "REB", "AST", "STL", "BLK", "PF", "FG3M"]
FEATURE_LABELS: dict[str, str] = {
    "PTS": "Pontos",
    "REB": "Rebotes",
    "AST": "Assistências",
    "STL": "Roubos de bola",
    "BLK": "Tocos (bloqueios)",
    "PF": "Faltas pessoais",
    "FG3M": "Cestas de 3 pontos convertidas",
}
FEATURE_UNIT: str = "por jogo"
GROUP_TEAMS: list[str] = ["Boston Celtics", "New Orleans Pelicans"]
TEAM_OPTIONS: list[str] = ["Ambos", "Boston Celtics", "New Orleans Pelicans"]
K_OPTIONS: list[int] = [2, 3, 4, 5, 6]
DEFAULT_K: int = 3
RANDOM_STATE: int = 42

_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "stats_times_regular_final.csv"
)

_PT_MONTHS: dict[int, str] = {
    1: "Jan",
    2: "Fev",
    3: "Mar",
    4: "Abr",
    5: "Mai",
    6: "Jun",
    7: "Jul",
    8: "Ago",
    9: "Set",
    10: "Out",
    11: "Nov",
    12: "Dez",
}


@lru_cache(maxsize=1)
def _load_games_cached() -> pd.DataFrame:
    """Lê o CSV oficial uma única vez e prepara as colunas derivadas."""
    df = pd.read_csv(_DATA_PATH)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    matchup_tokens = df["MATCHUP"].astype(str).str.split()
    df["TEAM_ABBR"] = matchup_tokens.str[0]
    df["OPPONENT"] = matchup_tokens.str[-1]
    df["HOME"] = df["MATCHUP"].astype(str).str.contains("vs.", regex=False)
    df["OVERTIME"] = df["MIN"] > 240
    df["MONTH"] = df["GAME_DATE"].dt.strftime("%Y-%m")
    df["MONTH_LABEL"] = (
        df["GAME_DATE"].dt.month.map(_PT_MONTHS)
        + "/"
        + df["GAME_DATE"].dt.year.astype(str)
    )

    df = df.sort_values(["TEAM_NAME", "GAME_DATE"], kind="mergesort").reset_index(
        drop=True
    )
    return df


def load_games() -> pd.DataFrame:
    """Os 2238 jogos (cacheado; devolve cópia). GAME_DATE em datetime. Ordenado por TEAM_NAME, GAME_DATE.
    Colunas extras: TEAM_ABBR (1º token de MATCHUP, ex. 'BOS'), OPPONENT (último token),
    HOME (bool, 'vs.' em MATCHUP), OVERTIME (bool, MIN > 240),
    MONTH (str 'AAAA-MM'), MONTH_LABEL (str 'Out/2025', 'Nov/2025', ...)."""
    return _load_games_cached().copy()


def get_group_games(team: str = "Ambos") -> pd.DataFrame:
    """Jogos de um time do grupo, ou dos dois ('Ambos'). reset_index(drop=True). ValueError se team inválido."""
    if team not in TEAM_OPTIONS:
        raise ValueError(
            f"Time inválido: {team!r}. Opções permitidas: {TEAM_OPTIONS}."
        )
    df = load_games()
    if team == "Ambos":
        filtered = df[df["TEAM_NAME"].isin(GROUP_TEAMS)]
    else:
        filtered = df[df["TEAM_NAME"] == team]
    return filtered.reset_index(drop=True)


def get_all_games() -> pd.DataFrame:
    """Todos os 2238 jogos (visão 'jogos'). reset_index(drop=True)."""
    return load_games().reset_index(drop=True)


def get_team_profiles() -> pd.DataFrame:
    """30 linhas (visão 'times'), ordenado por TEAM_NAME, reset_index.
    Colunas: TEAM_NAME, TEAM_ABBR, GAMES (int), WIN_PCT (vitórias/jogos, 0–1), + médias das 7 FEATURES."""
    df = load_games()
    agg_spec: dict[str, tuple[str, str]] = {
        "TEAM_ABBR": ("TEAM_ABBR", "first"),
        "GAMES": ("Game_ID", "count"),
        "WIN_PCT": ("WL", "mean"),
    }
    for feat in FEATURES:
        agg_spec[feat] = (feat, "mean")

    profiles = (
        df.groupby("TEAM_NAME", as_index=False)
        .agg(**agg_spec)
        .sort_values("TEAM_NAME", kind="mergesort")
        .reset_index(drop=True)
    )
    profiles["GAMES"] = profiles["GAMES"].astype(int)
    return profiles


def scale_features(
    df: pd.DataFrame, features: list[str] = FEATURES
) -> tuple[np.ndarray, StandardScaler]:
    """StandardScaler ajustado em df[features]. Retorna (X_scaled, scaler)."""
    scaler = StandardScaler()
    values = df[list(features)].to_numpy(dtype=float)
    X_scaled = scaler.fit_transform(values)
    return X_scaled, scaler
