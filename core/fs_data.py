"""Projeto 3 — Seleção de variáveis: constantes, rótulos e construção do dataset por time/alvo/modo.

Reaproveita o carregamento do Projeto 2 (`core.data.load_games`): o CSV não é lido de novo aqui.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from core.data import GROUP_TEAMS, RANDOM_STATE, load_games

__all__ = [
    "GROUP_TEAMS",
    "TEAMS",
    "DEFAULT_TEAM",
    "TARGETS",
    "DEFAULT_TARGET",
    "BASE_CANDIDATES",
    "MODES",
    "DEFAULT_MODE",
    "WINDOWS",
    "DEFAULT_WINDOW",
    "TOP_OPTIONS",
    "DEFAULT_TOP",
    "RANDOM_STATE",
    "LEAKAGE_RULES",
    "LEAKAGE_REASONS",
    "VAR_LABELS",
    "VAR_UNITS",
    "REST_DAYS_CAP",
    "var_label",
    "base_code",
    "load_games_fs",
    "build_dataset",
]

DEFAULT_TEAM: str = "Boston Celtics"

TARGETS: list[str] = [
    "PTS", "AST", "REB", "OREB", "DREB", "FG3M", "FGM",
    "FG_PCT", "FG3_PCT", "FTM", "STL", "BLK", "TOV", "PF",
]
DEFAULT_TARGET: str = "PTS"

BASE_CANDIDATES: list[str] = [
    "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA", "FT_PCT",
    "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS", "MIN",
    "HOME", "REST_DAYS",
]
# Variáveis conhecidas antes do jogo: no modo preditivo entram com o valor do próprio jogo.
_PRE_GAME_VARS: tuple[str, ...] = ("HOME", "REST_DAYS")

MODES: dict[str, str] = {
    "mesmo_jogo": "Explicativo — estatísticas do mesmo jogo",
    "proximo_jogo": "Preditivo — médias dos jogos anteriores",
}
DEFAULT_MODE: str = "mesmo_jogo"

WINDOWS: list[int] = [3, 5, 10]
DEFAULT_WINDOW: int = 5

TOP_OPTIONS: list[int] = [3, 5, 10]
DEFAULT_TOP: int = 5

REST_DAYS_CAP: int = 4

# Candidatas que compõem o alvo por definição (só valem no modo "mesmo_jogo").
LEAKAGE_RULES: dict[str, list[str]] = {
    "PTS": ["FGM", "FG3M", "FTM"],
    "REB": ["OREB", "DREB"],
    "OREB": ["REB"],
    "DREB": ["REB"],
    "FGM": ["FG_PCT", "PTS"],
    "FG_PCT": ["FGM"],
    "FG3M": ["FG3_PCT"],
    "FG3_PCT": ["FG3M"],
    "FTM": ["FT_PCT", "PTS"],
    "AST": [],
    "STL": [],
    "BLK": [],
    "TOV": [],
    "PF": [],
}

# Identidade matemática que justifica cada regra de vazamento: (alvo, candidata) -> texto.
LEAKAGE_REASONS: dict[tuple[str, str], str] = {
    ("PTS", "FGM"): "PTS = 2·FGM + FG3M + FTM (FGM é parcela da pontuação)",
    ("PTS", "FG3M"): "PTS = 2·FGM + FG3M + FTM (FG3M é parcela da pontuação)",
    ("PTS", "FTM"): "PTS = 2·FGM + FG3M + FTM (FTM é parcela da pontuação)",
    ("REB", "OREB"): "REB = OREB + DREB (OREB é parcela do alvo)",
    ("REB", "DREB"): "REB = OREB + DREB (DREB é parcela do alvo)",
    ("OREB", "REB"): "REB = OREB + DREB (REB contém o alvo)",
    ("DREB", "REB"): "REB = OREB + DREB (REB contém o alvo)",
    ("FGM", "FG_PCT"): "FGM = FG_PCT × FGA (com FGA, FG_PCT reconstrói o alvo)",
    ("FGM", "PTS"): "PTS = 2·FGM + FG3M + FTM (PTS contém o alvo)",
    ("FG_PCT", "FGM"): "FG_PCT = FGM / FGA (com FGA, FGM reconstrói o alvo)",
    ("FG3M", "FG3_PCT"): "FG3M = FG3_PCT × FG3A (com FG3A, FG3_PCT reconstrói o alvo)",
    ("FG3_PCT", "FG3M"): "FG3_PCT = FG3M / FG3A (com FG3A, FG3M reconstrói o alvo)",
    ("FTM", "FT_PCT"): "FTM = FT_PCT × FTA (com FTA, FT_PCT reconstrói o alvo)",
    ("FTM", "PTS"): "PTS = 2·FGM + FG3M + FTM (PTS contém o alvo)",
}

VAR_LABELS: dict[str, str] = {
    "PTS": "Pontos",
    "FGM": "Arremessos de quadra convertidos",
    "FGA": "Arremessos de quadra tentados",
    "FG_PCT": "Aproveitamento nos arremessos de quadra",
    "FG3M": "Cestas de 3 convertidas",
    "FG3A": "Arremessos de 3 tentados",
    "FG3_PCT": "Aproveitamento nos arremessos de 3",
    "FTM": "Lances livres convertidos",
    "FTA": "Lances livres tentados",
    "FT_PCT": "Aproveitamento nos lances livres",
    "OREB": "Rebotes ofensivos",
    "DREB": "Rebotes defensivos",
    "REB": "Rebotes",
    "AST": "Assistências",
    "STL": "Roubos de bola",
    "BLK": "Tocos",
    "TOV": "Erros (turnovers)",
    "PF": "Faltas pessoais",
    "MIN": "Minutos jogados pelo time",
    "HOME": "Jogo em casa",
    "REST_DAYS": "Dias de descanso",
}

VAR_UNITS: dict[str, str] = {
    **{code: "por jogo" for code in VAR_LABELS},
    "FG_PCT": "proporção 0–1",
    "FG3_PCT": "proporção 0–1",
    "FT_PCT": "proporção 0–1",
    "MIN": "minutos",
    "HOME": "0 = fora, 1 = casa",
    "REST_DAYS": "dias",
}

_SUFFIX_RE = re.compile(r"^(?P<base>.+)_M(?P<n>\d+)$")


def base_code(code: str) -> str:
    """'PTS_M5' -> 'PTS'; 'PTS' -> 'PTS'."""
    match = _SUFFIX_RE.match(str(code))
    if match and match.group("base") in VAR_LABELS:
        return match.group("base")
    return str(code)


def var_label(code: str, with_unit: bool = False) -> str:
    """'PTS' -> 'Pontos'; 'PTS_M5' -> 'Pontos (média dos 5 jogos anteriores)';
    with_unit acrescenta a unidade, ex. 'Pontos (por jogo)'. Código desconhecido volta como veio."""
    code = str(code)
    match = _SUFFIX_RE.match(code)
    if match and match.group("base") in VAR_LABELS:
        base = match.group("base")
        label = f"{VAR_LABELS[base]} (média dos {match.group('n')} jogos anteriores)"
    elif code in VAR_LABELS:
        base = code
        label = VAR_LABELS[code]
    else:
        return code
    if with_unit:
        label = f"{label} ({VAR_UNITS[base]})"
    return label


@lru_cache(maxsize=1)
def _load_games_fs_cached() -> pd.DataFrame:
    df = load_games()
    df["HOME"] = df["HOME"].astype(int)
    rest = df.groupby("TEAM_NAME", sort=False)["GAME_DATE"].diff().dt.days
    df["REST_DAYS"] = rest.fillna(REST_DAYS_CAP).clip(upper=REST_DAYS_CAP).astype(int)
    return df.sort_values(["TEAM_NAME", "GAME_DATE"], kind="mergesort").reset_index(drop=True)


def load_games_fs() -> pd.DataFrame:
    """Os 2238 jogos para o Projeto 3 (cacheado; devolve cópia). Parte de core.data.load_games()
    (NÃO lê o CSV de novo), converte HOME para int (0/1) e cria REST_DAYS (dias desde o jogo
    anterior do mesmo time, limitado a 4; no 1º jogo da temporada = 4). Ordenado por TEAM_NAME, GAME_DATE."""
    return _load_games_fs_cached().copy()


def _teams() -> list[str]:
    others = sorted(set(load_games_fs()["TEAM_NAME"]) - set(GROUP_TEAMS))
    return list(GROUP_TEAMS) + others


TEAMS: list[str] = _teams()


def _validate(team: str, target: str, mode: str, window: int) -> None:
    if team not in TEAMS:
        raise ValueError(f"Time inválido: {team!r}.")
    if target not in TARGETS:
        raise ValueError(f"Alvo inválido: {target!r}. Opções: {TARGETS}.")
    if mode not in MODES:
        raise ValueError(f"Modo inválido: {mode!r}. Opções: {list(MODES)}.")
    if window not in WINDOWS:
        raise ValueError(f"Janela inválida: {window!r}. Opções: {WINDOWS}.")


def build_dataset(
    team: str, target: str, mode: str = "mesmo_jogo", window: int = 5
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Retorna (X_raw, y, meta). X_raw = todas as candidatas do modo (sem o alvo; sem tratamento),
    y = alvo, meta = GAME_DATE, MATCHUP, OPPONENT (mesmo índice, ordem cronológica, reset_index).
    ValueError para time/alvo/modo/janela inválidos."""
    _validate(team, target, mode, window)
    games = load_games_fs()
    games = games[games["TEAM_NAME"] == team].sort_values("GAME_DATE", kind="mergesort")
    games = games.reset_index(drop=True)

    if mode == "mesmo_jogo":
        cols = [c for c in BASE_CANDIDATES if c != target]
        X = games[cols].astype(float)
        y = games[target].astype(float)
        meta = games[["GAME_DATE", "MATCHUP", "OPPONENT"]]
    else:
        stats = [c for c in BASE_CANDIDATES if c not in _PRE_GAME_VARS]
        lagged = {
            f"{c}_M{window}": games[c].astype(float).shift(1).rolling(window).mean()
            for c in stats
        }
        X = pd.DataFrame(lagged)
        for c in _PRE_GAME_VARS:
            X[c] = games[c].astype(float)
        y = games[target].astype(float)
        meta = games[["GAME_DATE", "MATCHUP", "OPPONENT"]]
        keep = slice(window, None)
        X, y, meta = X.iloc[keep], y.iloc[keep], meta.iloc[keep]

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True).rename(target)
    meta = meta.reset_index(drop=True)
    return X, y, meta
