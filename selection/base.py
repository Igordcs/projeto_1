"""Projeto 3 — interface comum das técnicas de seleção de variáveis.

Todo módulo `selection/<chave>.py` devolve um `MethodResult` cujo ranking é montado por `make_ranking`,
para que tabelas, gráficos e o ranking híbrido funcionem igual para as 8 técnicas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from core.fs_data import var_label

RANKING_COLUMNS: list[str] = ["Posição", "Variável", "Nome", "Valor", "Score", "Classificação", "Top"]
CRITERIA_COLUMNS: list[str] = ["Condição", "Classificação", "Significado para a seleção"]


@dataclass
class MethodResult:
    method: str                 # chave do método (ex. "pearson")
    ranking: pd.DataFrame       # TODAS as candidatas; colunas RANKING_COLUMNS + extras do método
    value_label: str            # rótulo da coluna 'Valor' (ex. "r de Pearson")
    score_label: str            # rótulo do 'Score' (ex. "|r|")
    notes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def top_label(position: int) -> str:
    """1–3 -> 'Top 3'; 4–5 -> 'Top 5'; 6–10 -> 'Top 10'; depois -> '—'."""
    if position <= 3:
        return "Top 3"
    if position <= 5:
        return "Top 5"
    if position <= 10:
        return "Top 10"
    return "—"


def make_ranking(
    variables: Iterable[str],
    values: Iterable[Any],
    scores: Iterable[Any],
    classes: Iterable[str],
    extra_cols: dict[str, Iterable[Any]] | None = None,
) -> pd.DataFrame:
    """Ordena por Score decrescente (MAIOR = MELHOR; empate: código da variável em ordem alfabética;
    Score NaN vai para o fim), numera 'Posição' a partir de 1 e preenche 'Nome' e 'Top'.
    Colunas: RANKING_COLUMNS e, depois, as de extra_cols na ordem recebida."""
    df = pd.DataFrame({
        "Variável": list(variables),
        "Valor": list(values),
        "Score": pd.to_numeric(pd.Series(list(scores)), errors="coerce").to_numpy(dtype=float),
        "Classificação": list(classes),
    })
    extras = list((extra_cols or {}).keys())
    for name, col in (extra_cols or {}).items():
        df[name] = list(col)
    if df["Variável"].duplicated().any():
        raise ValueError("make_ranking: variáveis repetidas.")

    df["_key"] = df["Score"].fillna(-np.inf)
    df = df.sort_values(["_key", "Variável"], ascending=[False, True], kind="mergesort")
    df = df.drop(columns="_key").reset_index(drop=True)
    df["Posição"] = np.arange(1, len(df) + 1)
    df["Nome"] = df["Variável"].map(var_label)
    df["Top"] = df["Posição"].map(top_label)
    return df[RANKING_COLUMNS + extras]


def top_k(result: MethodResult, k: int) -> pd.DataFrame:
    """Primeiras k linhas do ranking (todas, se houver menos de k candidatas)."""
    return result.ranking.head(int(k)).reset_index(drop=True)
