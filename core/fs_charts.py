"""Projeto 3 — gráficos da seleção de variáveis.

STUB criado pela P1 na Etapa 0 (só para o app subir). A P2 substitui este arquivo inteiro
pela implementação real (contrato, seção 4.6). Todas as funções devolvem `str` (div HTML do Plotly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_MSG = "Gráfico ainda não implementado (P2)."


def ranking_bar(ranking: pd.DataFrame, k: int, method_name: str, value_label: str, context: str = "") -> str:
    raise NotImplementedError(_MSG)


def correlation_heatmap(X: pd.DataFrame, y: pd.Series, method: str = "pearson", context: str = "") -> str:
    raise NotImplementedError(_MSG)


def scatter_target(X: pd.DataFrame, y: pd.Series, var: str, meta: pd.DataFrame | None = None) -> str:
    raise NotImplementedError(_MSG)


def pvalue_chart(ranking: pd.DataFrame, k: int) -> str:
    raise NotImplementedError(_MSG)


def vif_chart(ranking: pd.DataFrame) -> str:
    raise NotImplementedError(_MSG)


def lasso_path_chart(path: pd.DataFrame, alpha: float) -> str:
    raise NotImplementedError(_MSG)


def importance_chart(ranking: pd.DataFrame, k: int, method_name: str, error_col: str | None = None) -> str:
    raise NotImplementedError(_MSG)


def hybrid_heatmap(hybrid: pd.DataFrame, k: int) -> str:
    raise NotImplementedError(_MSG)


def hybrid_bar(hybrid: pd.DataFrame, k: int) -> str:
    raise NotImplementedError(_MSG)


def stability_heatmap(stab: pd.DataFrame) -> str:
    raise NotImplementedError(_MSG)


def evaluation_chart(ev: pd.DataFrame) -> str:
    raise NotImplementedError(_MSG)


def distribution_chart(X: pd.DataFrame, var: str) -> str:
    raise NotImplementedError(_MSG)


def team_comparison_chart(hybrid_a: pd.DataFrame, hybrid_b: pd.DataFrame, team_a: str, team_b: str, k: int) -> str:
    raise NotImplementedError(_MSG)
