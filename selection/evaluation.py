"""Projeto 3 — estabilidade das variáveis e validação dos subconjuntos (overfitting).

STUB criado pela P1 na Etapa 0 (só para o app subir). A P3 substitui este arquivo inteiro
pela implementação real (contrato, seção 4.5).
"""

from __future__ import annotations

import pandas as pd


def stability(team, target, mode, window, treat, methods: list[str], n_boot: int = 20, k: int = 5) -> pd.DataFrame:
    """Bootstrap em blocos: % das reamostragens em que cada variável fica no Top k de cada método."""
    raise NotImplementedError("Estabilidade ainda não implementada (P3).")


def evaluate_subsets(team, target, mode, window, treat, hybrid: pd.DataFrame) -> pd.DataFrame:
    """Compara Top 3, Top 5, Top 10 e todas as candidatas com TimeSeriesSplit(5)."""
    raise NotImplementedError("Avaliação dos subconjuntos ainda não implementada (P3).")
