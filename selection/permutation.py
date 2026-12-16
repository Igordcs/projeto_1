"""Projeto 3 — Permutation Importance.

STUB criado pela P1 na Etapa 0 (só para o app subir). A P3 substitui este arquivo inteiro
pela implementação real, seguindo a interface da seção 4.4 do contrato.
"""

from __future__ import annotations

import pandas as pd

from selection.base import CRITERIA_COLUMNS, MethodResult

KEY: str = "permutation"
NAME: str = "Permutation Importance"
SHORT: str = "Permutation"
CRITERIA: pd.DataFrame = pd.DataFrame(columns=CRITERIA_COLUMNS)
RANKING_RULE: str = ""
THEORY_HTML: str = ""


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Recebe X já tratado (Diagnosis.X) e y; devolve o ranking de todas as candidatas."""
    raise NotImplementedError("Permutation Importance: técnica ainda não implementada (P3).")
