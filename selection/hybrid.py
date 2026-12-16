"""Projeto 3 — ranking híbrido.

STUB criado pela P1 na Etapa 0 (só para o app subir). A P3 substitui este arquivo inteiro
pela implementação real (contrato, seção 4.5).
"""

from __future__ import annotations

import pandas as pd

from selection.base import CRITERIA_COLUMNS, MethodResult

HYBRID_RULE: str = ""
HYBRID_CRITERIA: pd.DataFrame = pd.DataFrame(columns=CRITERIA_COLUMNS)


def hybrid_ranking(results: dict[str, MethodResult], methods: list[str]) -> pd.DataFrame:
    """Posição híbrida = média das posições nos métodos escolhidos (Borda)."""
    raise NotImplementedError("Ranking híbrido ainda não implementado (P3).")
