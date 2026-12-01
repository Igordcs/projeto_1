"""Formatação padronizada de números, percentuais e tabelas HTML (padrão pt-BR)."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd

from core.data import FEATURE_LABELS, FEATURE_UNIT

DECIMALS: int = 2


def _is_missing(value: Any) -> bool:
    """Retorna True se o valor escalar for None ou NaN/NA."""
    if value is None:
        return True
    try:
        result = pd.isna(value)
        return bool(result) if np.isscalar(result) else False
    except (TypeError, ValueError):
        return False


def fmt_number(x: Any, decimals: int = DECIMALS) -> str:
    """Formata número em pt-BR: floats com vírgula e `decimals` casas; inteiros sem casas; NaN/None -> '—'."""
    if _is_missing(x):
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return f"{int(x)}"
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.{decimals}f}".replace(".", ",")
    try:
        return f"{float(x):.{decimals}f}".replace(".", ",")
    except (TypeError, ValueError):
        return str(x)


def fmt_pct(x: Any, decimals: int = DECIMALS) -> str:
    """Formata proporção (0–1) como percentual em pt-BR (ex.: 0.4567 -> '45,67%'). NaN/None -> '—'."""
    if _is_missing(x):
        return "—"
    try:
        return f"{float(x) * 100:.{decimals}f}%".replace(".", ",")
    except (TypeError, ValueError):
        return str(x)


def _format_header(col: Any) -> str:
    """Traduz colunas em FEATURES para 'Rótulo (por jogo)'."""
    col_str = str(col)
    if col_str in FEATURE_LABELS:
        return f"{FEATURE_LABELS[col_str]} ({FEATURE_UNIT})"
    return col_str


def _is_numeric_col(series: pd.Series, is_pct: bool) -> bool:
    """Indica se a coluna deve ser alinhada à direita como numérica."""
    if is_pct:
        return True
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def _format_cell(val: Any, is_pct: bool, decimals: int) -> str:
    """Formata uma célula individual para exibição segura em HTML."""
    if _is_missing(val):
        return "—"
    if is_pct:
        return html.escape(fmt_pct(val, decimals=decimals))
    if isinstance(val, (bool, np.bool_)):
        return html.escape(str(bool(val)))
    if isinstance(val, (int, np.integer, float, np.floating)):
        return html.escape(fmt_number(val, decimals=decimals))
    return html.escape(str(val))


def df_to_html(
    df: pd.DataFrame,
    decimals: int = DECIMALS,
    index: bool = False,
    caption: str | None = None,
    pct_cols: list[str] | None = None,
) -> str:
    """Tabela HTML padronizada (classes 'table table-sm table-striped table-hover tabela-padrao').
    Floats com 2 casas e vírgula; ints sem casas; colunas em pct_cols como percentual.
    Colunas cujo nome está em FEATURES viram 'Rótulo (por jogo)'. Usar no Jinja com |safe."""
    pct_set = set(pct_cols or [])
    work_df = df.reset_index() if index else df.copy()

    parts: list[str] = [
        '<div class="table-responsive">',
        '<table class="table table-sm table-striped table-hover tabela-padrao">',
    ]
    if caption:
        parts.append(f"<caption>{html.escape(str(caption))}</caption>")

    numeric_flags = [
        _is_numeric_col(work_df[col], str(col) in pct_set) for col in work_df.columns
    ]

    # Cabeçalho
    parts.append("<thead><tr>")
    for col, is_num in zip(work_df.columns, numeric_flags):
        align_cls = ' class="text-end"' if is_num else ""
        parts.append(f"<th{align_cls}>{html.escape(_format_header(col))}</th>")
    parts.append("</tr></thead>")

    # Corpo
    parts.append("<tbody>")
    for _, row in work_df.iterrows():
        parts.append("<tr>")
        for col, is_num in zip(work_df.columns, numeric_flags):
            align_cls = ' class="text-end"' if is_num else ""
            formatted = _format_cell(
                row[col], is_pct=(str(col) in pct_set), decimals=decimals
            )
            parts.append(f"<td{align_cls}>{formatted}</td>")
        parts.append("</tr>")
    parts.append("</tbody>")

    parts.append("</table>")
    parts.append("</div>")
    return "".join(parts)
