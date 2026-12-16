"""Projeto 3 — formatação padronizada: 3 casas decimais, vírgula decimal e p-valores.

O `core/formatting.py` do Projeto 2 continua com 2 casas e não é alterado; aqui só reaproveitamos
o `fmt_number` dele e as mesmas classes CSS de tabela.
"""

from __future__ import annotations

import html
from typing import Any, Iterable

import numpy as np
import pandas as pd

from core.formatting import _is_missing
from core.formatting import fmt_number as _fmt_number_p2
from core.fs_data import var_label

DECIMALS: int = 3

DEFAULT_INT_COLS: frozenset[str] = frozenset({
    "Posição", "Posição híbrida", "Vezes no Top 3", "Vezes no Top 5", "Vezes no Top 10",
    "Outliers (IQR)", "Ausentes", "Nº de variáveis", "Eliminada na rodada", "Jogos",
    "Observações", "Candidatas",
})
DEFAULT_PVALUE_COLS: frozenset[str] = frozenset({"p-valor"})


def fmt_number(x: Any, decimals: int = DECIMALS) -> str:
    """0.8714 -> '0,871'; inteiros sem casas; NaN/None -> '—'; infinito -> '∞'."""
    if not _is_missing(x) and isinstance(x, (float, np.floating)) and np.isinf(x):
        return "∞" if x > 0 else "−∞"
    return _fmt_number_p2(x, decimals=decimals)


def fmt_pvalue(p: Any) -> str:
    """p < 0,001 -> '< 0,001'; senão 3 casas ('0,034'); NaN/None -> '—'."""
    if _is_missing(p):
        return "—"
    try:
        value = float(p)
    except (TypeError, ValueError):
        return str(p)
    if value < 0.001:
        return "< 0,001"
    return fmt_number(value, DECIMALS)


def _fmt_int(x: Any) -> str:
    if _is_missing(x):
        return "—"
    try:
        return f"{int(round(float(x)))}"
    except (TypeError, ValueError):
        return str(x)


def _with_names(df: pd.DataFrame) -> pd.DataFrame:
    """Se houver 'Variável' (código) e não houver 'Nome', acrescenta 'Nome' logo depois."""
    if "Variável" not in df.columns or "Nome" in df.columns:
        return df
    out = df.copy()
    position = list(out.columns).index("Variável") + 1
    out.insert(position, "Nome", out["Variável"].map(lambda v: var_label(v) if isinstance(v, str) else v))
    return out


def _is_numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def df_to_html(
    df: pd.DataFrame,
    decimals: int = DECIMALS,
    index: bool = False,
    caption: str | None = None,
    int_cols: Iterable[str] | None = None,
    pvalue_cols: Iterable[str] | None = None,
) -> str:
    """Tabela HTML padronizada do Projeto 3 (mesmas classes do Projeto 2:
    'table table-sm table-striped table-hover tabela-padrao', dentro de '.table-responsive').
    Floats com 3 casas e vírgula; colunas inteiras sem casas; p-valores com fmt_pvalue; NaN -> '—'.
    Usar no Jinja com |safe."""
    ints = set(DEFAULT_INT_COLS) | set(int_cols or [])
    pvals = set(DEFAULT_PVALUE_COLS) | set(pvalue_cols or [])
    work = df.reset_index() if index else df.copy()
    work = _with_names(work)

    parts = [
        '<div class="table-responsive">',
        '<table class="table table-sm table-striped table-hover tabela-padrao">',
    ]
    if caption:
        parts.append(f"<caption>{html.escape(str(caption))}</caption>")

    cols = list(work.columns)
    numeric = [_is_numeric(work[c]) or str(c) in ints or str(c) in pvals for c in cols]

    parts.append("<thead><tr>")
    for col, is_num in zip(cols, numeric):
        cls = ' class="text-end"' if is_num else ""
        parts.append(f"<th{cls}>{html.escape(str(col))}</th>")
    parts.append("</tr></thead><tbody>")

    for _, row in work.iterrows():
        parts.append("<tr>")
        for col, is_num in zip(cols, numeric):
            val = row[col]
            if str(col) in pvals:
                text = fmt_pvalue(val)
            elif str(col) in ints:
                text = _fmt_int(val)
            elif isinstance(val, (bool, np.bool_)):
                text = "Sim" if val else "Não"
            elif isinstance(val, (int, np.integer, float, np.floating)):
                text = fmt_number(val, decimals)
            elif _is_missing(val):
                text = "—"
            else:
                text = str(val)
            cls = ' class="text-end"' if is_num else ""
            parts.append(f"<td{cls}>{html.escape(text)}</td>")
        parts.append("</tr>")

    parts.append("</tbody></table></div>")
    return "".join(parts)
