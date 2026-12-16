"""Ranking híbrido de seleção de variáveis por agregação de posições (método de Borda).

Combina os rankings individuais dos métodos escolhidos pelo usuário sem depender da escala
numérica de cada métrica.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from core.fs_data import var_label
from selection import METHOD_KEYS, get_module
from selection.base import CRITERIA_COLUMNS, MethodResult

HYBRID_RULE: str = (
    "O ranking híbrido combina os métodos escolhidos usando a média das posições (método de Borda), "
    "e não a média dos scores brutos, porque cada técnica opera em uma escala incompatível "
    "(correlação em [-1, 1], p-valor em [0, 1], MI em nats, importância MDI com soma 1, "
    "queda de R² na permutação e coeficientes padronizados no LASSO). "
    "A ordenação prioriza a menor posição média; em caso de empate, vence quem aparece mais vezes "
    "no Top 5 e, persistindo o empate, quem ocupa a menor posição no primeiro método escolhido. "
    "Atenção: o VIF mede redundância/multicolinearidade entre candidatas, e não relevância preditiva "
    "em relação ao alvo; ele pode entrar no híbrido, mas exige cuidado na interpretação."
)

HYBRID_CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        [
            "Menor posição média entre os métodos escolhidos",
            "Top 1",
            "Variável mais consensual no topo entre as técnicas combinadas.",
        ],
        [
            "Posições híbridas 1 a 3",
            "Top 3",
            "Núcleo mínimo de maior consenso entre os métodos selecionados.",
        ],
        [
            "Posições híbridas 4 e 5",
            "Top 5",
            "Completam o conjunto curto equilibrado entre relevância e parcimônia.",
        ],
        [
            "Posições híbridas 6 a 10",
            "Top 10",
            "Candidatas com apoio parcial que compõem o conjunto ampliado.",
        ],
        [
            "Presente no Top 5 em ≥ 75% dos métodos escolhidos",
            "Alta",
            "Forte convergência entre abordagens distintas; candidata prioritária.",
        ],
        [
            "Presente no Top 5 em 40% a < 75% dos métodos escolhidos",
            "Média",
            "Consenso intermediário; relevante em parte das famílias de métodos.",
        ],
        [
            "Presente no Top 5 em < 40% dos métodos escolhidos",
            "Baixa",
            "Pouco consenso entre os métodos; tendência a dependência específica de uma técnica.",
        ],
    ],
    columns=CRITERIA_COLUMNS,
)


def _method_header(key: str) -> str:
    if key in METHOD_KEYS:
        try:
            return str(get_module(key).SHORT)
        except Exception:
            return str(key)
    return str(key)


def _consistency(top5_count: int, n_methods: int) -> str:
    frac = top5_count / n_methods if n_methods > 0 else 0.0
    if frac >= 0.75:
        return "Alta"
    if frac >= 0.40:
        return "Média"
    return "Baixa"


def hybrid_ranking(results: dict[str, MethodResult], methods: list[str]) -> pd.DataFrame:
    """Agrega os rankings dos métodos escolhidos pela média das posições (método de Borda).

    Colunas: 'Posição híbrida', 'Variável', 'Nome', uma coluna por método escolhido
    (cabeçalho = SHORT, valor = posição), 'Posição média', 'Vezes no Top 3',
    'Vezes no Top 5', 'Vezes no Top 10', 'Consistência' ("Alta" | "Média" | "Baixa").
    """
    ordered_unique = list(dict.fromkeys(methods))
    available: list[str] = []
    missing: list[str] = []
    for key in ordered_unique:
        if key in results and results[key] is not None and not results[key].ranking.empty:
            available.append(key)
        else:
            missing.append(key)

    if missing:
        warnings.warn(
            "Métodos indisponíveis ignorados no ranking híbrido: " + ", ".join(missing),
            RuntimeWarning,
            stacklevel=2,
        )

    if len(available) < 2:
        raise ValueError(
            "O ranking híbrido exige pelo menos 2 métodos disponíveis "
            f"(recebidos válidos: {available})."
        )

    # Coleta todas as variáveis candidatas presentes nos rankings escolhidos
    all_vars: list[str] = []
    seen: set[str] = set()
    pos_maps: dict[str, dict[str, int]] = {}
    for key in available:
        rk = results[key].ranking
        mapping: dict[str, int] = {}
        for _, row in rk.iterrows():
            var = str(row["Variável"])
            mapping[var] = int(row["Posição"])
            if var not in seen:
                seen.add(var)
                all_vars.append(var)
        pos_maps[key] = mapping

    n_vars = len(all_vars)
    n_methods = len(available)

    # Cabeçalhos das colunas de método (garantindo unicidade)
    headers: list[str] = []
    used_headers: set[str] = set()
    for key in available:
        h = _method_header(key)
        if h in used_headers:
            h = f"{h} ({key})"
        used_headers.add(h)
        headers.append(h)

    first_header = headers[0]
    rows: list[dict] = []
    for var in all_vars:
        positions = [pos_maps[key].get(var, n_vars) for key in available]
        top3 = sum(1 for p in positions if p <= 3)
        top5 = sum(1 for p in positions if p <= 5)
        top10 = sum(1 for p in positions if p <= 10)
        mean_pos = float(np.mean(positions))

        row_dict: dict = {
            "Variável": var,
            "Nome": var_label(var),
        }
        for h, p in zip(headers, positions):
            row_dict[h] = int(p)
        row_dict["Posição média"] = mean_pos
        row_dict["Vezes no Top 3"] = int(top3)
        row_dict["Vezes no Top 5"] = int(top5)
        row_dict["Vezes no Top 10"] = int(top10)
        row_dict["Consistência"] = _consistency(top5, n_methods)
        rows.append(row_dict)

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["Posição média", "Vezes no Top 5", first_header, "Variável"],
        ascending=[True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    df.insert(0, "Posição híbrida", np.arange(1, len(df) + 1, dtype=int))

    ordered_cols = (
        ["Posição híbrida", "Variável", "Nome"]
        + headers
        + ["Posição média", "Vezes no Top 3", "Vezes no Top 5", "Vezes no Top 10", "Consistência"]
    )
    return df[ordered_cols]
