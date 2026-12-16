"""Projeto 3 — diagnóstico de qualidade das candidatas e tratamento antes da seleção de variáveis.

Ordem fixa do tratamento (contrato, seção 2, item 5):
1. vazamento (LEAKAGE_RULES, só no modo "mesmo_jogo");
2. redundância exata (REB = OREB + DREB);
3. baixa variabilidade (valor mais frequente em > 90% das linhas);
4. quase duplicadas (|r de Pearson| >= 0,90 entre candidatas: sai a de menor |r| com o alvo).
Outliers, assimetria e escalas são apenas diagnosticados (não alteram X).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from core.fs_data import (
    LEAKAGE_REASONS,
    LEAKAGE_RULES,
    base_code,
    build_dataset,
)
from core.fs_formatting import fmt_number

LOW_VARIABILITY_THRESHOLD: float = 0.90   # fração do valor mais frequente
NEAR_DUPLICATE_THRESHOLD: float = 0.90    # |r| entre duas candidatas
IRRELEVANT_THRESHOLD: float = 0.20        # |r| e |rho| com o alvo
STRONG_SKEW: float = 1.0

REMOVED_COLUMNS = ["Variável", "Problema", "Regra/critério", "Valor observado", "Tratamento"]
QUALITY_COLUMNS = [
    "Variável", "Média", "Desvio-padrão", "CV", "Assimetria", "Outliers (IQR)",
    "% valor mais frequente", "Ausentes", "|r| com o alvo",
]
CHECK_COLUMNS = ["Problema", "Como foi verificado", "Resultado", "Tratamento"]
TREATMENT_OFF = "Tratamento desligado pelo usuário: variável mantida entre as candidatas."


@dataclass
class Diagnosis:
    """Resultado do diagnóstico. Os DataFrames são compartilhados pelo cache: não modifique-os."""

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    removed: pd.DataFrame
    quality: pd.DataFrame
    checks: pd.DataFrame
    params: dict = field(default_factory=dict)


def _abs_corr(a: pd.Series, b: pd.Series) -> float:
    if a.std(ddof=0) == 0 or b.std(ddof=0) == 0:
        return float("nan")
    return float(abs(np.corrcoef(a.to_numpy(float), b.to_numpy(float))[0, 1]))


def _abs_spearman(a: pd.Series, b: pd.Series) -> float:
    if a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(abs(stats.spearmanr(a, b).statistic))


def _iqr_outliers(s: pd.Series) -> int:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def _top_share(s: pd.Series) -> float:
    return float(s.value_counts(normalize=True, dropna=False).iloc[0])


def _quality_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        s = X[col]
        mean, std = float(s.mean()), float(s.std(ddof=1))
        rows.append({
            "Variável": col,
            "Média": mean,
            "Desvio-padrão": std,
            "CV": std / abs(mean) if mean != 0 else float("nan"),
            "Assimetria": float(stats.skew(s, bias=False)) if s.nunique() > 1 else float("nan"),
            "Outliers (IQR)": _iqr_outliers(s),
            "% valor mais frequente": 100 * _top_share(s),
            "Ausentes": int(s.isna().sum()),
            "|r| com o alvo": _abs_corr(s, y),
        })
    return pd.DataFrame(rows, columns=QUALITY_COLUMNS)


def _fmt_list(items: list[str]) -> str:
    return ", ".join(items) if items else "nenhuma"


def _detect(
    X: pd.DataFrame, y: pd.Series, target: str, mode: str
) -> tuple[list[dict], dict[str, list[str]]]:
    """Aplica as 4 regras em sequência sobre uma cópia de X e devolve (remoções, nomes por regra)."""
    remaining = list(X.columns)
    removed: list[dict] = []
    by_rule: dict[str, list[str]] = {"leakage": [], "exact": [], "lowvar": [], "neardup": []}

    # 1. Vazamento — só no modo explicativo (no preditivo tudo é passado).
    if mode == "mesmo_jogo":
        for var in LEAKAGE_RULES.get(target, []):
            if var in remaining:
                remaining.remove(var)
                by_rule["leakage"].append(var)
                removed.append({
                    "Variável": var,
                    "Problema": "Vazamento de dados (data leakage)",
                    "Regra/critério": LEAKAGE_REASONS.get((target, var), "Componente do alvo por definição"),
                    "Valor observado": f"|r| com o alvo = {fmt_number(_abs_corr(X[var], y))}",
                    "Tratamento": "Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo.",
                })

    # 2. Redundância exata: REB = OREB + DREB (também vale para as médias móveis).
    by_base = {base_code(c): c for c in remaining}
    if all(b in by_base for b in ("REB", "OREB", "DREB")):
        reb, oreb, dreb = by_base["REB"], by_base["OREB"], by_base["DREB"]
        max_err = float((X[reb] - X[oreb] - X[dreb]).abs().max())
        for var in (oreb, dreb):
            remaining.remove(var)
            by_rule["exact"].append(var)
            removed.append({
                "Variável": var,
                "Problema": "Redundância exata (colinearidade perfeita)",
                "Regra/critério": f"{reb} = {oreb} + {dreb}",
                "Valor observado": f"maior diferença |{reb} − ({oreb} + {dreb})| = {fmt_number(max_err)}",
                "Tratamento": f"Removida; mantida {reb}, que resume as duas parcelas.",
            })

    # 3. Baixa variabilidade.
    for var in list(remaining):
        share = _top_share(X[var])
        if share > LOW_VARIABILITY_THRESHOLD:
            mode_value = float(X[var].value_counts().index[0])
            mode_value = int(mode_value) if mode_value.is_integer() else mode_value
            remaining.remove(var)
            by_rule["lowvar"].append(var)
            removed.append({
                "Variável": var,
                "Problema": "Baixa variabilidade",
                "Regra/critério": "Valor mais frequente em mais de 90% das linhas",
                "Valor observado": f"{var} = {fmt_number(mode_value)} em {fmt_number(100 * share, 1)}% dos jogos",
                "Tratamento": "Removida: quase constante, não ajuda a distinguir jogos.",
            })

    # 4. Quase duplicadas: pares com |r| >= 0,90, do mais forte para o mais fraco.
    pairs = []
    for i, a in enumerate(remaining):
        for b in remaining[i + 1:]:
            r = _abs_corr(X[a], X[b])
            if not np.isnan(r) and r >= NEAR_DUPLICATE_THRESHOLD:
                pairs.append((r, a, b))
    for r, a, b in sorted(pairs, key=lambda t: (-t[0], t[1], t[2])):
        if a not in remaining or b not in remaining:
            continue
        ra, rb = _abs_corr(X[a], y), _abs_corr(X[b], y)
        ra, rb = (0.0 if np.isnan(ra) else ra), (0.0 if np.isnan(rb) else rb)
        drop, keep = (b, a) if (ra > rb or (ra == rb and a < b)) else (a, b)
        remaining.remove(drop)
        by_rule["neardup"].append(drop)
        removed.append({
            "Variável": drop,
            "Problema": "Redundância (variáveis quase duplicadas)",
            "Regra/critério": "|r de Pearson| ≥ 0,90 entre duas candidatas",
            "Valor observado": f"|r({a}, {b})| = {fmt_number(r)}",
            "Tratamento": f"Removida; mantida {keep}, que tem maior |r| com o alvo "
                          f"({fmt_number(max(ra, rb))} contra {fmt_number(min(ra, rb))}).",
        })

    return removed, by_rule


def _checks(
    X_raw: pd.DataFrame, y: pd.Series, quality: pd.DataFrame, by_rule: dict[str, list[str]],
    team: str, target: str, mode: str, window: int, treat: bool, n_dropped: int,
) -> pd.DataFrame:
    def treatment(text: str) -> str:
        return text if treat else TREATMENT_OFF

    q = quality.set_index("Variável")

    leak = by_rule["leakage"]
    if mode == "mesmo_jogo":
        leak_how = "Regras de identidade matemática entre o alvo e as candidatas (LEAKAGE_RULES)."
        leak_res = (f"{len(leak)} candidata(s) compõem o alvo por definição: {_fmt_list(leak)}."
                    if leak else f"Nenhuma candidata compõe {target} por definição.")
    else:
        leak_how = ("Modo preditivo: cada candidata é a média dos jogos anteriores "
                    "(shift(1) antes do rolling), então nenhuma usa o jogo que está sendo previsto.")
        leak_res = "Sem vazamento: só informação disponível antes do jogo (médias passadas, HOME, REST_DAYS)."

    redund = by_rule["exact"] + by_rule["neardup"]
    outl = q["Outliers (IQR)"]
    outl_vars = outl[outl > 0]
    skew = q["Assimetria"].abs()
    strong_skew = skew[skew > STRONG_SKEW].index.tolist()
    sd = q["Desvio-padrão"]
    sd_pos = sd[sd > 0]
    irrelevant = [
        c for c in X_raw.columns
        if (np.nan_to_num(_abs_corr(X_raw[c], y)) < IRRELEVANT_THRESHOLD
            and np.nan_to_num(_abs_spearman(X_raw[c], y)) < IRRELEVANT_THRESHOLD)
    ]
    missing_note = (f"0 valores ausentes no CSV. REST_DAYS do 1º jogo da temporada é imputado como 4. "
                    f"Modo preditivo: {n_dropped} primeiras linhas descartadas (sem {window} jogos anteriores)."
                    if mode == "proximo_jogo" else
                    "0 valores ausentes no CSV. REST_DAYS do 1º jogo da temporada é imputado como 4 (teto da variável).")
    total_missing = int(X_raw.isna().sum().sum() + y.isna().sum())

    rows = [
        {"Problema": "Data leakage (vazamento de dados)", "Como foi verificado": leak_how,
         "Resultado": leak_res,
         "Tratamento": treatment("Removidas antes da seleção." if leak else "Nada a remover.")},
        {"Problema": "Redundância de variáveis",
         "Como foi verificado": "Identidade REB = OREB + DREB e pares de candidatas com |r| ≥ 0,90.",
         "Resultado": f"{len(redund)} redundante(s): {_fmt_list(redund)}.",
         "Tratamento": treatment("Removidas; de cada par fica a de maior |r| com o alvo." if redund else "Nada a remover.")},
        {"Problema": "Variáveis com baixa variabilidade",
         "Como foi verificado": "Fração do valor mais frequente (> 90% = quase constante).",
         "Resultado": f"{len(by_rule['lowvar'])} com baixa variabilidade: {_fmt_list(by_rule['lowvar'])}.",
         "Tratamento": treatment("Removidas." if by_rule["lowvar"] else "Nada a remover.")},
        {"Problema": "Outliers",
         "Como foi verificado": "Regra de Tukey: valores fora de [Q1 − 1,5·IQR; Q3 + 1,5·IQR] em cada candidata.",
         "Resultado": (f"{int(outl.sum())} valores atípicos em {len(outl_vars)} candidata(s); maior: "
                       f"{outl.idxmax()} ({int(outl.max())})." if len(outl_vars) else "Nenhum valor atípico."),
         "Tratamento": "Mantidos (são jogos reais); métodos robustos (Spearman, MI, Random Forest) são comparados aos lineares."},
        {"Problema": "Dados ausentes", "Como foi verificado": "Contagem de valores ausentes em X e no alvo.",
         "Resultado": f"{total_missing} ausente(s) após a construção do dataset. {missing_note}",
         "Tratamento": "Nenhuma imputação adicional necessária."},
        {"Problema": "Distribuições assimétricas",
         "Como foi verificado": "Coeficiente de assimetria amostral (|g1| > 1 = forte; 0,5 a 1 = moderada).",
         "Resultado": f"{len(strong_skew)} com assimetria forte: {_fmt_list(strong_skew)}.",
         "Tratamento": "Não transformadas; Spearman, MI e Random Forest não exigem normalidade."},
        {"Problema": "Variáveis com escalas diferentes",
         "Como foi verificado": "Comparação dos desvios-padrão das candidatas.",
         "Resultado": (f"Desvio-padrão de {fmt_number(float(sd_pos.min()))} ({sd_pos.idxmin()}) a "
                       f"{fmt_number(float(sd_pos.max()))} ({sd_pos.idxmax()}): razão de "
                       f"{fmt_number(float(sd_pos.max() / sd_pos.min()), 1)} vezes." if len(sd_pos) else "—"),
         "Tratamento": "StandardScaler (z-score) dentro de LASSO, p-value (OLS) e VIF; correlações e árvores não dependem de escala."},
        {"Problema": "Variáveis irrelevantes",
         "Como foi verificado": "|r de Pearson| e |ρ de Spearman| com o alvo menores que 0,2.",
         "Resultado": f"{len(irrelevant)} sem relação linear nem monotônica relevante: {_fmt_list(irrelevant)}.",
         "Tratamento": "Mantidas como candidatas: MI e Random Forest podem achar relação não linear; os rankings decidem."},
        {"Problema": "Viés de seleção", "Como foi verificado": "Escopo da amostra analisada.",
         "Resultado": f"{len(y)} jogos de {team} na temporada regular 2025-26 (sem playoffs, sem outras temporadas).",
         "Tratamento": "Conclusões valem para este time e temporada; a comparação entre times mostra o quanto mudam."},
    ]
    return pd.DataFrame(rows, columns=CHECK_COLUMNS)


@lru_cache(maxsize=256)
def _diagnose_cached(team: str, target: str, mode: str, window: int, treat: bool) -> Diagnosis:
    X_raw, y, meta = build_dataset(team, target, mode, window)
    quality = _quality_table(X_raw, y)
    removed_rows, by_rule = _detect(X_raw, y, target, mode)
    n_dropped = window if mode == "proximo_jogo" else 0

    if treat:
        removed = pd.DataFrame(removed_rows, columns=REMOVED_COLUMNS)
        X = X_raw.drop(columns=removed["Variável"].tolist())
    else:
        removed = pd.DataFrame(columns=REMOVED_COLUMNS)
        X = X_raw.copy()

    checks = _checks(X_raw, y, quality, by_rule, team, target, mode, window, treat, n_dropped)
    params = {
        "team": team, "target": target, "mode": mode, "window": window, "treat": treat,
        "n_obs": int(len(y)), "n_candidatas_antes": int(X_raw.shape[1]),
        "n_candidatas_depois": int(X.shape[1]),
    }
    return Diagnosis(X=X, y=y, meta=meta, removed=removed, quality=quality, checks=checks, params=params)


def diagnose(
    team: str, target: str, mode: str = "mesmo_jogo", window: int = 5, treat: bool = True
) -> Diagnosis:
    """Aplica a seção 2, item 5, na ordem. Cacheado. Determinístico."""
    return _diagnose_cached(team, target, mode, int(window), bool(treat))
