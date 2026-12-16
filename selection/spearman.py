"""Correlação de Spearman: associação monotônica pelos postos, mesmo sem reta.

O r de Pearson usado na coluna de diferença é calculado aqui com numpy, sem importar o módulo pearson.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "spearman"
NAME: str = "Correlação de Spearman"
SHORT: str = "Spearman"
RANKING_RULE: str = (
    "Ordena por |ρ| decrescente: o Top 1 é a variável com a associação monotônica mais forte. "
    "O sinal mostra se os postos sobem juntos ou em sentidos opostos."
)
CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        ["Maior |ρ|", "Top 1", "A ordem da variável acompanha a ordem do alvo mais de perto do que as outras."],
        ["Posições 1 a 3 por |ρ|", "Top 3", "Três relações monotônicas mais nítidas."],
        ["Posições 4 e 5 por |ρ|", "Top 5", "Ainda sobem ou descem junto com o alvo, com folga maior."],
        ["Posições 6 a 10 por |ρ|", "Top 10", "Associação monotônica mais fraca."],
        ["p < 0,05 e ρ ≥ 0,7", "Relação monotônica positiva forte", "Postos altos da variável coincidem com postos altos do alvo."],
        ["p < 0,05 e 0,4 ≤ ρ < 0,7", "Monotônica positiva moderada", "A ordem acompanha, sem ser quase perfeita."],
        ["p < 0,05 e 0,2 ≤ ρ < 0,4", "Monotônica positiva fraca", "Há uma tendência de ordem, fácil de embaralhar."],
        ["p ≥ 0,05", "Ausência de relação monotônica significativa", "A coincidência de postos cabe no acaso."],
        ["p < 0,05 e |ρ| < 0,2", "Ausência de relação monotônica relevante", "Significativa na amostra, irrelevante para escolher variável."],
        ["p < 0,05 e ρ ≤ −0,7", "Relação monotônica negativa forte", "Quem fica no topo de uma fica na base da outra."],
        ["|ρ| − |r| ≥ 0,10", "Monotônica além da reta", "A relação existe na ordem, mas Pearson a enxerga menos: curva ou outlier."],
        ["Desvio-padrão zero", "Não calculável (variância zero)", "Postos não existem numa constante. Score 0."],
    ],
    columns=CRITERIA_COLUMNS,
)
THEORY_HTML: str = """
<p>Spearman troca os valores pelos postos e então faz o Pearson desses postos. Serve quando a relação
é só “quanto maior, maior”, sem ser uma reta: por exemplo, minutos de prorrogação e pontos, que sobem
juntos mas não na mesma proporção o tempo todo.</p>
<p>Sem empates, $$\\rho = 1-\\frac{6\\sum d_i^2}{n(n^2-1)}$$ em que \\(d_i\\) é a diferença dos postos
da observação i. No caso geral, \\(\\rho\\) é o r de Pearson calculado sobre os postos.</p>
<p><strong>Como ler.</strong> Valor é ρ. Se |ρ| supera |r| em 0,10 ou mais, a nota avisa: a relação
é monotônica sem ser linear, ou um jogo atípico puxou a reta.</p>
<p><strong>Vantagens.</strong> Resiste melhor a outlier e a curva crescente do que Pearson.</p>
<p><strong>Limitações.</strong> Também não controla as demais variáveis e perde informação de escala:
10 pontos a mais valem o mesmo que 1, se a ordem não muda.</p>
"""


def _pearson_local(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = float(np.corrcoef(x, y)[0, 1])
    return r if np.isfinite(r) else float("nan")


def _um(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan"), float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        res = spearmanr(x, y)
    rho = float(res.statistic)
    p = float(res.pvalue)
    if not np.isfinite(rho):
        return float("nan"), float("nan")
    return rho, p


def _classe(rho: float, p: float) -> str:
    if not np.isfinite(rho):
        return "Não calculável (variância zero)"
    if not np.isfinite(p) or p >= 0.05:
        return "Ausência de relação monotônica significativa"
    if rho >= 0.7:
        return "Relação monotônica positiva forte"
    if rho >= 0.4:
        return "Monotônica positiva moderada"
    if rho >= 0.2:
        return "Monotônica positiva fraca"
    if rho > -0.2:
        return "Ausência de relação monotônica relevante"
    if rho > -0.4:
        return "Monotônica negativa fraca"
    if rho > -0.7:
        return "Monotônica negativa moderada"
    return "Relação monotônica negativa forte"


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Correlação de Spearman de cada coluna de X com y."""
    y_arr = y.to_numpy(dtype=float)
    valores: list[float] = []
    scores: list[float] = []
    classes: list[str] = []
    pvalores: list[float] = []
    significativas: list[str] = []
    diferencas: list[float] = []
    zeradas: list[str] = []
    curvas: list[str] = []

    for coluna in X.columns:
        x = X[coluna].to_numpy(dtype=float)
        rho, p = _um(x, y_arr)
        r = _pearson_local(x, y_arr)
        diff = abs(rho) - abs(r) if np.isfinite(rho) and np.isfinite(r) else float("nan")
        classe = _classe(rho, p)
        if classe == "Não calculável (variância zero)":
            zeradas.append(str(coluna))
        if np.isfinite(diff) and diff >= 0.10:
            curvas.append(str(coluna))
        valores.append(rho)
        scores.append(abs(rho) if np.isfinite(rho) else 0.0)
        classes.append(classe)
        pvalores.append(p)
        significativas.append("Sim" if np.isfinite(p) and p < 0.05 else "Não")
        diferencas.append(diff)

    notas: list[str] = []
    if zeradas:
        notas.append("Variância zero em " + ", ".join(zeradas) + ": Spearman não calculável e Score 0.")
    if curvas:
        notas.append(
            "relação monotônica não linear ou influência de outliers em "
            + ", ".join(curvas)
            + " (|ρ| − |r| ≥ 0,10)."
        )

    ranking = make_ranking(
        X.columns,
        valores,
        scores,
        classes,
        {
            "p-valor": pvalores,
            "Significativa (p < 0,05)": significativas,
            "Diferença |ρ| − |r|": diferencas,
        },
    )
    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="ρ de Spearman",
        score_label="|ρ|",
        notes=notas,
        extra={},
    )


if __name__ == "__main__":
    import argparse

    from core.fs_preprocess import diagnose

    parser = argparse.ArgumentParser(description=NAME)
    parser.add_argument("--time", default="Boston Celtics")
    parser.add_argument("--alvo", default="PTS")
    parser.add_argument("--modo", default="mesmo_jogo")
    parser.add_argument("--janela", type=int, default=5)
    parser.add_argument("--tratamento", type=int, default=1)
    args = parser.parse_args()
    diag = diagnose(args.time, args.alvo, args.modo, args.janela, bool(args.tratamento))
    resultado = rank(diag.X, diag.y)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 180)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"{NAME} — {args.time} — alvo {args.alvo} — {args.modo}")
    print(resultado.ranking.to_string(index=False))
    for nota in resultado.notes:
        print("Nota:", nota)
    print(CRITERIA.to_string(index=False))
