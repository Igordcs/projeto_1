"""Correlação de Pearson: relação linear de cada candidata com o alvo.

Módulo independente. `rank` só recebe X já tratado e y; não lê arquivo e não chama outra técnica.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "pearson"
NAME: str = "Correlação de Pearson"
SHORT: str = "Pearson"
RANKING_RULE: str = (
    "Ordena por |r| decrescente: o Top 1 é a variável com a relação linear mais forte "
    "(positiva ou negativa). O sinal mostra a direção."
)
CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        ["Maior |r| entre as candidatas", "Top 1", "Relação linear mais forte com o alvo, seja para cima ou para baixo."],
        ["Posições 1 a 3 por |r|", "Top 3", "Três estatísticas que mais acompanham o alvo em linha reta."],
        ["Posições 4 e 5 por |r|", "Top 5", "Ainda relevantes, com relação linear menor que o Top 3."],
        ["Posições 6 a 10 por |r|", "Top 10", "Relação linear mais fraca; entram na lista longa, não na curta."],
        ["p < 0,05 e r ≥ 0,7", "Relação linear positiva forte", "Quando o alvo sobe, a variável sobe junto, e o teste rejeita o acaso."],
        ["p < 0,05 e 0,4 ≤ r < 0,7", "Positiva moderada", "Acompanham o alvo, sem ser quase uma reta."],
        ["p < 0,05 e 0,2 ≤ r < 0,4", "Positiva fraca", "Há uma reta, mas a nuvem é larga."],
        ["p ≥ 0,05", "Ausência de relação linear significativa", "O r observado cabe no acaso desta amostra."],
        ["p < 0,05 e |r| < 0,2", "Ausência de relação linear relevante", "O teste acusa diferença de zero, mas o efeito é pequeno demais para guiar a seleção."],
        ["p < 0,05 e r ≤ −0,7", "Relação linear negativa forte", "Quando a variável sobe, o alvo cai. Também pode ser Top 1, porque o ranking usa |r|."],
        ["Desvio-padrão zero", "Não calculável (variância zero)", "Não há como medir reta numa constante. O Score fica 0 e a variável vai para o fim."],
    ],
    columns=CRITERIA_COLUMNS,
)
THEORY_HTML: str = """
<p>Pearson mede o quanto duas variáveis sobem e descem juntas em linha reta. No basquete,
pergunta se jogos com mais arremessos convertidos são, de forma proporcional, jogos com mais pontos.</p>
<p>$$r=\\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2}\\sqrt{\\sum (y_i-\\bar y)^2}}$$</p>
<p>O teste da hipótese \\(H_0: r = 0\\) usa $$t = r\\sqrt{\\frac{n-2}{1-r^2}}$$ com \\(n-2\\) graus de liberdade.
r perto de 1 é reta crescente; perto de −1, reta decrescente; perto de 0, sem reta.</p>
<p><strong>Como ler.</strong> A coluna Valor é o r com sinal. O ranking ordena pelo módulo: uma defesa que
segura o placar (r negativo) pode ficar à frente de uma estatística quase independente. A classificação
só chama a relação de significativa quando p &lt; 0,05.</p>
<p><strong>Vantagens.</strong> É direto, comparável entre variáveis e mostra a direção.</p>
<p><strong>Limitações.</strong> Não vê curva, sofre com outlier e não controla as outras variáveis
(isso é o papel do p-valor da regressão múltipla). Também não distingue causa de consequência:
cestas convertidas e pontos do mesmo jogo se acompanham porque um compõe o outro.</p>
"""


def _um(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan"), float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        res = pearsonr(x, y)
    r = float(res.statistic)
    p = float(res.pvalue)
    if not np.isfinite(r):
        return float("nan"), float("nan")
    return r, p


def _classe(r: float, p: float) -> str:
    if not np.isfinite(r):
        return "Não calculável (variância zero)"
    if not np.isfinite(p) or p >= 0.05:
        return "Ausência de relação linear significativa"
    if r >= 0.7:
        return "Relação linear positiva forte"
    if r >= 0.4:
        return "Positiva moderada"
    if r >= 0.2:
        return "Positiva fraca"
    if r > -0.2:
        return "Ausência de relação linear relevante"
    if r > -0.4:
        return "Negativa fraca"
    if r > -0.7:
        return "Negativa moderada"
    return "Relação linear negativa forte"


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Correlação de Pearson de cada coluna de X com y. Todas as candidatas entram no ranking."""
    y_arr = y.to_numpy(dtype=float)
    valores: list[float] = []
    scores: list[float] = []
    classes: list[str] = []
    pvalores: list[float] = []
    significativas: list[str] = []
    zeradas: list[str] = []

    for coluna in X.columns:
        r, p = _um(X[coluna].to_numpy(dtype=float), y_arr)
        classe = _classe(r, p)
        if classe == "Não calculável (variância zero)":
            zeradas.append(str(coluna))
        valores.append(r)
        scores.append(abs(r) if np.isfinite(r) else 0.0)
        classes.append(classe)
        pvalores.append(p)
        significativas.append("Sim" if np.isfinite(p) and p < 0.05 else "Não")

    notas: list[str] = []
    if zeradas:
        notas.append(
            "Variância zero em " + ", ".join(zeradas) + ": correlação não calculável e Score 0."
        )

    ranking = make_ranking(
        X.columns,
        valores,
        scores,
        classes,
        {"p-valor": pvalores, "Significativa (p < 0,05)": significativas},
    )
    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="r de Pearson",
        score_label="|r|",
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
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"{NAME} — {args.time} — alvo {args.alvo} — {args.modo}")
    print(resultado.ranking.to_string(index=False))
    for nota in resultado.notes:
        print("Nota:", nota)
    print(CRITERIA.to_string(index=False))
