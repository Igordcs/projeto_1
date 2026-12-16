"""p-valor de cada candidata na regressão múltipla, já na presença das demais.

OLS sobre X padronizado. Matriz singular (tratamento desligado, por exemplo REB + OREB + DREB)
não derruba o módulo: devolve o ranking com um aviso.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from statsmodels.tools import add_constant

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "pvalue"
NAME: str = "Teste de significância (p-valor)"
SHORT: str = "p-valor"
RANKING_RULE: str = (
    "Ordena por −log10(p) decrescente na regressão múltipla padronizada: o Top 1 é a variável "
    "cujo coeficiente menos se explica pelo acaso quando as outras candidatas já estão no modelo."
)
CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        ["Menor p-valor na regressão múltipla", "Top 1", "Maior evidência de contribuição além das outras variáveis."],
        ["Posições 1 a 3 por −log10(p)", "Top 3", "Três contribuições mais difíceis de atribuir ao acaso."],
        ["Posições 4 e 5", "Top 5", "Ainda contribuem, com evidência menor."],
        ["Posições 6 a 10", "Top 10", "Entram na lista longa; o p-valor já é menos decisivo."],
        ["p < 0,001", "Altamente significativa", "A contribuição conjunta resiste a um critério bem mais duro que 5%."],
        ["0,001 ≤ p < 0,01", "Muito significativa", "Forte, abaixo de 1%."],
        ["0,01 ≤ p < 0,05", "Significativa", "O critério clássico de 5% rejeita β = 0."],
        ["0,05 ≤ p < 0,10", "Marginalmente significativa", "Não passa de 5%. Só um indício."],
        ["p ≥ 0,10", "Não significativa", "Com as outras variáveis no modelo, esta não acrescenta evidência."],
        ["Matriz singular ou variância zero", "Não calculável (matriz singular)", "Não há um coeficiente único. O aviso explica; o módulo não quebra."],
    ],
    columns=CRITERIA_COLUMNS,
)
THEORY_HTML: str = """
<p>Aqui o p-valor não é o da correlação simples. É o teste de cada coeficiente numa regressão
com todas as candidatas ao mesmo tempo, depois de padronizar X. Pergunta: esta estatística ainda
ajuda a explicar o alvo quando as outras já estão na conta?</p>
<p>\\(H_0: \\beta_j = 0\\), contra uma alternativa bilateral. $$t_j = \\hat\\beta_j / SE(\\hat\\beta_j)$$
e o p-valor sai da distribuição t com \\(n - p - 1\\) graus de liberdade.</p>
<p>O p-valor da correlação de Pearson olha o par isolado. O desta página olha o coeficiente parcial:
arremessos tentados podem ter r alto com pontos e, ainda assim, p grande na regressão se os
convertidos já explicam o placar.</p>
<p><strong>Como ler.</strong> Valor é o β padronizado (efeito de subir 1 desvio-padrão, com o resto fixo).
Score é −log10(p), limitado a 300 para um p igual a zero não virar infinito. O intervalo de 95% que
não cruza zero é outra forma de ver p &lt; 0,05.</p>
<p><strong>Vantagens.</strong> Controla as demais variáveis e usa a mesma escala, porque X entra padronizado.</p>
<p><strong>Limitações.</strong> Com cerca de 75 jogos e muitas candidatas, os p-valores oscilam.
Se as variáveis forem combinação umas das outras, o erro padrão infla: o número de condição acima de 30
é o aviso para olhar o VIF. Não é um ranking causal.</p>
"""

_CAP_SCORE = 300.0


def _classe(p: float, singular: bool, zerada: bool) -> str:
    if zerada:
        return "Não calculável (variância zero)"
    if not np.isfinite(p):
        return "Não calculável (matriz singular)" if singular else "Não calculável (variância zero)"
    if p < 0.001:
        return "Altamente significativa"
    if p < 0.01:
        return "Muito significativa"
    if p < 0.05:
        return "Significativa"
    if p < 0.10:
        return "Marginalmente significativa"
    return "Não significativa"


def _score(p: float) -> float:
    if not np.isfinite(p):
        return 0.0
    if p <= 0:
        return _CAP_SCORE
    return float(min(_CAP_SCORE, -np.log10(p)))


def _vazio(X: pd.DataFrame, notas: list[str], singular: bool) -> MethodResult:
    classe = "Não calculável (matriz singular)" if singular else "Não calculável (variância zero)"
    n = len(X.columns)
    ranking = make_ranking(
        X.columns,
        [float("nan")] * n,
        [0.0] * n,
        [classe] * n,
        {
            "p-valor": [float("nan")] * n,
            "Erro padrão": [float("nan")] * n,
            "IC 95% inferior": [float("nan")] * n,
            "IC 95% superior": [float("nan")] * n,
            "t": [float("nan")] * n,
        },
    )
    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="β padronizado",
        score_label="−log10(p)",
        notes=notas,
        extra={"r2": float("nan"), "r2_adj": float("nan"), "f_pvalue": float("nan"),
               "n_obs": int(len(X)), "n_vars": int(X.shape[1]), "condition_number": float("inf")},
    )


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """OLS padronizada. Todas as candidatas aparecem, mesmo se a matriz for singular."""
    y_arr = y.to_numpy(dtype=float)
    colunas = list(X.columns)
    desvios = X.std(ddof=0)
    zeradas = [c for c in colunas if float(desvios[c]) == 0.0 or not np.isfinite(desvios[c])]
    uteis = [c for c in colunas if c not in zeradas]
    notas: list[str] = []
    n_obs = int(len(y_arr))
    n_vars = len(uteis)

    if n_vars == 0 or n_obs <= n_vars + 1:
        notas.append("matriz singular: não há graus de liberdade para estimar um coeficiente por variável.")
        return _vazio(X, notas, singular=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        escalado = StandardScaler().fit_transform(X[uteis].to_numpy(dtype=float))
        desenho = add_constant(escalado, has_constant="add")
        singular = int(np.linalg.matrix_rank(desenho, tol=1e-8)) < desenho.shape[1]
        try:
            modelo = sm.OLS(y_arr, desenho).fit()
        except (np.linalg.LinAlgError, ValueError) as exc:
            notas.append(f"matriz singular: a regressão não teve solução única ({exc}).")
            return _vazio(X, notas, singular=True)

    beta = {c: float(modelo.params[i + 1]) for i, c in enumerate(uteis)}
    erro = {c: float(modelo.bse[i + 1]) for i, c in enumerate(uteis)}
    pvalor = {c: float(modelo.pvalues[i + 1]) for i, c in enumerate(uteis)}
    tvalor = {c: float(modelo.tvalues[i + 1]) for i, c in enumerate(uteis)}
    ic = modelo.conf_int(0.05)
    ic_inf = {c: float(ic[i + 1, 0]) for i, c in enumerate(uteis)}
    ic_sup = {c: float(ic[i + 1, 1]) for i, c in enumerate(uteis)}

    cond = float(modelo.condition_number)
    if n_vars and n_obs / n_vars < 10:
        notas.append("poucas observações por variável: p-valores instáveis")
    if not np.isfinite(cond) or cond > 30:
        notas.append("multicolinearidade infla os erros padrão — ver VIF")
    if singular:
        notas.append(
            "matriz singular: há candidatas que são combinação linear exata de outras "
            "(acontece com o tratamento desligado, por exemplo REB, OREB e DREB juntos)."
        )
    if zeradas:
        notas.append("Variância zero em " + ", ".join(map(str, zeradas)) + ": coeficiente não calculável.")

    valores, scores, classes = [], [], []
    ps, ses, infs, sups, ts = [], [], [], [], []
    for coluna in colunas:
        if coluna in zeradas:
            valores.append(float("nan"))
            scores.append(0.0)
            classes.append("Não calculável (variância zero)")
            ps.append(float("nan"))
            ses.append(float("nan"))
            infs.append(float("nan"))
            sups.append(float("nan"))
            ts.append(float("nan"))
            continue
        p = pvalor[coluna]
        valores.append(beta[coluna])
        scores.append(_score(p))
        classes.append(_classe(p, singular, zerada=False))
        ps.append(p)
        ses.append(erro[coluna])
        infs.append(ic_inf[coluna])
        sups.append(ic_sup[coluna])
        ts.append(tvalor[coluna])

    ranking = make_ranking(
        colunas,
        valores,
        scores,
        classes,
        {
            "p-valor": ps,
            "Erro padrão": ses,
            "IC 95% inferior": infs,
            "IC 95% superior": sups,
            "t": ts,
        },
    )
    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="β padronizado",
        score_label="−log10(p)",
        notes=notas,
        extra={
            "r2": float(modelo.rsquared),
            "r2_adj": float(modelo.rsquared_adj),
            "f_pvalue": float(modelo.f_pvalue) if modelo.f_pvalue is not None else float("nan"),
            "n_obs": n_obs,
            "n_vars": n_vars,
            "condition_number": cond,
        },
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
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"{NAME} — {args.time} — alvo {args.alvo} — {args.modo}")
    print(resultado.ranking.to_string(index=False))
    print("extra:", {k: resultado.extra[k] for k in resultado.extra})
    for nota in resultado.notes:
        print("Nota:", nota)
    print(CRITERIA.to_string(index=False))
