"""VIF: multicolinearidade entre as candidatas, com eliminação iterativa acima de 10.

O VIF não mede relação com o alvo. Quem sobrevive é ordenado pelo |r| com o alvo, calculado
aqui com numpy. Quem sai volta no fim, da última eliminada para a primeira.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "vif"
NAME: str = "Fator de inflação da variância (VIF)"
SHORT: str = "VIF"
RANKING_RULE: str = (
    "Enquanto o maior VIF passar de 10, remove essa variável e recalcula. As que sobram ocupam "
    "as primeiras posições, ordenadas por |r| com o alvo (o VIF não mede relevância, só redundância). "
    "As eliminadas vêm depois, da última eliminada para a primeira: a primeira eliminada fica em último."
)
CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        ["Sobrevive à eliminação e tem o maior |r| com o alvo", "Top 1", "Não é redundante com as outras e é a que mais acompanha o alvo entre as que ficam."],
        ["Sobrevive e fica entre as 3 maiores |r|", "Top 3", "Candidatas usáveis, sem VIF acima de 10 no conjunto final."],
        ["Sobrevive e fica entre as 5 maiores |r|", "Top 5", "Ainda sem multicolinearidade alta, com relação menor com o alvo."],
        ["VIF inicial < 5", "Baixa multicolinearidade", "A variância do coeficiente quase não é inflada pelas outras."],
        ["5 ≤ VIF inicial ≤ 10", "Multicolinearidade moderada", "Há sobreposição, ainda abaixo do corte de eliminação."],
        ["VIF inicial > 10 e a variável sai na rodada", "Multicolinearidade alta (eliminada)", "Sozinha, ela é prevista pelas outras. Sai para o coeficiente deixar de ser instável."],
        ["VIF inicial infinito", "Colinearidade perfeita", "Combinação linear exata (por exemplo REB = OREB + DREB). Aparece como ∞."],
        ["Desvio-padrão zero", "Não calculável (variância zero)", "Não entra no cálculo. Score 0, no fim do ranking."],
    ],
    columns=CRITERIA_COLUMNS,
)
THEORY_HTML: str = """
<p>O VIF diz o quanto a variância de um coeficiente está inflada porque a variável se parece
com as outras candidatas. Não diz se ela prevê pontos. Duas estatísticas podem ter VIF alto
e as duas serem ótimas sozinhas: o problema é usá-las juntas.</p>
<p>$$VIF_j = \\frac{1}{1-R_j^2}$$ em que \\(R_j^2\\) é o quanto as outras candidatas explicam a variável j,
numa regressão auxiliar sobre X padronizado, com constante.</p>
<p>VIF = 1 significa independência linear. VIF = 10 significa que o erro padrão está cerca de
\\(\\sqrt{10}\\) vezes maior do que estaria se a variável fosse ortogonal às demais. Acima de 10,
este módulo tira a pior, recalcula e repete. Abaixo de 5 deixamos como baixa multicolinearidade.</p>
<p><strong>Como ler.</strong> Valor é o VIF inicial, antes de qualquer corte. VIF final é o do conjunto
que sobrou; fica vazio se a variável foi eliminada. A ordem do ranking não é a ordem do VIF:
quem fica é ordenado pela relação com o alvo, porque redundância sozinha não escolhe a Top 1.</p>
<p><strong>Vantagens.</strong> É a verificação de multicolinearidade do projeto e aponta a colinearidade
perfeita que o tratamento desligado deixa passar, como rebotes totais e suas duas metades.</p>
<p><strong>Limitações.</strong> O corte 10 é convenção, não lei. Eliminar a de maior VIF é uma escolha
do grupo: a variável que sai pode ser a mais interpretável das duas. Por isso o híbrido deve tratar
o VIF como alerta de redundância, não como voto de importância.</p>
"""

_LIMITE = 10.0
# Colinearidade exata (REB = OREB + DREB) chega como 1e15, não como inf, no float64.
_INF_CORTE = 1e8


def _abs_r(x: np.ndarray, y: np.ndarray) -> float:
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = float(np.corrcoef(x, y)[0, 1])
    return abs(r) if np.isfinite(r) else 0.0


def _vifs(frame: pd.DataFrame) -> pd.Series:
    colunas = list(frame.columns)
    if not colunas:
        return pd.Series(dtype=float)
    if len(colunas) == 1:
        return pd.Series({colunas[0]: 1.0})
    matriz = frame.to_numpy(dtype=float)
    if np.nanstd(matriz, axis=0).min() == 0:
        saida = {}
        for coluna in colunas:
            saida[coluna] = float("inf") if np.nanstd(frame[coluna].to_numpy(dtype=float)) == 0 else float("nan")
        return pd.Series(saida)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        escalado = StandardScaler().fit_transform(matriz)
        exog = add_constant(escalado, has_constant="add")
        valores = []
        for i in range(len(colunas)):
            try:
                v = float(variance_inflation_factor(exog, i + 1))
            except (ValueError, np.linalg.LinAlgError):
                v = float("inf")
            if not np.isfinite(v) or v >= _INF_CORTE:
                v = float("inf")
            valores.append(v)
    return pd.Series(valores, index=colunas)


def _classe(vif: float, eliminada: bool, zerada: bool) -> str:
    if zerada:
        return "Não calculável (variância zero)"
    if not np.isfinite(vif):
        return "Colinearidade perfeita"
    if eliminada or vif > _LIMITE:
        return "Multicolinearidade alta (eliminada)"
    if vif >= 5:
        return "Multicolinearidade moderada"
    return "Baixa multicolinearidade"


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """VIF inicial, eliminação iterativa acima de 10 e ranking das que sobram por |r| com o alvo."""
    y_arr = y.to_numpy(dtype=float)
    colunas = list(X.columns)
    zeradas = [c for c in colunas if np.nanstd(X[c].to_numpy(dtype=float)) == 0]
    ativas = [c for c in colunas if c not in zeradas]

    inicial = _vifs(X[ativas]) if ativas else pd.Series(dtype=float)
    for coluna in zeradas:
        inicial[coluna] = float("inf")

    ordem: list[str] = []
    atuais = list(ativas)
    vif_atual = inicial.reindex(atuais).copy()
    while len(atuais) > 1 and len(vif_atual):
        pior = str(vif_atual.idxmax())
        valor = float(vif_atual.loc[pior])
        if np.isfinite(valor) and valor <= _LIMITE:
            break
        ordem.append(pior)
        atuais.remove(pior)
        vif_atual = _vifs(X[atuais]) if atuais else pd.Series(dtype=float)

    vif_final = {c: float(vif_atual[c]) for c in atuais} if len(vif_atual) else {}
    rodada = {nome: i + 1 for i, nome in enumerate(ordem)}
    relacao = {c: _abs_r(X[c].to_numpy(dtype=float), y_arr) for c in colunas}

    # Sobreviventes acima de 1, ordenados por |r|. Eliminadas com score pequeno e decrescente
    # conforme a rodada (a última eliminada fica na frente das outras eliminadas). Zeradas em 0.
    n_elim = len(ordem)
    valores, scores, classes, finais, rodadas = [], [], [], [], []
    for coluna in colunas:
        vif0 = float(inicial.get(coluna, float("inf")))
        saiu = coluna in rodada
        zerada = coluna in zeradas
        if zerada:
            score = 0.0
        elif saiu:
            # rodada 1 (primeira a sair) recebe o menor score positivo
            score = rodada[coluna] / (n_elim + 1) * 0.01
        else:
            score = 1.0 + relacao[coluna]
        valores.append(vif0)
        scores.append(score)
        classes.append(_classe(vif0, saiu, zerada))
        finais.append(vif_final.get(coluna, float("nan")))
        rodadas.append(rodada.get(coluna, float("nan")))

    notas: list[str] = []
    if ordem:
        notas.append(
            "Eliminadas por VIF > 10, nesta ordem: " + ", ".join(ordem) + "."
        )
    else:
        notas.append("Nenhuma candidata passou de VIF 10.")
    if zeradas:
        notas.append("Variância zero em " + ", ".join(zeradas) + ": VIF não calculável e Score 0.")
    perfeitas = [c for c in colunas if not np.isfinite(float(inicial.get(c, 0)))]
    if perfeitas:
        notas.append("Colinearidade perfeita em " + ", ".join(perfeitas) + ".")

    ranking = make_ranking(
        colunas,
        valores,
        scores,
        classes,
        {"VIF final": finais, "Eliminada na rodada": rodadas},
    )
    vif_tabela = pd.DataFrame({"Variável": list(inicial.index), "VIF": inicial.to_numpy(dtype=float)})
    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="VIF inicial",
        score_label="prioridade após a eliminação",
        notes=notas,
        extra={"eliminated_order": ordem, "vif_initial": vif_tabela},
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
    print("Ordem eliminada:", resultado.extra["eliminated_order"])
    for nota in resultado.notes:
        print("Nota:", nota)
    print(CRITERIA.to_string(index=False))
