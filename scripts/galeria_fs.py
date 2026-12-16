"""Gera galeria.html (não versionado) com os gráficos do Projeto 3 para revisão visual.

Usa os quatro métodos estatísticos de verdade e MethodResult falsos, com semente 42,
para as técnicas que ainda são da Pessoa 3.
"""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import numpy as np
import pandas as pd

from core.fs_charts import (
    correlation_heatmap,
    distribution_chart,
    evaluation_chart,
    hybrid_bar,
    hybrid_heatmap,
    importance_chart,
    lasso_path_chart,
    pvalue_chart,
    ranking_bar,
    scatter_target,
    stability_heatmap,
    team_comparison_chart,
    vif_chart,
)
from core.fs_data import var_label
from core.fs_preprocess import diagnose
from selection.base import MethodResult, make_ranking
from selection.pearson import rank as rank_pearson
from selection.pvalue import KEY as PVALUE_KEY
from selection.pvalue import rank as rank_pvalue
from selection.spearman import rank as rank_spearman
from selection.vif import rank as rank_vif

SAIDA = RAIZ / "galeria.html"
CENARIOS = [
    ("Boston Celtics", "PTS", "mesmo_jogo", 5),
    ("New Orleans Pelicans", "AST", "mesmo_jogo", 5),
    ("Boston Celtics", "REB", "proximo_jogo", 5),
]
FALSOS = [
    ("mutual_info", "Informação Mútua", "MI", "MI (nats)"),
    ("random_forest", "Random Forest", "RF", "Importância"),
    ("permutation", "Permutation Importance", "Permutation", "Queda de R²"),
    ("lasso", "LASSO", "LASSO", "Coeficiente"),
]


def _falso(X: pd.DataFrame, rng: np.random.Generator, chave: str, nome: str, curto: str, rotulo: str) -> MethodResult:
    n = X.shape[1]
    valores = rng.normal(size=n)
    return MethodResult(
        method=chave,
        ranking=make_ranking(X.columns, valores, np.abs(valores), ["Selecionada (efeito positivo)"] * n),
        value_label=rotulo,
        score_label=f"|{curto}|",
        notes=["Ranking falso, só para a galeria, até a Pessoa 3 entregar."],
    )


def _hibrido(resultados: list[MethodResult]) -> pd.DataFrame:
    posicoes = {}
    for resultado in resultados:
        curto = {
            "pearson": "Pearson",
            "spearman": "Spearman",
            "pvalue": "p-valor",
            "vif": "VIF",
            "mutual_info": "MI",
            "random_forest": "RF",
            "permutation": "Permutation",
            "lasso": "LASSO",
        }[resultado.method]
        posicoes[curto] = resultado.ranking.set_index("Variável")["Posição"]
    tabela = pd.DataFrame(posicoes)
    tabela["Posição média"] = tabela.mean(axis=1)
    tabela = tabela.sort_values("Posição média").reset_index().rename(columns={"index": "Variável"})
    if "Variável" not in tabela.columns:
        tabela = tabela.rename(columns={tabela.columns[0]: "Variável"})
    tabela.insert(0, "Posição híbrida", np.arange(1, len(tabela) + 1))
    tabela.insert(2, "Nome", tabela["Variável"].map(var_label))
    for k, coluna in ((3, "Vezes no Top 3"), (5, "Vezes no Top 5"), (10, "Vezes no Top 10")):
        metodos = [c for c in posicoes]
        tabela[coluna] = (tabela[metodos] <= k).sum(axis=1).astype(int)
    tabela["Consistência"] = np.where(tabela["Vezes no Top 5"] >= 3, "Alta", "Média")
    return tabela


def _bloco(titulo: str, html: str) -> str:
    return f"<section><h2>{titulo}</h2>{html}</section>"


def main() -> None:
    rng = np.random.default_rng(42)
    partes = [
        "<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'>",
        "<title>Galeria — seleção de variáveis</title>",
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>",
        "<style>body{font-family:Segoe UI,sans-serif;margin:2rem;} section{margin-bottom:2.5rem;}</style>",
        "</head><body><h1>Galeria dos gráficos do Projeto 3</h1>",
        "<p>Pearson, Spearman, p-valor e VIF são calculados. Os outros quatro rankings são falsos, com semente 42.</p>",
    ]
    hibridos = {}
    for time, alvo, modo, janela in CENARIOS:
        diag = diagnose(time, alvo, modo, janela, True)
        contexto = f"{time} — alvo: {var_label(alvo)} — {modo}"
        reais = [
            rank_pearson(diag.X, diag.y),
            rank_spearman(diag.X, diag.y),
            rank_pvalue(diag.X, diag.y),
            rank_vif(diag.X, diag.y),
        ]
        falsos = [_falso(diag.X, rng, *spec) for spec in FALSOS]
        hibrido = _hibrido(reais + falsos)
        hibridos[(time, alvo)] = hibrido
        partes.append(f"<h2>{contexto}</h2>")
        for resultado in reais:
            k = 5
            partes.append(_bloco(
                resultado.value_label,
                ranking_bar(resultado.ranking, k, resultado.value_label, resultado.value_label, contexto),
            ))
        partes.append(_bloco("Heatmap Pearson", correlation_heatmap(diag.X, diag.y, "pearson", contexto)))
        partes.append(_bloco("Dispersão", scatter_target(diag.X, diag.y, diag.X.columns[0], diag.meta)))
        pvalue = next(r for r in reais if r.method == PVALUE_KEY)
        partes.append(_bloco("p-valor", pvalue_chart(pvalue.ranking, 5)))
        partes.append(_bloco("VIF", vif_chart(reais[3].ranking)))
        alphas = np.logspace(0, -3, 25)
        caminho = pd.DataFrame({"alpha": alphas})
        for coluna in list(diag.X.columns)[:6]:
            caminho[coluna] = rng.normal(scale=0.2, size=len(alphas)) * np.log10(alphas + 1e-9)
        partes.append(_bloco("Caminho LASSO (ilustrativo)", lasso_path_chart(caminho, float(alphas[8]))))
        partes.append(_bloco("Importância falsa", importance_chart(falsos[1].ranking, 5, "Random Forest", "Score")))
        partes.append(_bloco("Híbrido", hybrid_heatmap(hibrido, 8) + hybrid_bar(hibrido, 8)))
        estabilidade = hibrido[["Variável", "Nome"]].copy()
        estabilidade["Pearson"] = rng.uniform(20, 100, len(estabilidade))
        estabilidade["RF"] = rng.uniform(0, 100, len(estabilidade))
        estabilidade["Média"] = estabilidade[["Pearson", "RF"]].mean(axis=1)
        partes.append(_bloco("Estabilidade ilustrativa", stability_heatmap(estabilidade.head(12))))
        avaliacao = pd.DataFrame({
            "Conjunto": ["Top 3", "Top 3", "Top 5", "Top 5"],
            "Modelo": ["Regressão Linear", "Random Forest", "Regressão Linear", "Random Forest"],
            "R² treino": [0.42, 0.71, 0.48, 0.76],
            "R² validação": [0.31, 0.22, 0.33, 0.18],
        })
        partes.append(_bloco("Avaliação ilustrativa", evaluation_chart(avaliacao)))
        partes.append(_bloco("Distribuição", distribution_chart(diag.X, diag.X.columns[0])))

    partes.append(_bloco(
        "Celtics × Pelicans no híbrido ilustrativo",
        team_comparison_chart(
            hibridos[("Boston Celtics", "PTS")],
            hibridos[("New Orleans Pelicans", "AST")],
            "Boston Celtics",
            "New Orleans Pelicans",
            8,
        ),
    ))
    partes.append("</body></html>")
    SAIDA.write_text("\n".join(partes), encoding="utf-8")
    print(f"Galeria escrita em {SAIDA}")


if __name__ == "__main__":
    main()
