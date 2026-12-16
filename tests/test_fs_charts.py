"""Gráficos do Projeto 3: HTML Plotly, figura com título e eixos, e casos-limite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import core.fs_charts as charts
from core.fs_preprocess import diagnose
from selection.pearson import rank as rank_pearson
from selection.vif import rank as rank_vif

_FUNCOES = [
    "ranking_bar",
    "correlation_heatmap",
    "scatter_target",
    "pvalue_chart",
    "vif_chart",
    "lasso_path_chart",
    "importance_chart",
    "hybrid_heatmap",
    "hybrid_bar",
    "stability_heatmap",
    "evaluation_chart",
    "distribution_chart",
    "team_comparison_chart",
]


def _hibrido(variaveis, pos_a, pos_b) -> pd.DataFrame:
    return pd.DataFrame({
        "Posição híbrida": pos_a,
        "Variável": variaveis,
        "Nome": variaveis,
        "Pearson": pos_a,
        "LASSO": pos_b,
        "Posição média": [(a + b) / 2 for a, b in zip(pos_a, pos_b)],
        "Vezes no Top 3": [1, 0, 0],
        "Vezes no Top 5": [1, 1, 0],
        "Vezes no Top 10": [1, 1, 1],
        "Consistência": ["Alta", "Média", "Baixa"],
    })


def _amostras():
    diag = diagnose("Boston Celtics", "PTS", "mesmo_jogo", 5, True)
    pearson = rank_pearson(diag.X, diag.y).ranking
    vif = rank_vif(diag.X, diag.y).ranking
    hibrido = _hibrido(["FGA", "AST", "REB"], [1, 2, 3], [2, 1, 4])
    caminho = pd.DataFrame({
        "alpha": [1.0, 0.1, 0.01],
        "FGA": [0.0, 0.2, 0.4],
        "AST": [0.0, 0.0, 0.1],
    })
    estabilidade = pd.DataFrame({
        "Variável": ["FGA", "AST"],
        "Nome": ["Arremessos tentados", "Assistências"],
        "Pearson": [80.0, 40.0],
        "Média": [70.0, 35.0],
    })
    avaliacao = pd.DataFrame({
        "Conjunto": ["Top 3", "Top 3", "Todas as candidatas", "Todas as candidatas"],
        "Nº de variáveis": [3, 3, 10, 10],
        "Modelo": ["Regressão Linear", "Random Forest", "Regressão Linear", "Random Forest"],
        "R² treino": [0.4, 0.7, 0.5, 0.8],
        "R² validação": [0.3, 0.2, 0.35, 0.15],
        "MAE validação": [8.0, 9.0, 7.5, 10.0],
        "Diferença treino − validação": [0.1, 0.5, 0.15, 0.65],
    })
    return {
        "ranking_bar": (pearson, 5, "Correlação de Pearson", "r de Pearson", "Boston Celtics — alvo: Pontos"),
        "correlation_heatmap": (diag.X, diag.y, "pearson", "Boston Celtics"),
        "scatter_target": (diag.X, diag.y, "AST", diag.meta),
        "pvalue_chart": (pearson.assign(**{"p-valor": np.linspace(0.001, 0.2, len(pearson))}), 5),
        "vif_chart": (vif,),
        "lasso_path_chart": (caminho, 0.1),
        "importance_chart": (pearson.rename(columns={"Valor": "Valor"}), 5, "Random Forest", "Score"),
        "hybrid_heatmap": (hibrido, 3),
        "hybrid_bar": (hibrido, 3),
        "stability_heatmap": (estabilidade,),
        "evaluation_chart": (avaliacao,),
        "distribution_chart": (diag.X, "AST"),
        "team_comparison_chart": (hibrido, hibrido, "Boston Celtics", "New Orleans Pelicans", 3),
    }


def test_funcoes_devolvem_html_com_plotly():
    amostras = _amostras()
    for nome in _FUNCOES:
        html = getattr(charts, nome)(*amostras[nome])
        assert isinstance(html, str)
        assert "plotly" in html.lower()


def test_builders_tem_titulo_e_eixos():
    amostras = _amostras()
    for nome in _FUNCOES:
        fig = getattr(charts, f"_build_{nome}")(*amostras[nome])
        assert isinstance(fig, go.Figure)
        assert fig.layout.title.text
        assert fig.layout.xaxis.title.text
        assert fig.layout.yaxis.title.text


def test_robustez_uma_variavel_k_grande_nan_e_zeros():
    X = pd.DataFrame({"AST": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([10.0, 11.0, 9.0, 12.0], name="PTS")
    ranking = pd.DataFrame({
        "Posição": [1],
        "Variável": ["AST"],
        "Nome": ["Assistências"],
        "Valor": [np.inf],
        "Score": [1.0],
        "Classificação": ["Colinearidade perfeita"],
        "Top": ["Top 3"],
        "p-valor": [np.nan],
        "Eliminada na rodada": [1],
    })
    assert "plotly" in charts.ranking_bar(ranking, k=10, method_name="VIF", value_label="VIF").lower()
    assert "plotly" in charts.vif_chart(ranking).lower()
    assert "plotly" in charts.pvalue_chart(ranking, k=10).lower()
    assert "plotly" in charts.scatter_target(X, y, "AST", None).lower()
    assert "plotly" in charts.distribution_chart(X, "AST").lower()
    caminho = pd.DataFrame({"alpha": [1.0, 0.1], "AST": [0.0, 0.0], "REB": [0.0, 0.0]})
    assert "plotly" in charts.lasso_path_chart(caminho, alpha=0.1).lower()
    assert "plotly" in charts.correlation_heatmap(X, y, "pearson", "").lower()
    vazio = charts._build_ranking_bar(pd.DataFrame(), 5, "Pearson", "r", "")
    assert vazio.layout.title.text
    assert vazio.layout.xaxis.title.text
