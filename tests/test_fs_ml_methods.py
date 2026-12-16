"""Testes dos módulos de ML, ranking híbrido e avaliação da Pessoa 3."""

from __future__ import annotations

import inspect
import re

import numpy as np
import pandas as pd
import pytest

from core.fs_charts import (
    evaluation_chart,
    hybrid_bar,
    hybrid_heatmap,
    importance_chart,
    lasso_path_chart,
    stability_heatmap,
)
from core.fs_preprocess import diagnose
from selection import DEFAULT_HYBRID, METHOD_KEYS, run_all
from selection.base import CRITERIA_COLUMNS, RANKING_COLUMNS, MethodResult, make_ranking
import selection.evaluation as evaluation
import selection.hybrid as hybrid_mod
import selection.lasso as lasso_mod
import selection.mutual_info as mi_mod
import selection.permutation as perm_mod
import selection.random_forest as rf_mod

ML_MODULES = {
    "mutual_info": mi_mod,
    "random_forest": rf_mod,
    "permutation": perm_mod,
    "lasso": lasso_mod,
}
TIMES = ["Boston Celtics", "New Orleans Pelicans"]
ALVOS = ["PTS", "AST", "TOV"]
MODOS = ["mesmo_jogo", "proximo_jogo"]


@pytest.fixture(scope="module")
def diagnosticos():
    cache = {}
    for time in TIMES:
        for alvo in ALVOS:
            for modo in MODOS:
                cache[(time, alvo, modo)] = diagnose(time, alvo, modo, 5, True)
    return cache


@pytest.mark.parametrize("chave", list(ML_MODULES))
@pytest.mark.parametrize("time", TIMES)
@pytest.mark.parametrize("alvo", ALVOS)
@pytest.mark.parametrize("modo", MODOS)
def test_ml_modulos_contrato_e_determinismo(diagnosticos, chave, time, alvo, modo):
    diag = diagnosticos[(time, alvo, modo)]
    mod = ML_MODULES[chave]

    r1 = mod.rank(diag.X, diag.y)
    r2 = mod.rank(diag.X, diag.y)

    assert r1.method == chave
    assert r1.value_label
    assert r1.score_label
    assert list(r1.ranking.columns[: len(RANKING_COLUMNS)]) == RANKING_COLUMNS
    assert set(r1.ranking["Variável"]) == set(diag.X.columns)
    assert len(r1.ranking) == diag.X.shape[1]
    assert r1.ranking["Posição"].tolist() == list(range(1, diag.X.shape[1] + 1))

    scores = pd.to_numeric(r1.ranking["Score"], errors="coerce")
    assert scores.notna().all()
    assert scores.is_monotonic_decreasing

    # Determinismo entre execuções
    assert r1.ranking["Variável"].tolist() == r2.ranking["Variável"].tolist()
    assert np.allclose(r1.ranking["Score"].to_numpy(float), r2.ranking["Score"].to_numpy(float))


def test_ml_modulos_interface_teoria_e_criterios():
    for chave, mod in ML_MODULES.items():
        assert mod.KEY == chave
        assert mod.NAME
        assert mod.SHORT
        assert list(mod.CRITERIA.columns) == CRITERIA_COLUMNS
        assert len(mod.CRITERIA) >= 5
        assert mod.RANKING_RULE
        assert "$$" in mod.THEORY_HTML

    assert hybrid_mod.HYBRID_RULE
    assert list(hybrid_mod.HYBRID_CRITERIA.columns) == CRITERIA_COLUMNS
    assert len(hybrid_mod.HYBRID_CRITERIA) >= 5


def test_random_forest_extras_e_grafico(diagnosticos):
    diag = diagnosticos[("Boston Celtics", "PTS", "mesmo_jogo")]
    res = rf_mod.rank(diag.X, diag.y)
    assert {"oob_r2", "cv_r2", "train_r2"}.issubset(res.extra.keys())
    assert "Desvio entre árvores" in res.ranking.columns
    assert np.isclose(res.ranking["Valor"].sum(), 1.0, atol=1e-6)
    html = importance_chart(res.ranking, 5, rf_mod.NAME, error_col="Desvio entre árvores")
    assert "<div" in html


def test_lasso_zeradas_sempre_depois_das_selecionadas(diagnosticos):
    for key in [
        ("Boston Celtics", "PTS", "mesmo_jogo"),
        ("New Orleans Pelicans", "AST", "mesmo_jogo"),
        ("Boston Celtics", "TOV", "proximo_jogo"),
    ]:
        diag = diagnosticos[key]
        res = lasso_mod.rank(diag.X, diag.y)
        assert {"alpha", "path", "cv_r2", "n_selected"}.issubset(res.extra.keys())
        assert "alpha" in res.extra["path"].columns
        assert "α de entrada no caminho" in res.ranking.columns

        rk = res.ranking
        selecionadas = rk[rk["Classificação"] != "Eliminada (coeficiente zerado)"]
        zeradas = rk[rk["Classificação"] == "Eliminada (coeficiente zerado)"]
        assert len(selecionadas) == res.extra["n_selected"]
        if not selecionadas.empty and not zeradas.empty:
            assert int(selecionadas["Posição"].max()) < int(zeradas["Posição"].min())
            assert float(selecionadas["Score"].min()) > float(zeradas["Score"].max())

    # Smoke test do gráfico de caminho do LASSO
    diag = diagnosticos[("Boston Celtics", "PTS", "mesmo_jogo")]
    res = lasso_mod.rank(diag.X, diag.y)
    html = lasso_path_chart(res.extra["path"], res.extra["alpha"])
    assert "<div" in html


def test_lasso_nao_quebra_quando_zera_todas():
    rng = np.random.default_rng(42)
    n = 60
    X = pd.DataFrame(
        {
            "FGA": rng.normal(0, 1, n),
            "AST": rng.normal(0, 1, n),
            "REB": rng.normal(0, 1, n),
            "TOV": rng.normal(0, 1, n),
        }
    )
    # Alvo constante -> LassoCV zera obrigatoriamente todos os coeficientes
    y = pd.Series(np.full(n, 100.0), name="PTS")
    res = lasso_mod.rank(X, y)

    assert len(res.ranking) == X.shape[1]
    assert res.extra["n_selected"] == 0
    assert (res.ranking["Classificação"] == "Eliminada (coeficiente zerado)").all()
    assert any("nenhuma variável sobreviveu" in n.lower() for n in res.notes)


def test_hybrid_ranking_com_2_4_e_8_metodos():
    results = run_all("Boston Celtics", "PTS", "mesmo_jogo", 5, True)
    n_vars = len(results["pearson"].ranking)

    for chosen in (["pearson", "lasso"], DEFAULT_HYBRID, METHOD_KEYS):
        hyb = hybrid_mod.hybrid_ranking(results, chosen)
        expected_shorts = [
            __import__(f"selection.{m}", fromlist=["SHORT"]).SHORT for m in chosen
        ]
        expected_cols = (
            ["Posição híbrida", "Variável", "Nome"]
            + expected_shorts
            + [
                "Posição média",
                "Vezes no Top 3",
                "Vezes no Top 5",
                "Vezes no Top 10",
                "Consistência",
            ]
        )
        assert list(hyb.columns) == expected_cols
        assert hyb["Posição híbrida"].tolist() == list(range(1, n_vars + 1))
        assert set(hyb["Consistência"]).issubset({"Alta", "Média", "Baixa"})
        assert hyb["Posição média"].is_monotonic_increasing

    # Smoke test dos gráficos do híbrido
    hyb4 = hybrid_mod.hybrid_ranking(results, DEFAULT_HYBRID)
    assert "<div" in hybrid_heatmap(hyb4, 5)
    assert "<div" in hybrid_bar(hyb4, 5)


def test_hybrid_ranking_posicoes_conhecidas_e_empate():
    def _fake_result(key: str, ordered_vars: list[str]) -> MethodResult:
        scores = list(range(len(ordered_vars), 0, -1))
        rk = make_ranking(
            ordered_vars,
            scores,
            scores,
            ["Alta"] * len(ordered_vars),
        )
        return MethodResult(method=key, ranking=rk, value_label="v", score_label="s")

    # FG_PCT é 1ª em todos; AST e REB empatam na média (2,5), ambos Top 5 em 2/2,
    # mas AST é 2ª no primeiro método escolhido (pearson) -> AST vence REB.
    fake = {
        "pearson": _fake_result("pearson", ["FG_PCT", "AST", "REB", "TOV", "PF", "BLK"]),
        "lasso": _fake_result("lasso", ["FG_PCT", "REB", "AST", "PF", "TOV", "BLK"]),
    }
    hyb = hybrid_mod.hybrid_ranking(fake, ["pearson", "lasso"])

    assert hyb.iloc[0]["Variável"] == "FG_PCT"
    assert hyb.iloc[0]["Posição híbrida"] == 1
    assert hyb.iloc[0]["Posição média"] == pytest.approx(1.0)
    assert hyb.iloc[0]["Consistência"] == "Alta"

    assert hyb.iloc[1]["Variável"] == "AST"
    assert hyb.iloc[2]["Variável"] == "REB"
    assert hyb.iloc[-1]["Variável"] == "BLK"
    assert hyb.iloc[-1]["Consistência"] == "Baixa"

    with pytest.raises(ValueError):
        hybrid_mod.hybrid_ranking(fake, ["pearson"])


def test_evaluate_subsets_e_stability():
    results = run_all("Boston Celtics", "PTS", "mesmo_jogo", 5, True)
    hyb = hybrid_mod.hybrid_ranking(results, DEFAULT_HYBRID)

    ev = evaluation.evaluate_subsets("Boston Celtics", "PTS", "mesmo_jogo", 5, True, hyb)
    assert len(ev) == 8
    assert list(ev.columns) == [
        "Conjunto",
        "Nº de variáveis",
        "Modelo",
        "R² treino",
        "R² validação",
        "MAE validação",
        "Diferença treino − validação",
    ]
    assert set(ev["Conjunto"]) == {"Top 3", "Top 5", "Top 10", "Todas as candidatas"}
    assert set(ev["Modelo"]) == {"Regressão Linear", "Random Forest"}
    assert np.allclose(
        ev["Diferença treino − validação"].to_numpy(float),
        (ev["R² treino"] - ev["R² validação"]).to_numpy(float),
    )
    assert "<div" in evaluation_chart(ev)

    stab = evaluation.stability(
        "Boston Celtics",
        "PTS",
        "mesmo_jogo",
        5,
        True,
        ["pearson", "random_forest", "lasso"],
        n_boot=5,
        k=5,
    )
    assert list(stab.columns[:2]) == ["Variável", "Nome"]
    assert stab.columns[-1] == "Média"
    num_cols = [c for c in stab.columns if c not in {"Variável", "Nome"}]
    vals = stab[num_cols].to_numpy(dtype=float)
    assert np.all(vals >= 0.0) and np.all(vals <= 100.0)
    assert "<div" in stability_heatmap(stab)


def test_validacao_sempre_cronologica_sem_shuffle():
    modulos_p3 = [mi_mod, rf_mod, perm_mod, lasso_mod, hybrid_mod, evaluation]
    for mod in modulos_p3:
        src = inspect.getsource(mod)
        assert not re.search(r"shuffle\s*=\s*True", src), f"shuffle=True encontrado em {mod.__name__}"
        assert "KFold(" not in src, f"KFold não cronológico encontrado em {mod.__name__}"
        assert "train_test_split" not in src, f"train_test_split encontrado em {mod.__name__}"

    for mod in (rf_mod, perm_mod, lasso_mod, evaluation):
        src = inspect.getsource(mod)
        assert "TimeSeriesSplit" in src, f"TimeSeriesSplit ausente em {mod.__name__}"
