"""Contrato dos quatro módulos estatísticos da Pessoa 2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.fs_preprocess import diagnose
from selection.base import RANKING_COLUMNS
from selection.pearson import rank as rank_pearson
from selection.pvalue import rank as rank_pvalue
from selection.spearman import rank as rank_spearman
from selection.vif import rank as rank_vif

MODULOS = {
    "pearson": rank_pearson,
    "spearman": rank_spearman,
    "pvalue": rank_pvalue,
    "vif": rank_vif,
}
TIMES = ["Boston Celtics", "New Orleans Pelicans"]
ALVOS = ["PTS", "AST", "REB"]
MODOS = ["mesmo_jogo", "proximo_jogo"]


@pytest.fixture(scope="module")
def diagnosicos():
    cache = {}
    for time in TIMES:
        for alvo in ALVOS:
            for modo in MODOS:
                cache[(time, alvo, modo, True)] = diagnose(time, alvo, modo, 5, True)
    cache[("Boston Celtics", "PTS", "mesmo_jogo", False)] = diagnose(
        "Boston Celtics", "PTS", "mesmo_jogo", 5, False
    )
    return cache


@pytest.mark.parametrize("chave", list(MODULOS))
@pytest.mark.parametrize("time", TIMES)
@pytest.mark.parametrize("alvo", ALVOS)
@pytest.mark.parametrize("modo", MODOS)
def test_ranking_contrato(diagnosicos, chave, time, alvo, modo):
    diag = diagnosicos[(time, alvo, modo, True)]
    rank = MODULOS[chave]
    resultado = rank(diag.X, diag.y)
    de_novo = rank(diag.X, diag.y)

    assert list(resultado.ranking.columns[: len(RANKING_COLUMNS)]) == RANKING_COLUMNS
    assert list(resultado.ranking["Variável"]) == list(de_novo.ranking["Variável"])
    assert resultado.ranking["Score"].tolist() == de_novo.ranking["Score"].tolist()
    assert set(resultado.ranking["Variável"]) == set(diag.X.columns)
    assert resultado.ranking["Posição"].tolist() == list(range(1, len(diag.X.columns) + 1))
    scores = pd.to_numeric(resultado.ranking["Score"], errors="coerce")
    assert scores.is_monotonic_decreasing
    assert resultado.method == chave
    assert resultado.value_label
    assert resultado.score_label


def test_pearson_bos_pts_sem_tratamento_traz_fgm_no_top3(diagnosicos):
    diag = diagnosicos[("Boston Celtics", "PTS", "mesmo_jogo", False)]
    ranking = rank_pearson(diag.X, diag.y).ranking
    assert "FGM" in set(ranking.head(3)["Variável"])


def test_vif_detecta_colinearidade_perfeita_sem_quebrar(diagnosicos):
    diag = diagnosicos[("Boston Celtics", "PTS", "mesmo_jogo", False)]
    resultado = rank_vif(diag.X, diag.y)
    ranking = resultado.ranking.set_index("Variável")
    for codigo in ("REB", "OREB", "DREB"):
        assert codigo in ranking.index
        assert ranking.loc[codigo, "Classificação"] == "Colinearidade perfeita"
        assert not np.isfinite(ranking.loc[codigo, "Valor"])
    assert set(resultado.extra["eliminated_order"]) & {"REB", "OREB", "DREB"}


def test_pvalue_nao_quebra_com_matriz_singular(diagnosicos):
    diag = diagnosicos[("Boston Celtics", "PTS", "mesmo_jogo", False)]
    resultado = rank_pvalue(diag.X, diag.y)
    assert len(resultado.ranking) == diag.X.shape[1]
    assert any("singular" in nota or "multicolinearidade" in nota for nota in resultado.notes)
    assert "r2" in resultado.extra


def test_modulos_expoe_criterios_e_teoria():
    import selection.pearson as pearson
    import selection.pvalue as pvalue
    import selection.spearman as spearman
    import selection.vif as vif

    for modulo in (pearson, spearman, pvalue, vif):
        assert modulo.KEY
        assert modulo.NAME
        assert modulo.SHORT
        assert list(modulo.CRITERIA.columns) == ["Condição", "Classificação", "Significado para a seleção"]
        assert len(modulo.CRITERIA) >= 5
        assert modulo.RANKING_RULE
        assert "$$" in modulo.THEORY_HTML
