"""Projeto 3 — testes da base (Pessoa 1): dados, tratamento, ranking comum, formatação e rotas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import create_app
from core.fs_data import (
    BASE_CANDIDATES,
    GROUP_TEAMS,
    TARGETS,
    TEAMS,
    WINDOWS,
    build_dataset,
    load_games_fs,
    var_label,
)
from core.fs_formatting import df_to_html, fmt_number, fmt_pvalue
from core.fs_preprocess import CHECK_COLUMNS, QUALITY_COLUMNS, REMOVED_COLUMNS, diagnose
from selection import METHOD_KEYS, get_module, run_method
from selection.base import RANKING_COLUMNS, MethodResult, make_ranking, top_k

BOS, NOP = GROUP_TEAMS


# ---------------------------------------------------------------- dados

def test_load_games_fs_basico() -> None:
    games = load_games_fs()
    assert len(games) == 2238
    assert (games["TEAM_NAME"] == BOS).sum() == 74
    assert (games["TEAM_NAME"] == NOP).sum() == 76
    assert set(games["HOME"].unique()) <= {0, 1}
    assert games["REST_DAYS"].between(1, 4).all()


def test_load_games_fs_devolve_copia() -> None:
    games = load_games_fs()
    games.loc[0, "PTS"] = -1
    assert load_games_fs().loc[0, "PTS"] != -1


def test_rest_days_primeiro_jogo_e_teto() -> None:
    games = load_games_fs()
    first = games.groupby("TEAM_NAME").head(1)
    assert (first["REST_DAYS"] == 4).all()


def test_teams() -> None:
    assert len(TEAMS) == 30
    assert TEAMS[:2] == GROUP_TEAMS
    assert TEAMS[2:] == sorted(TEAMS[2:])


def test_identidades_do_csv() -> None:
    games = load_games_fs()
    assert (games["PTS"] == 2 * games["FGM"] + games["FG3M"] + games["FTM"]).all()
    assert (games["REB"] == games["OREB"] + games["DREB"]).all()


@pytest.mark.parametrize("team", GROUP_TEAMS)
@pytest.mark.parametrize("target", TARGETS)
def test_build_dataset_mesmo_jogo(team: str, target: str) -> None:
    X, y, meta = build_dataset(team, target)
    assert target not in X.columns
    assert list(X.columns) == [c for c in BASE_CANDIDATES if c != target]
    assert len(X) == len(y) == len(meta)
    assert meta["GAME_DATE"].is_monotonic_increasing
    assert not X.isna().any().any()


@pytest.mark.parametrize("window", WINDOWS)
def test_build_dataset_proximo_jogo_sem_vazamento(window: int) -> None:
    X, y, meta = build_dataset(BOS, "PTS", "proximo_jogo", window)
    games = load_games_fs()
    games = games[games["TEAM_NAME"] == BOS].sort_values("GAME_DATE").reset_index(drop=True)

    assert len(X) == len(games) - window
    assert f"PTS_M{window}" in X.columns          # média móvel do próprio alvo é candidata
    assert "HOME" in X.columns and "REST_DAYS" in X.columns
    assert not X.isna().any().any()
    for i in range(len(X)):
        row = i + window                           # linha correspondente no time inteiro
        expected = games["PTS"].iloc[row - window: row].mean()
        assert X[f"PTS_M{window}"].iloc[i] == pytest.approx(expected)
        assert y.iloc[i] == games["PTS"].iloc[row]  # o alvo é o jogo atual, que não entra na média


def test_build_dataset_invalidos() -> None:
    with pytest.raises(ValueError):
        build_dataset("Time Inexistente", "PTS")
    with pytest.raises(ValueError):
        build_dataset(BOS, "WL")
    with pytest.raises(ValueError):
        build_dataset(BOS, "PTS", "outro_modo")
    with pytest.raises(ValueError):
        build_dataset(BOS, "PTS", "proximo_jogo", 7)


def test_var_label() -> None:
    assert var_label("PTS") == "Pontos"
    assert var_label("PTS_M5") == "Pontos (média dos 5 jogos anteriores)"
    assert var_label("FG_PCT", with_unit=True).endswith("(proporção 0–1)")
    assert var_label("XYZ") == "XYZ"


# ---------------------------------------------------------------- tratamento

def test_diagnose_bos_pts() -> None:
    d = diagnose(BOS, "PTS")
    removed = d.removed.set_index("Variável")["Problema"]
    for var in ("FGM", "FG3M", "FTM"):
        assert removed[var].startswith("Vazamento")
    assert removed["MIN"] == "Baixa variabilidade"
    assert {"OREB", "DREB"} <= set(removed.index)
    assert "REB" in d.X.columns
    assert not set(removed.index) & set(d.X.columns)
    assert list(d.removed.columns) == REMOVED_COLUMNS
    assert list(d.quality.columns) == QUALITY_COLUMNS
    assert list(d.checks.columns) == CHECK_COLUMNS
    assert len(d.checks) == 9


def test_diagnose_quase_duplicadas_ast() -> None:
    d = diagnose(BOS, "AST")
    removed = d.removed.set_index("Variável")["Problema"]
    assert removed["FTM"].startswith("Redundância (variáveis quase duplicadas)")
    assert "FTA" in d.X.columns


def test_diagnose_sem_tratamento() -> None:
    d = diagnose(BOS, "PTS", treat=False)
    X_raw, _, _ = build_dataset(BOS, "PTS")
    assert list(d.X.columns) == list(X_raw.columns)
    assert d.removed.empty
    assert len(d.checks) == 9
    assert d.params["n_candidatas_antes"] == d.params["n_candidatas_depois"]


def test_diagnose_preditivo_sem_regra_de_vazamento() -> None:
    d = diagnose(BOS, "PTS", "proximo_jogo", 5)
    assert not d.removed["Problema"].str.startswith("Vazamento").any()
    assert "PTS_M5" in d.X.columns
    assert d.params["n_obs"] == 69


@pytest.mark.parametrize("team", GROUP_TEAMS)
@pytest.mark.parametrize("target", TARGETS)
def test_diagnose_todos_os_alvos(team: str, target: str) -> None:
    for mode in ("mesmo_jogo", "proximo_jogo"):
        d = diagnose(team, target, mode, 5)
        assert d.X.shape[1] >= 5
        assert len(d.X) == len(d.y)
        assert d.X.notna().all().all()


def test_diagnose_cacheado() -> None:
    assert diagnose(NOP, "AST") is diagnose(NOP, "AST")


# ---------------------------------------------------------------- interface das técnicas

def test_make_ranking_ordem_e_top() -> None:
    variables = [f"V{i:02d}" for i in range(12)]
    scores = list(range(12))
    df = make_ranking(variables, scores, scores, ["c"] * 12, extra_cols={"Extra": scores})
    assert list(df.columns) == RANKING_COLUMNS + ["Extra"]
    assert df["Variável"].iloc[0] == "V11"
    assert df["Score"].is_monotonic_decreasing
    assert df["Posição"].tolist() == list(range(1, 13))
    assert df["Top"].tolist() == ["Top 3"] * 3 + ["Top 5"] * 2 + ["Top 10"] * 5 + ["—"] * 2


def test_make_ranking_empate_e_nan() -> None:
    df = make_ranking(["B", "A", "C"], [1, 1, np.nan], [1.0, 1.0, np.nan], ["x", "x", "y"])
    assert df["Variável"].tolist() == ["A", "B", "C"]


def test_top_k() -> None:
    df = make_ranking(["A", "B", "C"], [3, 2, 1], [3, 2, 1], ["x"] * 3)
    result = MethodResult("teste", df, "Valor", "Score")
    assert len(top_k(result, 2)) == 2
    assert len(top_k(result, 10)) == 3


def test_modulos_registrados() -> None:
    for key in METHOD_KEYS:
        module = get_module(key)
        assert module.KEY == key
        assert module.NAME and module.SHORT
        assert hasattr(module, "rank") and hasattr(module, "CRITERIA")
    with pytest.raises(ValueError):
        get_module("inexistente")


def test_run_method_usa_x_tratado(monkeypatch) -> None:
    captured = {}

    def fake_rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
        captured["cols"] = list(X.columns)
        df = make_ranking(list(X.columns), [0] * X.shape[1], [0] * X.shape[1], ["x"] * X.shape[1])
        return MethodResult("pearson", df, "v", "s")

    monkeypatch.setattr(get_module("pearson"), "rank", fake_rank)
    from selection import _run_method_cached
    _run_method_cached.cache_clear()
    result = run_method("pearson", BOS, "PTS")
    _run_method_cached.cache_clear()
    assert captured["cols"] == list(diagnose(BOS, "PTS").X.columns)
    assert len(result.ranking) == len(captured["cols"])


# ---------------------------------------------------------------- formatação

def test_formatacao() -> None:
    assert fmt_number(0.8714) == "0,871"
    assert fmt_number(np.inf) == "∞"
    assert fmt_number(None) == "—"
    assert fmt_pvalue(0.0001) == "< 0,001"
    assert fmt_pvalue(0.0344) == "0,034"
    assert fmt_pvalue(np.nan) == "—"


def test_df_to_html() -> None:
    df = pd.DataFrame({"Posição": [1, 2], "Variável": ["PTS", "AST"], "p-valor": [0.0001, 0.2],
                       "Valor": [0.87149, np.nan]})
    out = df_to_html(df)
    assert "tabela-padrao" in out
    assert "<th>Nome</th>" in out and "Pontos" in out
    assert "&lt; 0,001" in out and "0,200" in out
    assert "0,871" in out and "—" in out
    assert ">1<" in out


# ---------------------------------------------------------------- rotas

@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.mark.parametrize("path", ["/projeto3/", "/projeto3/metodologia"])
def test_paginas_p1(client, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "(vii) Seleção de Variáveis" in body
    assert "tabela-padrao" in body


@pytest.mark.parametrize(
    "path",
    ["/projeto3/selecao", "/projeto3/hibrido", "/projeto3/qualidade",
     "/projeto3/comparacao-times", "/projeto3/relatorio"],
)
def test_paginas_p4_existem(client, path: str) -> None:
    assert client.get(path).status_code == 200


@pytest.mark.parametrize(
    "path",
    ["/", "/descritiva", "/outliers", "/sintese", "/clustering", "/teoria", "/parte1"],
)
def test_paginas_antigas_continuam(client, path: str) -> None:
    assert client.get(path).status_code == 200
