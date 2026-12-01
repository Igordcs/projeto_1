"""Rotas das páginas de clustering (Pessoa 4)."""

from __future__ import annotations

import pytest

from app import create_app
from core.data import K_OPTIONS, TEAM_OPTIONS
from core.models import ALGORITHMS

_PAGINAS = ("/parte1", "/parte2", "/comparacao", "/parte3")


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def _html(response) -> str:
    return response.get_data(as_text=True)


def _assert_relatorio(response) -> None:
    assert response.status_code == 200
    corpo = _html(response)
    assert "Interpretação" in corpo
    assert "plotly" in corpo.lower()


@pytest.mark.parametrize("path", _PAGINAS)
def test_rotas_padrao(client, path: str) -> None:
    _assert_relatorio(client.get(path))


@pytest.mark.parametrize("time", TEAM_OPTIONS)
@pytest.mark.parametrize("k", K_OPTIONS)
def test_parte1_times_e_k(client, time: str, k: int) -> None:
    _assert_relatorio(client.get("/parte1", query_string={"time": time, "k": k}))


@pytest.mark.parametrize("algo", ["hierarchical", "dbscan", "gmm", "spectral"])
def test_parte2_algoritmos(client, algo: str) -> None:
    _assert_relatorio(client.get("/parte2", query_string={"algo": algo}))


@pytest.mark.parametrize(
    "query",
    [
        {"algo": "dbscan", "eps": 0.3, "min_samples": 20},
        {"algo": "dbscan", "eps": 4.0, "min_samples": 2},
    ],
)
def test_parte2_dbscan_extremos(client, query: dict) -> None:
    _assert_relatorio(client.get("/parte2", query_string=query))


@pytest.mark.parametrize("visao", ["times", "jogos"])
@pytest.mark.parametrize("algo", list(ALGORITHMS))
def test_parte3_visoes_e_algoritmos(client, visao: str, algo: str) -> None:
    _assert_relatorio(client.get("/parte3", query_string={"visao": visao, "algo": algo, "k": 3}))


@pytest.mark.parametrize(
    "path,query",
    [
        ("/parte1", {"k": 99}),
        ("/parte1", {"time": "xyz"}),
        ("/parte2", {"algo": "abc"}),
        ("/parte2", {"eps": "texto"}),
        ("/parte3", {"visao": "xyz", "algo": "abc", "k": "texto"}),
        ("/comparacao", {"k": 99, "time": "ninguém"}),
    ],
)
def test_parametros_invalidos_caem_no_padrao(client, path: str, query: dict) -> None:
    _assert_relatorio(client.get(path, query_string=query))
