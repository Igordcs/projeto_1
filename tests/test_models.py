"""Testes automatizados dos algoritmos, métricas, perfis e justificativas (Pessoa 2)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from content.justificativas import HYPERPARAMS, PREPROCESSING_TEXT
from core.data import (
    FEATURES,
    FEATURE_LABELS,
    K_OPTIONS,
    get_all_games,
    get_group_games,
    get_team_profiles,
    scale_features,
)
from core.models import (
    ALGORITHMS,
    ClusterResult,
    all_labels,
    compare_algorithms,
    compare_k,
    elbow_curve,
    k_distance_curve,
    run_clustering,
    suggest_dbscan_params,
)
from core.profiling import (
    CLUSTER_COLORS,
    cluster_profile,
    cluster_profile_z,
    describe_by_cluster,
    highlight_clusters,
    name_clusters,
    team_distribution,
)


@pytest.fixture(scope="module")
def datasets() -> dict[str, pd.DataFrame]:
    return {
        "Ambos": get_group_games("Ambos"),
        "BOS": get_group_games("Boston Celtics"),
        "NOP": get_group_games("New Orleans Pelicans"),
        "30_times": get_team_profiles(),
    }


@pytest.fixture(scope="module")
def all_games_df() -> pd.DataFrame:
    return get_all_games()


@pytest.mark.parametrize("algo", list(ALGORITHMS.keys()))
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("ds_key", ["Ambos", "BOS", "NOP", "30_times"])
def test_all_algorithms_contract_determinism_and_renumbering(
    datasets: dict[str, pd.DataFrame], algo: str, k: int, ds_key: str
) -> None:
    """Testa 5 algoritmos x K in {2,3,4} x 4 conjuntos: rótulos, determinismo e renumeração por PTS."""
    df = datasets[ds_key]
    res1 = run_clustering(df, algorithm=algo, k=k)
    res2 = run_clustering(df, algorithm=algo, k=k)

    assert isinstance(res1, ClusterResult)
    assert res1.algorithm == algo
    assert len(res1.labels) == len(df)
    assert np.array_equal(res1.labels, res2.labels)
    assert res1.n_clusters == res2.n_clusters
    assert res1.silhouette == res2.silhouette

    unique_labels = set(int(v) for v in np.unique(res1.labels))
    if algo == "dbscan":
        allowed = {-1} | set(range(1, res1.n_clusters + 1))
        assert unique_labels <= allowed
        assert {"eps", "min_samples", "n_noise", "pct_noise"} <= set(res1.extra.keys())
    else:
        assert unique_labels <= set(range(1, k + 1))
        assert res1.n_clusters <= k
        assert -1 not in unique_labels

    # Verifica campos extra obrigatórios por algoritmo
    if algo == "kmeans":
        assert {"inertia", "n_iter", "centroids"} <= set(res1.extra.keys())
        centroids = res1.extra["centroids"]
        assert isinstance(centroids, pd.DataFrame)
        assert list(centroids.columns) == FEATURES
        assert len(centroids) == res1.n_clusters
    elif algo == "hierarchical":
        assert "linkage_matrix" in res1.extra
        assert res1.extra["linkage_matrix"].shape == (len(df) - 1, 4)
    elif algo == "gmm":
        assert {"bic", "aic", "proba"} <= set(res1.extra.keys())
        assert res1.extra["proba"].shape == (len(df), k)
    elif algo == "spectral":
        assert {"affinity", "n_neighbors"} <= set(res1.extra.keys())

    # Verifica renumeração: média de PTS do Cluster 1 >= Cluster 2 >= ...
    valid_clusters = sorted(lbl for lbl in unique_labels if lbl != -1)
    if len(valid_clusters) >= 2:
        pts_means = [float(df.loc[res1.labels == c, "PTS"].mean()) for c in valid_clusters]
        for a, b in zip(pts_means, pts_means[1:]):
            assert a >= b - 1e-9


@pytest.mark.parametrize("algo", ["kmeans", "hierarchical", "gmm", "spectral"])
@pytest.mark.parametrize("k", K_OPTIONS)
def test_all_k_options_including_5_6_and_all_games(
    datasets: dict[str, pd.DataFrame],
    all_games_df: pd.DataFrame,
    algo: str,
    k: int,
) -> None:
    """Garante execução sem erro para K = 2..6 em todos os conjuntos (inclusive 2238 jogos)."""
    for df in [*datasets.values(), all_games_df]:
        res = run_clustering(df, algorithm=algo, k=k)
        assert len(res.labels) == len(df)
        assert res.n_clusters >= 1


def test_dbscan_all_games_and_cache_speed(all_games_df: pd.DataFrame) -> None:
    """Garante que DBSCAN roda nos 2238 jogos e que chamadas subsequentes ficam < 2 s."""
    res1 = run_clustering(all_games_df, algorithm="dbscan")
    assert len(res1.labels) == len(all_games_df)

    t0 = time.perf_counter()
    res2 = run_clustering(all_games_df, algorithm="dbscan")
    km = run_clustering(all_games_df, algorithm="kmeans", k=3)
    elapsed = time.perf_counter() - t0
    assert np.array_equal(res1.labels, res2.labels)
    assert len(km.labels) == len(all_games_df)
    assert elapsed < 2.0


def test_dbscan_edge_cases_all_noise_and_single_cluster(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """DBSCAN com eps=0.3/min_samples=20 (tudo ruído) e eps=4.0/min_samples=2 (1 cluster)."""
    for df in datasets.values():
        res_noise = run_clustering(df, algorithm="dbscan", eps=0.3, min_samples=20)
        assert len(res_noise.labels) == len(df)
        assert res_noise.n_clusters == 0
        assert int(np.sum(res_noise.labels == -1)) == len(df)
        assert res_noise.silhouette is None

        # Perfil e destaques não devem quebrar mesmo com 100% ruído
        prof = cluster_profile(df, res_noise.labels)
        assert list(prof["Cluster"]) == ["Ruído"]
        assert np.isclose(prof["% do total"].sum(), 100.0)
        hl = highlight_clusters(df, res_noise.labels)
        assert len(hl) == 6

        res_single = run_clustering(df, algorithm="dbscan", eps=4.0, min_samples=2)
        assert len(res_single.labels) == len(df)
        if res_single.n_clusters < 2:
            assert res_single.silhouette is None

    # Testa explicitamente eps muito alto onde garante exatamente 1 cluster
    df_ambos = datasets["Ambos"]
    res_one = run_clustering(df_ambos, algorithm="dbscan", eps=10.0, min_samples=2)
    assert res_one.n_clusters == 1
    assert res_one.silhouette is None


def test_compare_k_exact_columns_and_dbscan_error(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Verifica colunas exatas de compare_k por algoritmo e ValueError no DBSCAN."""
    df = datasets["Ambos"]

    km_tbl = compare_k(df, "kmeans", ks=(2, 3, 4))
    assert list(km_tbl.columns) == ["K", "Silhouette", "Inércia"]
    assert list(km_tbl["K"]) == [2, 3, 4]

    gmm_tbl = compare_k(df, "gmm", ks=(2, 3, 4))
    assert list(gmm_tbl.columns) == ["K", "Silhouette", "BIC"]
    assert list(gmm_tbl["K"]) == [2, 3, 4]

    for algo in ("hierarchical", "spectral"):
        tbl = compare_k(df, algo, ks=(2, 3, 4))
        assert list(tbl.columns) == ["K", "Silhouette"]
        assert list(tbl["K"]) == [2, 3, 4]

    with pytest.raises(ValueError):
        compare_k(df, "dbscan", ks=(2, 3, 4))


def test_compare_algorithms_and_all_labels(datasets: dict[str, pd.DataFrame]) -> None:
    """Verifica colunas exatas de compare_algorithms e chaves de all_labels."""
    df = datasets["Ambos"]
    comp = compare_algorithms(df, k=3)
    expected_cols = [
        "Algoritmo",
        "Clusters encontrados",
        "Silhouette",
        "Davies-Bouldin",
        "Calinski-Harabasz",
        "% ruído",
        "Maior cluster (% dos jogos)",
    ]
    assert list(comp.columns) == expected_cols
    assert list(comp["Algoritmo"]) == list(ALGORITHMS.values())

    lbls = all_labels(df, k=3)
    assert list(lbls.keys()) == list(ALGORITHMS.values())
    for arr in lbls.values():
        assert len(arr) == len(df)


def test_elbow_curve_k_distance_and_suggest_dbscan(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Verifica curva do cotovelo, curva k-distância e sugestão de parâmetros DBSCAN."""
    df = datasets["Ambos"]
    ec = elbow_curve(df)
    assert list(ec.columns) == ["K", "Inércia"]
    assert list(ec["K"]) == list(range(1, 11))
    # Inércia deve ser não-crescente com o aumento de K
    inertias = ec["Inércia"].to_numpy()
    assert np.all(inertias[:-1] >= inertias[1:] - 1e-6)

    kd = k_distance_curve(df, min_samples=5)
    assert len(kd) == len(df)
    assert np.all(kd[:-1] <= kd[1:] + 1e-12)

    X_scaled, _ = scale_features(df, FEATURES)
    params = suggest_dbscan_params(X_scaled)
    assert set(params.keys()) == {"eps", "min_samples"}
    assert 0.3 <= params["eps"] <= 4.0
    assert 2 <= params["min_samples"] <= 20


def test_profiling_functions_games_and_teams_views(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Verifica cluster_profile, cluster_profile_z, highlight_clusters, name_clusters,
    describe_by_cluster e team_distribution nas visões por jogo e por time."""
    expected_highlights = [
        "Maior pontuação",
        "Maior número de assistências",
        "Maior número de rebotes",
        "Maior número de cestas de 3 pontos",
        "Maior número de faltas",
        "Características equilibradas",
    ]
    expected_hl_cols = [
        "Destaque",
        "Cluster",
        "Variável",
        "Média no cluster",
        "Média geral",
        "Diferença (%)",
    ]

    # Visão por jogo (Ambos)
    df_games = datasets["Ambos"]
    res_g = run_clustering(df_games, algorithm="kmeans", k=3)

    prof_g = cluster_profile(df_games, res_g.labels)
    assert list(prof_g.columns) == ["Cluster", "Jogos", "% do total", *FEATURES]
    assert np.isclose(prof_g["% do total"].sum(), 100.0)
    assert int(prof_g["Jogos"].sum()) == len(df_games)

    prof_gz = cluster_profile_z(df_games, res_g.labels)
    assert "Ruído" not in list(prof_gz["Cluster"])
    assert list(prof_gz.columns) == ["Cluster", "Jogos", "% do total", *FEATURES]

    hl_g = highlight_clusters(df_games, res_g.labels)
    assert len(hl_g) == 6
    assert list(hl_g.columns) == expected_hl_cols
    assert list(hl_g["Destaque"]) == expected_highlights
    assert hl_g.iloc[5]["Variável"] == "Todas"
    assert hl_g.iloc[0]["Variável"] == FEATURE_LABELS["PTS"]

    names_g = name_clusters(df_games, res_g.labels)
    assert set(names_g.keys()) == {1, 2, 3}
    for cid, info in names_g.items():
        assert set(info.keys()) == {"nome", "descricao", "cor"}
        assert info["cor"] == CLUSTER_COLORS[cid]
        assert info["nome"].startswith("Jogos")
        assert len(info["descricao"]) > 10

    desc_g = describe_by_cluster(df_games, res_g.labels, "PTS")
    assert list(desc_g.columns) == [
        "Cluster",
        "n",
        "Média",
        "Mediana",
        "Desvio-padrão",
        "Mínimo",
        "Q1",
        "Q3",
        "Máximo",
        "IQR",
    ]
    assert np.allclose(desc_g["IQR"], desc_g["Q3"] - desc_g["Q1"])

    dist_g = team_distribution(df_games, res_g.labels)
    assert list(dist_g.index) == ["Boston Celtics", "New Orleans Pelicans"]
    assert list(dist_g.columns) == ["Cluster 1", "Cluster 2", "Cluster 3"]
    assert np.allclose(dist_g.sum(axis=1), 100.0)

    # Visão por time (30 times)
    df_teams = datasets["30_times"]
    res_t = run_clustering(df_teams, algorithm="kmeans", k=3)
    prof_t = cluster_profile(df_teams, res_t.labels)
    assert list(prof_t.columns) == ["Cluster", "Times", "% do total", *FEATURES]
    assert np.isclose(prof_t["% do total"].sum(), 100.0)
    assert int(prof_t["Times"].sum()) == 30

    names_t = name_clusters(df_teams, res_t.labels)
    for info in names_t.values():
        assert info["nome"].startswith("Times")


def test_justificativas_content() -> None:
    """Verifica estrutura de HYPERPARAMS para os 5 algoritmos e PREPROCESSING_TEXT."""
    assert set(HYPERPARAMS.keys()) == set(ALGORITHMS.keys())
    for algo, items in HYPERPARAMS.items():
        assert isinstance(items, list) and len(items) >= 3
        for row in items:
            assert set(row.keys()) == {"Parâmetro", "Valor", "Justificativa"}
            assert row["Parâmetro"] and row["Valor"] and row["Justificativa"]

    km_params = {row["Parâmetro"] for row in HYPERPARAMS["kmeans"]}
    assert {"n_clusters", "init", "n_init", "max_iter", "random_state"} <= km_params
    assert isinstance(PREPROCESSING_TEXT, str) and "<p>" in PREPROCESSING_TEXT

