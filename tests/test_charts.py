from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from core import charts
from core.charts import (
    CLUSTER_COLORS,
    TEAM_COLORS,
    algorithms_agreement_heatmap,
    algorithms_metrics_chart,
    bar_games_per_cluster,
    boxplot_by_cluster,
    cluster_name,
    dendrogram_chart,
    elbow_chart,
    gmm_bic_chart,
    histogram_feature,
    k_comparison,
    k_distance_chart,
    line_evolution,
    radar_profiles,
    scatter_clusters,
    scatter_pca,
    silhouette_bar,
    team_distribution_chart,
)
from core.data import FEATURES, get_all_games, get_group_games, get_team_profiles, scale_features

ALGO_NAMES = [
    "K-Means",
    "Hierarchical Clustering (Ward)",
    "DBSCAN",
    "Gaussian Mixture Model (GMM)",
    "Spectral Clustering",
]


def fake_labels(n: int, k: int = 3) -> np.ndarray:
    return np.random.default_rng(42).integers(1, k + 1, n)


def fake_profile_z(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    X, _ = scale_features(df, FEATURES)
    z = pd.DataFrame(X, columns=FEATURES)
    count_col = "Jogos" if "MATCHUP" in df.columns else "Times"
    rows = []
    for lbl in sorted(set(labels.tolist()) - {-1}):
        mask = labels == lbl
        row = {"Cluster": cluster_name(lbl), count_col: int(mask.sum()),
               "% do total": float(mask.mean() * 100)}
        row.update(z.loc[mask].mean().to_dict())
        rows.append(row)
    return pd.DataFrame(rows, columns=["Cluster", count_col, "% do total", *FEATURES])


def fake_team_distribution(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    names = [cluster_name(lbl) for lbl in labels]
    ct = pd.crosstab(df["TEAM_NAME"], pd.Series(names, name="Cluster", index=df.index))
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    pct.index.name = "TEAM_NAME"
    return pct


def fake_compare_k() -> pd.DataFrame:
    return pd.DataFrame({"K": [2, 3, 4], "Silhouette": [0.19, 0.16, 0.15],
                         "Inércia": [830.1, 727.8, 661.4], "BIC": [3102.8, 3201.0, 3319.6]})


def fake_compare_algorithms() -> pd.DataFrame:
    return pd.DataFrame({
        "Algoritmo": ALGO_NAMES,
        "Clusters encontrados": [3, 3, 2, 3, 3],
        "Silhouette": [0.16, 0.14, 0.15, 0.10, 0.15],
        "Davies-Bouldin": [1.75, 1.90, 1.03, 2.02, 1.78],
        "Calinski-Harabasz": [32.5, 28.2, 4.7, 20.3, 30.2],
        "% ruído": [0.0, 0.0, 29.33, 0.0, 0.0],
        "Maior cluster (% dos jogos)": [38.0, 36.0, 68.67, 49.33, 40.0],
    })


@pytest.fixture(scope="module")
def ambos() -> pd.DataFrame:
    return get_group_games("Ambos")


@pytest.fixture(scope="module")
def bos() -> pd.DataFrame:
    return get_group_games("Boston Celtics")


@pytest.fixture(scope="module")
def times() -> pd.DataFrame:
    return get_team_profiles()


def label_cases(n: int) -> dict[str, np.ndarray]:
    single = fake_labels(n, 2)
    single[0] = 3
    with_noise = fake_labels(n, 2)
    with_noise[::5] = -1
    return {
        "falsos_k3": fake_labels(n, 3),
        "um_cluster": np.ones(n, dtype=int),
        "tudo_ruido": -np.ones(n, dtype=int),
        "cluster_unitario": single,
        "com_ruido": with_noise,
    }


def assert_plotly_html(out) -> None:
    assert isinstance(out, str)
    assert out.strip()
    assert "plotly" in out.lower()


def assert_axes_titles(fig: go.Figure) -> None:
    assert fig.layout.title.text
    assert fig.layout.xaxis.title.text
    assert fig.layout.yaxis.title.text


def assert_standard_layout(fig: go.Figure) -> None:
    assert fig.layout.separators == ",."
    assert fig.layout.legend.title.text
    assert fig.layout.template.layout.paper_bgcolor is not None


def test_constantes_do_contrato():
    assert CLUSTER_COLORS == {1: "#0072B2", 2: "#E69F00", 3: "#009E73", 4: "#CC79A7",
                              5: "#56B4E9", 6: "#D55E00", -1: "#999999"}
    assert TEAM_COLORS == {"Boston Celtics": "#007A33", "New Orleans Pelicans": "#0C2340"}


def test_cluster_name():
    assert cluster_name(1) == "Cluster 1"
    assert cluster_name(np.int64(4)) == "Cluster 4"
    assert cluster_name(-1) == "Ruído"


def test_charts_nao_importa_pessoa_2():
    source = open(charts.__file__, encoding="utf-8").read()
    assert "core.models" not in source and "core.profiling" not in source


@pytest.mark.parametrize("view", ["ambos", "times"])
def test_scatter_clusters(view, request):
    df = request.getfixturevalue(view)
    for labels in label_cases(len(df)).values():
        assert_plotly_html(scatter_clusters(df, labels, "PTS", "AST", "Contexto"))
    fig = charts._build_scatter_clusters(df, fake_labels(len(df)), "REB", "FG3M", "Ambos, K = 3")
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert fig.layout.xaxis.title.text == "Rebotes (por jogo)"
    assert fig.layout.yaxis.title.text == "Cestas de 3 pontos convertidas (por jogo)"
    assert "Ambos, K = 3" in fig.layout.title.text


def test_scatter_simbolo_por_time_e_sigla(ambos, bos, times):
    fig = charts._build_scatter_clusters(ambos, fake_labels(len(ambos)))
    symbols = set()
    for tr in fig.data:
        sym = tr.marker.symbol
        if sym is not None and not isinstance(sym, str):
            symbols.update(sym)
    assert {"circle", "diamond"} <= symbols
    assert any(tr.name == "Boston Celtics" for tr in fig.data)

    fig_bos = charts._build_scatter_clusters(bos, fake_labels(len(bos)))
    assert not any(tr.name == "Boston Celtics" for tr in fig_bos.data)

    fig_t = charts._build_scatter_clusters(times, fake_labels(len(times)))
    texts = [t for tr in fig_t.data if tr.text is not None for t in tr.text]
    assert "BOS" in texts and "NOP" in texts


def test_scatter_cores_ordem_e_centroides(ambos):
    labels = label_cases(len(ambos))["com_ruido"]
    fig = charts._build_scatter_clusters(ambos, labels)
    legend = [tr.name for tr in fig.data if tr.showlegend is not False and tr.legendgroup != "times"]
    assert legend == ["Cluster 1", "Cluster 2", "Ruído"]
    colors = {tr.name: tr.marker.color for tr in fig.data if tr.name in legend}
    assert colors["Cluster 1"] == CLUSTER_COLORS[1] and colors["Ruído"] == CLUSTER_COLORS[-1]
    centroids = [tr for tr in fig.data if tr.name.startswith("Centroide")]
    assert len(centroids) == 2
    assert all(tr.marker.symbol == "x" for tr in centroids)


def test_scatter_hover_por_jogo_e_por_time(ambos, times):
    fig = charts._build_scatter_clusters(ambos, fake_labels(len(ambos)))
    tr = next(t for t in fig.data if t.customdata is not None)
    assert ":.2f" in tr.hovertemplate and "Pontos" in tr.hovertemplate
    row = tr.customdata[0]
    assert "/" in row[1] and len(row[1]) == 10
    assert "vs." in row[2] or "@" in row[2]
    fig_t = charts._build_scatter_clusters(times, fake_labels(len(times)))
    tr_t = next(t for t in fig_t.data if t.customdata is not None)
    assert tr_t.customdata[0][0] in set(times["TEAM_NAME"])


def test_scatter_variavel_invalida_usa_padrao(ambos):
    fig = charts._build_scatter_clusters(ambos, fake_labels(len(ambos)), "XYZ", "ABC")
    assert fig.layout.xaxis.title.text == "Pontos (por jogo)"
    assert fig.layout.yaxis.title.text == "Assistências (por jogo)"


@pytest.mark.parametrize("view", ["ambos", "times"])
def test_scatter_pca(view, request):
    df = request.getfixturevalue(view)
    for labels in label_cases(len(df)).values():
        assert_plotly_html(scatter_pca(df, labels, "ctx"))
    fig = charts._build_scatter_pca(df, fake_labels(len(df)))
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert "variância explicada" in fig.layout.xaxis.title.text
    assert fig.layout.xaxis.title.text.startswith("Componente principal 1")


@pytest.mark.parametrize("view", ["ambos", "times"])
def test_boxplot_by_cluster(view, request):
    df = request.getfixturevalue(view)
    for labels in label_cases(len(df)).values():
        assert_plotly_html(boxplot_by_cluster(df, labels, "PTS"))
    fig = charts._build_boxplot_by_cluster(df, fake_labels(len(df)), "BLK")
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert fig.layout.yaxis.title.text == "Tocos (bloqueios) (por jogo)"
    assert all(tr.boxmean is True and tr.boxpoints == "outliers" for tr in fig.data)
    assert any("1,5 × IQR" in (a.text or "") for a in fig.layout.annotations)


@pytest.mark.parametrize("view", ["ambos", "times"])
def test_radar_profiles(view, request):
    df = request.getfixturevalue(view)
    for labels in label_cases(len(df)).values():
        assert_plotly_html(radar_profiles(fake_profile_z(df, labels)))
    fig = charts._build_radar_profiles(fake_profile_z(df, fake_labels(len(df))))
    assert fig.layout.title.text
    assert_standard_layout(fig)
    clusters = [tr for tr in fig.data if tr.name.startswith("Cluster")]
    assert [tr.name for tr in clusters] == ["Cluster 1", "Cluster 2", "Cluster 3"]
    assert all(tr.fill == "toself" and "rgba" in tr.fillcolor for tr in clusters)
    assert "Pontos" in clusters[0].theta
    assert any(tr.name == "Média geral (z = 0)" for tr in fig.data)
    assert any("z-score" in (a.text or "") for a in fig.layout.annotations)
    lo, hi = fig.layout.polar.radialaxis.range
    assert lo < 0 < hi


def test_radar_vazio():
    assert_plotly_html(radar_profiles(pd.DataFrame()))
    assert_plotly_html(radar_profiles(pd.DataFrame(columns=["Cluster", "Jogos", "% do total", *FEATURES])))


@pytest.mark.parametrize("view", ["ambos", "times"])
def test_histogram_feature(view, request):
    df = request.getfixturevalue(view)
    assert_plotly_html(histogram_feature(df, "PTS"))
    for labels in label_cases(len(df)).values():
        assert_plotly_html(histogram_feature(df, "AST", labels))
    fig = charts._build_histogram_feature(df, "PTS", fake_labels(len(df)))
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert fig.layout.barmode == "overlay"
    hist = [tr for tr in fig.data if isinstance(tr, go.Histogram)]
    assert all(tr.opacity == 0.6 for tr in hist)
    unit = "jogos" if view == "ambos" else "times"
    assert fig.layout.yaxis.title.text == f"Número de {unit}"
    fig0 = charts._build_histogram_feature(df, "PTS")
    assert any(sh.line.dash == "dash" for sh in fig0.layout.shapes)


def test_line_evolution(ambos, times):
    for labels in label_cases(len(ambos)).values():
        assert_plotly_html(line_evolution(ambos, labels))
    fig = charts._build_line_evolution(ambos, fake_labels(len(ambos)))
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    x = list(fig.data[0].x)
    assert x[0] == "Out/2025" and x[-1] == "Mar/2026"
    total = np.sum([np.asarray(tr.y, dtype=float) for tr in fig.data], axis=0)
    assert np.allclose(total, 100.0)
    assert "customdata" in fig.data[0].hovertemplate


def test_line_evolution_visao_por_time(times):
    out = line_evolution(times, fake_labels(len(times)))
    assert isinstance(out, str) and "apenas na visão por jogo" in out
    assert charts._build_line_evolution(times, fake_labels(len(times))) is None


def test_bar_games_per_cluster(ambos):
    for labels in label_cases(len(ambos)).values():
        assert_plotly_html(bar_games_per_cluster(labels))
    assert_plotly_html(bar_games_per_cluster(np.array([], dtype=int)))
    labels = fake_labels(30)
    fig = charts._build_bar_games_per_cluster(labels, "times")
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert fig.layout.yaxis.title.text == "Número de times"
    assert sum(tr.y[0] for tr in fig.data) == 30
    assert "% do total" in fig.data[0].hovertemplate


@pytest.mark.parametrize("view", ["ambos", "times"])
def test_k_comparison(view, request):
    df = request.getfixturevalue(view)
    n = len(df)
    labels_by_k = {k: fake_labels(n, k) for k in (2, 3, 4)}
    sil = {2: 0.19, 3: 0.31, 4: None}
    assert_plotly_html(k_comparison(df, labels_by_k, sil))
    cases = label_cases(n)
    assert_plotly_html(k_comparison(df, {2: cases["um_cluster"], 3: cases["tudo_ruido"]}, {}))
    assert_plotly_html(k_comparison(df, {}, {}))
    fig = charts._build_k_comparison(df, labels_by_k, sil)
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    panel_titles = [a.text for a in fig.layout.annotations]
    assert "K = 3 — Silhouette = 0,31 (maior)" in panel_titles
    assert "K = 4 — Silhouette = n/d" in panel_titles
    assert fig.layout.xaxis3.title.text


def test_silhouette_bar():
    fig = charts._build_silhouette_bar(fake_compare_k())
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    best = next(tr for tr in fig.data if tr.name == "Maior Silhouette")
    assert list(best.x) == ["K = 2"] and list(best.text) == ["0,19"]
    algos = fake_compare_algorithms()
    algos.loc[2, "Silhouette"] = np.nan
    fig2 = charts._build_silhouette_bar(algos, "Algoritmo")
    assert_axes_titles(fig2)
    assert fig2.layout.xaxis.title.text == "Algoritmo"
    assert_plotly_html(silhouette_bar(algos, "Algoritmo"))
    assert_plotly_html(silhouette_bar(pd.DataFrame()))
    assert_plotly_html(silhouette_bar(pd.DataFrame({"K": [2], "Silhouette": [None]})))


def test_elbow_chart():
    table = pd.DataFrame({"K": range(1, 11), "Inércia": np.linspace(1050, 400, 10)})
    assert_plotly_html(elbow_chart(table))
    assert_plotly_html(elbow_chart(pd.DataFrame()))
    fig = charts._build_elbow_chart(table)
    assert_axes_titles(fig)
    assert_standard_layout(fig)


def test_k_distance_chart():
    d = np.sort(np.random.default_rng(42).gamma(2, 0.7, 150))
    assert_plotly_html(k_distance_chart(d, 1.23))
    assert_plotly_html(k_distance_chart(np.array([]), 1.0))
    fig = charts._build_k_distance_chart(d, 1.23)
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert any("ε escolhido = 1,23" in (a.text or "") for a in fig.layout.annotations)
    assert any(tr.line.dash == "dash" for tr in fig.data)


@pytest.mark.parametrize("view", ["ambos", "times"])
def test_dendrogram_chart(view, request):
    df = request.getfixturevalue(view)
    assert_plotly_html(dendrogram_chart(df))
    fig = charts._build_dendrogram_chart(df, max_leaves=60)
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert fig.layout.yaxis.title.text == "Distância de ligação (Ward)"
    if view == "ambos":
        assert "truncado" in fig.layout.title.text
        assert len(fig.layout.xaxis.ticktext) == 60
    else:
        assert "truncado" not in fig.layout.title.text
        assert set(fig.layout.xaxis.ticktext) == set(df["TEAM_ABBR"])


def test_dendrogram_poucas_linhas(times):
    assert_plotly_html(dendrogram_chart(times.head(2)))
    assert_plotly_html(dendrogram_chart(times.head(1)))


def test_gmm_bic_chart():
    table = fake_compare_k()[["K", "Silhouette", "BIC"]]
    assert_plotly_html(gmm_bic_chart(table))
    assert_plotly_html(gmm_bic_chart(pd.DataFrame()))
    fig = charts._build_gmm_bic_chart(table)
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert "menor é melhor" in fig.layout.title.text
    assert any(tr.name == "Menor BIC (K = 2)" for tr in fig.data)


def test_algorithms_metrics_chart():
    table = fake_compare_algorithms()
    assert_plotly_html(algorithms_metrics_chart(table))
    table_nan = table.copy()
    table_nan.loc[2, ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"]] = np.nan
    assert_plotly_html(algorithms_metrics_chart(table_nan))
    assert_plotly_html(algorithms_metrics_chart(pd.DataFrame()))
    fig = charts._build_algorithms_metrics_chart(table)
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    subtitles = [a.text for a in fig.layout.annotations]
    assert "Silhouette (↑ maior é melhor)" in subtitles
    assert "Davies-Bouldin (↓ menor é melhor)" in subtitles
    assert "Calinski-Harabasz (↑ maior é melhor)" in subtitles
    starred = [tr.name for tr in fig.data if tr.text and "★" in tr.text[0]]
    assert starred == ["K-Means", "DBSCAN", "K-Means"]


def test_algorithms_agreement_heatmap(ambos):
    n = len(ambos)
    labels = {name: fake_labels(n, 3) for name in ALGO_NAMES}
    labels["DBSCAN"] = label_cases(n)["tudo_ruido"]
    assert_plotly_html(algorithms_agreement_heatmap(labels))
    assert_plotly_html(algorithms_agreement_heatmap({}))
    fig = charts._build_algorithms_agreement_heatmap(labels)
    assert_axes_titles(fig)
    assert fig.layout.title.text == "Concordância entre algoritmos (Adjusted Rand Index)"
    z = np.asarray(fig.data[0].z, dtype=float)
    assert z.shape == (5, 5)
    assert np.allclose(np.diag(z), 1.0) and np.allclose(z, z.T)
    assert fig.data[0].zmin == 0 and fig.data[0].zmax == 1
    assert fig.data[0].texttemplate == "%{z:.2f}"
    with pytest.raises(ValueError):
        algorithms_agreement_heatmap({"A": np.ones(3), "B": np.ones(4)})


def test_team_distribution_chart(ambos, times):
    games = get_all_games()
    labels = fake_labels(len(games))
    dist = fake_team_distribution(games, labels)
    assert_plotly_html(team_distribution_chart(dist))
    assert_plotly_html(team_distribution_chart(dist.reset_index()))
    assert_plotly_html(team_distribution_chart(fake_team_distribution(ambos, label_cases(len(ambos))["com_ruido"])))
    assert_plotly_html(team_distribution_chart(fake_team_distribution(times, fake_labels(len(times)))))
    assert_plotly_html(team_distribution_chart(pd.DataFrame()))
    fig = charts._build_team_distribution_chart(dist)
    assert_axes_titles(fig)
    assert_standard_layout(fig)
    assert fig.layout.barmode == "stack"
    assert [tr.name for tr in fig.data] == ["Cluster 1", "Cluster 2", "Cluster 3"]
    assert len(fig.data[0].y) == 30
    assert any("<b>Boston Celtics</b>" == t for t in fig.layout.yaxis.ticktext)


def test_integracao_com_modelos_reais(ambos):
    models = pytest.importorskip("core.models")
    profiling = pytest.importorskip("core.profiling")
    try:
        res = models.run_clustering(ambos, algorithm="kmeans", k=3)
    except NotImplementedError:
        pytest.skip("core.models ainda é stub")
    labels = res.labels
    assert_plotly_html(scatter_clusters(ambos, labels))
    assert_plotly_html(radar_profiles(profiling.cluster_profile_z(ambos, labels)))
    assert_plotly_html(team_distribution_chart(profiling.team_distribution(ambos, labels)))
    table_k = models.compare_k(ambos, "kmeans")
    assert_plotly_html(silhouette_bar(table_k))
    assert_plotly_html(elbow_chart(models.elbow_curve(ambos)))
    assert_plotly_html(algorithms_metrics_chart(models.compare_algorithms(ambos)))
    assert_plotly_html(algorithms_agreement_heatmap(models.all_labels(ambos)))
    db = models.run_clustering(ambos, algorithm="dbscan")
    assert_plotly_html(scatter_pca(ambos, db.labels))
    assert_plotly_html(
        k_distance_chart(models.k_distance_curve(ambos, db.params["min_samples"]), db.params["eps"])
    )
