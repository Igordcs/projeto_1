from __future__ import annotations

import html
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import charts
from core.data import (
    FEATURES,
    RANDOM_STATE,
    get_all_games,
    get_group_games,
    get_team_profiles,
    scale_features,
)

try:
    from core import models, profiling
except ImportError:
    models = profiling = None

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
USED_FAKE: set[str] = set()


def _fake_labels(n: int, k: int) -> np.ndarray:
    return np.random.default_rng(RANDOM_STATE).integers(1, k + 1, n)


def _p2(what: str, fn, fallback):
    try:
        if models is None:
            raise NotImplementedError
        return fn()
    except NotImplementedError:
        USED_FAKE.add(what)
        return fallback()


def _labels(df: pd.DataFrame, algo: str, k: int) -> np.ndarray:
    return _p2(
        "rótulos",
        lambda: models.run_clustering(df, algorithm=algo, k=k).labels,
        lambda: _fake_labels(len(df), k),
    )


def _silhouette(df: pd.DataFrame, labels: np.ndarray) -> float | None:
    X, _ = scale_features(df, FEATURES)
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        return None
    return float(silhouette_score(X[mask], labels[mask]))


def _compare_k(df: pd.DataFrame, algo: str) -> pd.DataFrame:
    def fallback():
        rows = []
        for k in (2, 3, 4):
            rows.append({"K": k, "Silhouette": _silhouette(df, _fake_labels(len(df), k))})
        return pd.DataFrame(rows)

    return _p2("compare_k", lambda: models.compare_k(df, algo), fallback)


def _profile_z(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    def fallback():
        X, _ = scale_features(df, FEATURES)
        z = pd.DataFrame(X, columns=FEATURES)
        rows = []
        for lbl in sorted(set(labels.tolist()) - {-1}):
            mask = labels == lbl
            row = {"Cluster": charts.cluster_name(lbl), "Jogos": int(mask.sum()),
                   "% do total": mask.mean() * 100}
            row.update(z.loc[mask].mean().to_dict())
            rows.append(row)
        return pd.DataFrame(rows)

    return _p2("cluster_profile_z", lambda: profiling.cluster_profile_z(df, labels), fallback)


def _team_distribution(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    def fallback():
        names = [charts.cluster_name(lbl) for lbl in labels]
        ct = pd.crosstab(df["TEAM_NAME"], pd.Series(names, name="Cluster"))
        return ct.div(ct.sum(axis=1), axis=0) * 100

    return _p2("team_distribution", lambda: profiling.team_distribution(df, labels), fallback)


def _scenario_charts(df: pd.DataFrame, ctx: str, algo: str, k: int, unit: str) -> list[tuple[str, str]]:
    labels = _labels(df, algo, k)
    items: list[tuple[str, str]] = []
    add = items.append

    add(("scatter_clusters(x='PTS', y='AST')", charts.scatter_clusters(df, labels, "PTS", "AST", ctx)))
    add(("scatter_clusters(x='REB', y='FG3M')", charts.scatter_clusters(df, labels, "REB", "FG3M", ctx)))
    add(("scatter_pca", charts.scatter_pca(df, labels, ctx)))
    add(("boxplot_by_cluster(feature='PTS')", charts.boxplot_by_cluster(df, labels, "PTS")))
    add(("radar_profiles(cluster_profile_z)", charts.radar_profiles(_profile_z(df, labels))))
    add(("histogram_feature('PTS')", charts.histogram_feature(df, "PTS")))
    add(("histogram_feature('AST', labels)", charts.histogram_feature(df, "AST", labels)))
    add(("line_evolution", charts.line_evolution(df, labels)))
    add((f"bar_games_per_cluster(unit='{unit}')", charts.bar_games_per_cluster(labels, unit)))

    algo_k = "kmeans" if algo == "dbscan" else algo
    labels_by_k = {kk: _labels(df, algo_k, kk) for kk in (2, 3, 4)}
    table_k = _compare_k(df, algo_k)
    sil = dict(zip(table_k["K"].astype(int), table_k["Silhouette"]))
    add((f"k_comparison ({algo_k})", charts.k_comparison(df, labels_by_k, sil)))
    add((f"silhouette_bar(compare_k('{algo_k}'))", charts.silhouette_bar(table_k)))

    elbow = _p2("elbow_curve", lambda: models.elbow_curve(df), lambda: pd.DataFrame())
    add(("elbow_chart", charts.elbow_chart(elbow)))

    def k_dist():
        params = models.run_clustering(df, algorithm="dbscan").params
        return models.k_distance_curve(df, params["min_samples"]), params["eps"]

    distances, eps = _p2("k_distance_curve", k_dist, lambda: (np.array([]), None))
    add(("k_distance_chart", charts.k_distance_chart(distances, eps)))
    add(("dendrogram_chart", charts.dendrogram_chart(df)))
    bic = _p2("compare_k(gmm)", lambda: models.compare_k(df, "gmm"), lambda: pd.DataFrame())
    add(("gmm_bic_chart", charts.gmm_bic_chart(bic)))

    table_algos = _p2(
        "compare_algorithms",
        lambda: models.compare_algorithms(df, k=k),
        lambda: pd.DataFrame(),
    )
    add(("algorithms_metrics_chart", charts.algorithms_metrics_chart(table_algos)))
    add(("silhouette_bar(compare_algorithms, x_col='Algoritmo')",
         charts.silhouette_bar(table_algos, "Algoritmo")))
    labels_by_algo = _p2(
        "all_labels",
        lambda: models.all_labels(df, k=k),
        lambda: {name: _fake_labels(len(df), k) for name in
                 ("K-Means", "Hierarchical Clustering (Ward)", "DBSCAN",
                  "Gaussian Mixture Model (GMM)", "Spectral Clustering")},
    )
    add(("algorithms_agreement_heatmap", charts.algorithms_agreement_heatmap(labels_by_algo)))
    add(("team_distribution_chart", charts.team_distribution_chart(_team_distribution(df, labels))))
    return items


def _parte3_jogos() -> list[tuple[str, str]]:
    df = get_all_games()
    labels = _labels(df, "kmeans", 3)
    ctx = "Todos os times (2238 jogos), K-Means, K = 3"
    return [
        ("line_evolution", charts.line_evolution(df, labels)),
        ("team_distribution_chart", charts.team_distribution_chart(_team_distribution(df, labels))),
        ("scatter_pca", charts.scatter_pca(df, labels, ctx)),
        ("bar_games_per_cluster", charts.bar_games_per_cluster(labels, "jogos")),
    ]


def _edge_cases() -> list[tuple[str, str]]:
    df = get_group_games("Ambos")
    teams = get_team_profiles()
    n = len(df)
    one = np.ones(n, dtype=int)
    noise = -np.ones(n, dtype=int)
    single = _fake_labels(n, 2)
    single[0] = 3
    return [
        ("scatter_clusters — 1 cluster só", charts.scatter_clusters(df, one, title_context="1 cluster")),
        ("scatter_pca — tudo Ruído", charts.scatter_pca(df, noise, "todos os pontos em Ruído")),
        ("boxplot_by_cluster — cluster de 1 elemento", charts.boxplot_by_cluster(df, single, "PTS")),
        ("radar_profiles — sem clusters válidos", charts.radar_profiles(pd.DataFrame())),
        ("bar_games_per_cluster — tudo Ruído", charts.bar_games_per_cluster(noise)),
        ("k_comparison — Silhouette indefinida", charts.k_comparison(df, {2: one, 3: single}, {2: None, 3: 0.05})),
        ("line_evolution — visão por time (aviso)", charts.line_evolution(teams, np.ones(len(teams), int))),
        ("algorithms_agreement_heatmap — rótulos iguais", charts.algorithms_agreement_heatmap({"A": one, "B": one})),
    ]


def _section(sec_id: str, title: str, items: list[tuple[str, str]]) -> str:
    cards = "\n".join(
        f'<div class="card"><h3><code>{html.escape(name)}</code></h3>{div}</div>'
        for name, div in items
    )
    return f'<section id="{sec_id}"><h2>{html.escape(title)}</h2>{cards}</section>'


def build_gallery() -> str:
    scenarios = [
        ("ambos-k3", "Ambos os times (150 jogos) — K-Means, K = 3",
         get_group_games("Ambos"), "kmeans", 3, "jogos"),
        ("bos-k2", "Boston Celtics (74 jogos) — K-Means, K = 2",
         get_group_games("Boston Celtics"), "kmeans", 2, "jogos"),
        ("nop-k4", "New Orleans Pelicans (76 jogos) — K-Means, K = 4",
         get_group_games("New Orleans Pelicans"), "kmeans", 4, "jogos"),
        ("times-k3", "Parte 3 — 30 times (média por jogo) — K-Means, K = 3",
         get_team_profiles(), "kmeans", 3, "times"),
        ("dbscan", "Ambos os times — DBSCAN (parâmetros sugeridos, com ruído)",
         get_group_games("Ambos"), "dbscan", 3, "jogos"),
    ]
    sections = []
    toc = []
    for sec_id, title, df, algo, k, unit in scenarios:
        t0 = time.perf_counter()
        sections.append(_section(sec_id, title, _scenario_charts(df, title, algo, k, unit)))
        toc.append((sec_id, title))
        print(f"  ok  {title}  ({time.perf_counter() - t0:.1f} s)")
    for sec_id, title, fn in (
        ("p3-jogos", "Parte 3 — visão por jogo (2238 jogos) — K-Means, K = 3", _parte3_jogos),
        ("limites", "Casos-limite (robustez)", _edge_cases),
    ):
        t0 = time.perf_counter()
        sections.append(_section(sec_id, title, fn()))
        toc.append((sec_id, title))
        print(f"  ok  {title}  ({time.perf_counter() - t0:.1f} s)")

    origem = (
        "rótulos FALSOS (core.models ainda é stub em: " + ", ".join(sorted(USED_FAKE)) + ")"
        if USED_FAKE else "rótulos REAIS de core.models / core.profiling (Pessoa 2)"
    )
    toc_html = "".join(f'<li><a href="#{i}">{html.escape(t)}</a></li>' for i, t in toc)
    return f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Galeria de gráficos — Projeto 2 (P3)</title>
<script src="{PLOTLY_CDN}"></script>
<style>
  body {{ font-family: "Segoe UI", Roboto, Arial, sans-serif; margin: 0; background: #f4f5f7; color: #222; }}
  header {{ background: #0c2340; color: #fff; padding: 18px 28px; }}
  header p {{ margin: 4px 0 0; opacity: .85; }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 16px 24px 48px; }}
  nav ul {{ columns: 2; }}
  h2 {{ border-bottom: 3px solid #007a33; padding-bottom: 6px; margin-top: 40px; }}
  .card {{ background: #fff; border-radius: 8px; padding: 12px 16px; margin: 16px 0;
           box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .card h3 {{ font-size: 14px; color: #555; margin: 0 0 6px; }}
  .aviso-grafico {{ padding: 14px; border-left: 4px solid #999; background: #f0f0f0; }}
</style>
</head>
<body>
<header>
  <h1>Galeria de gráficos — Projeto 2 (Pessoa 3)</h1>
  <p>Gerada em {datetime.now():%d/%m/%Y %H:%M} · {html.escape(origem)} · Plotly.js 2.35.2</p>
</header>
<main>
<nav><ul>{toc_html}</ul></nav>
{''.join(sections)}
</main>
</body>
</html>
"""


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else ROOT / "galeria.html"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Gerando galeria de gráficos...")
    content = build_gallery()
    out.write_text(content, encoding="utf-8")
    print(f"Galeria salva em: {out}")
    if USED_FAKE:
        print("Aviso: rótulos falsos usados para:", ", ".join(sorted(USED_FAKE)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
