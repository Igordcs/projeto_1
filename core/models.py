"""Motor de clustering: 5 algoritmos, métricas, validação de K e utilitários (Pessoa 2)."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from core.data import (
    FEATURES,
    RANDOM_STATE,
    get_all_games,
    get_group_games,
    get_team_profiles,
    scale_features,
)

ALGORITHMS: dict[str, str] = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical Clustering (Ward)",
    "dbscan": "DBSCAN",
    "gmm": "Gaussian Mixture Model (GMM)",
    "spectral": "Spectral Clustering",
}


@dataclass
class ClusterResult:
    """Resultado padronizado de uma execução de clustering."""

    algorithm: str
    labels: np.ndarray
    n_clusters: int
    silhouette: float | None
    params: dict
    extra: dict


# Cache em memória indexado por assinatura determinística dos dados + parâmetros.
# Evita recálculo nas interações repetidas do sistema Flask (< 2 s nos 2238 jogos).
_RESULT_CACHE: dict[tuple, ClusterResult] = {}
_DBSCAN_SUGGEST_CACHE: dict[str, dict] = {}
_KDIST_CACHE: dict[tuple[str, int], np.ndarray] = {}
_ELBOW_CACHE: dict[tuple[str, tuple[int, ...]], pd.DataFrame] = {}
_CACHE_MAX_SIZE = 256


def _hash_array(arr: np.ndarray) -> str:
    """Gera hash SHA-256 determinístico para um ndarray numérico."""
    contiguous = np.ascontiguousarray(arr, dtype=np.float64)
    h = hashlib.sha256()
    h.update(str(contiguous.shape).encode("ascii"))
    h.update(contiguous.tobytes())
    return h.hexdigest()


def _hash_df_features(df: pd.DataFrame, features: tuple[str, ...]) -> str:
    """Gera hash determinístico de df[features] e de df['PTS'] (usado na renumeração)."""
    cols = list(features)
    if "PTS" in df.columns and "PTS" not in cols:
        cols.append("PTS")
    arr = df[cols].to_numpy(dtype=np.float64)
    return _hash_array(arr)


def _clone_result(res: ClusterResult) -> ClusterResult:
    """Devolve cópia rasa/segura de ClusterResult para não expor arrays do cache à mutação."""
    extra_copy: dict = {}
    for key, val in res.extra.items():
        if isinstance(val, np.ndarray):
            extra_copy[key] = val.copy()
        elif isinstance(val, pd.DataFrame):
            extra_copy[key] = val.copy()
        else:
            extra_copy[key] = val
    return ClusterResult(
        algorithm=res.algorithm,
        labels=res.labels.copy(),
        n_clusters=res.n_clusters,
        silhouette=res.silhouette,
        params=dict(res.params),
        extra=extra_copy,
    )


def _renumber_by_pts(
    raw_labels: np.ndarray,
    pts_values: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Renumera clusters válidos como 1..K em ordem decrescente de média de PTS.

    Pontos de ruído (-1) permanecem -1. Retorna `(labels_renumerados, ordem_antiga)`
    onde `ordem_antiga[i]` é o rótulo original que recebeu o novo número `i + 1`.
    """
    raw = np.asarray(raw_labels, dtype=int)
    valid_unique = sorted(int(lbl) for lbl in np.unique(raw) if int(lbl) != -1)
    if not valid_unique:
        return raw.copy(), []

    # Ordena por: média de PTS decrescente, tamanho do cluster decrescente, rótulo original crescente
    stats_list: list[tuple[float, int, int]] = []
    for lbl in valid_unique:
        mask = raw == lbl
        mean_pts = float(np.mean(pts_values[mask]))
        size = int(np.sum(mask))
        stats_list.append((mean_pts, size, lbl))

    stats_list.sort(key=lambda item: (-item[0], -item[1], item[2]))
    old_order = [item[2] for item in stats_list]
    mapping = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(old_order, start=1)}

    new_labels = np.full(raw.shape, -1, dtype=int)
    for old_lbl, new_lbl in mapping.items():
        new_labels[raw == old_lbl] = new_lbl

    return new_labels, old_order


def _compute_metrics(
    X_scaled: np.ndarray, labels: np.ndarray
) -> tuple[float | None, float | None, float | None]:
    """Calcula Silhouette, Davies-Bouldin e Calinski-Harabasz sobre X_scaled (Euclidiana).

    Exclui ruído (-1). Retorna `(None, None, None)` quando há < 2 clusters válidos
    ou quando o número de pontos válidos não excede o número de clusters.
    """
    mask = labels != -1
    X_valid = X_scaled[mask]
    y_valid = labels[mask]
    n_valid = int(len(y_valid))
    n_clusters = int(len(np.unique(y_valid)))

    if n_clusters < 2 or n_valid <= n_clusters:
        return None, None, None

    sil = float(silhouette_score(X_valid, y_valid, metric="euclidean"))
    dbi = float(davies_bouldin_score(X_valid, y_valid))
    ch = float(calinski_harabasz_score(X_valid, y_valid))
    return sil, dbi, ch


def _find_knee_value(sorted_distances: np.ndarray) -> float:
    """Encontra o ponto de joelho (máxima distância perpendicular à reta extremidade-a-extremidade)."""
    n = len(sorted_distances)
    if n == 0:
        return 1.0
    if n < 3:
        return float(sorted_distances[-1])

    x = np.linspace(0.0, 1.0, n)
    y = sorted_distances.astype(np.float64)
    y_min, y_max = float(y[0]), float(y[-1])
    if y_max <= y_min:
        return float(max(y_max, 0.3))

    y_norm = (y - y_min) / (y_max - y_min)
    # Distância perpendicular do ponto (x, y_norm) à diagonal de (0, 0) a (1, 1)
    perp_dist = np.abs(y_norm - x) / np.sqrt(2.0)
    knee_idx = int(np.argmax(perp_dist))
    return float(sorted_distances[knee_idx])


def _k_distances_from_scaled(X_scaled: np.ndarray, min_samples: int) -> np.ndarray:
    """Distâncias Euclidianas ao min_samples-ésimo vizinho (incluindo o próprio ponto), ordenadas."""
    n = len(X_scaled)
    k_eff = max(1, min(int(min_samples), n))
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nbrs.fit(X_scaled)
    dists, _ = nbrs.kneighbors(X_scaled)
    return np.sort(dists[:, -1].astype(np.float64))


def k_distance_curve(df: pd.DataFrame, min_samples: int) -> np.ndarray:
    """Distâncias ao k-ésimo vizinho (k = min_samples), ordenadas em ordem crescente."""
    if min_samples < 1:
        raise ValueError(f"min_samples deve ser >= 1, recebido: {min_samples}.")
    key = (_hash_df_features(df, tuple(FEATURES)), int(min_samples))
    if key in _KDIST_CACHE:
        return _KDIST_CACHE[key].copy()

    X_scaled, _ = scale_features(df, FEATURES)
    curve = _k_distances_from_scaled(X_scaled, int(min_samples))
    if len(_KDIST_CACHE) < _CACHE_MAX_SIZE:
        _KDIST_CACHE[key] = curve
    return curve.copy()


def suggest_dbscan_params(X_scaled: np.ndarray) -> dict:
    """Sugere `{"eps": float, "min_samples": int}` para o DBSCAN sobre dados padronizados.

    Regra determinística:
    1. Avalia uma grade de `min_samples` em `[3..min(15, max(3, n // 3))]` e valores de `eps`
       em passo 0,1 (alinhado aos controles da interface, faixa 0,3–4,0) cobrindo os percentis
       relevantes da curva k-distância, mais o joelho da curva.
    2. Prioridade 1: maior Silhouette (sem ruído) entre combinações com `>= 2` clusters e
       `<= 30%` de ruído.
    3. Prioridade 2 (fallback): menor proporção de ruído (desempate por maior Silhouette) entre
       combinações com `>= 2` clusters.
    4. Prioridade 3 (fallback extremo): `min_samples = min(5, max(2, n - 1))` e `eps` do joelho
       da curva k-distância (arredondado a 2 casas, dentro de `[0.3, 4.0]`).
    """
    X = np.asarray(X_scaled, dtype=np.float64)
    key = _hash_array(X)
    if key in _DBSCAN_SUGGEST_CACHE:
        return dict(_DBSCAN_SUGGEST_CACHE[key])

    n = len(X)
    if n < 4:
        suggestion = {"eps": 1.0, "min_samples": max(2, n - 1)}
        _DBSCAN_SUGGEST_CACHE[key] = suggestion
        return dict(suggestion)

    ms_max = min(15, max(3, n // 3))
    # Em bases maiores (ex.: 2238 jogos), usa grade compacta e representativa de min_samples
    if n > 500:
        ms_grid = [ms for ms in (3, 4, 5, 6, 8, 10, 12, 15) if ms <= ms_max]
    else:
        ms_grid = list(range(3, ms_max + 1))

    # best_tier1: (silhouette, -pct_noise, eps, ms)
    best_tier1: tuple[float, float, float, int] | None = None
    # best_tier2: (-pct_noise, silhouette, eps, ms)
    best_tier2: tuple[float, float, float, int] | None = None

    for ms in ms_grid:
        k_dists = _k_distances_from_scaled(X, ms)
        q_low = float(np.quantile(k_dists, 0.15))
        q_high = float(np.quantile(k_dists, 0.96))
        start_eps = max(0.3, np.floor(q_low * 10.0) / 10.0)
        end_eps = min(4.0, np.ceil(q_high * 10.0) / 10.0)
        if end_eps < start_eps:
            end_eps = start_eps

        step = 0.1
        grid_eps = np.round(np.arange(start_eps, end_eps + 1e-9, step), 1)
        knee_eps = round(float(np.clip(_find_knee_value(k_dists), 0.3, 4.0)), 2)
        eps_candidates = sorted(
            {float(v) for v in grid_eps if 0.3 <= float(v) <= 4.0} | {knee_eps}
        )

        for eps in eps_candidates:
            lab = DBSCAN(eps=eps, min_samples=ms, metric="euclidean").fit_predict(X)
            mask = lab != -1
            n_valid = int(np.sum(mask))
            if n_valid < 3:
                continue
            n_cl = int(len(np.unique(lab[mask])))
            if n_cl < 2 or n_valid <= n_cl:
                continue

            pct_noise = float(1.0 - n_valid / n)

            if pct_noise <= 0.30:
                sil = float(silhouette_score(X[mask], lab[mask], metric="euclidean"))
                cand1 = (sil, -pct_noise, eps, ms)
                if best_tier1 is None or cand1 > best_tier1:
                    best_tier1 = cand1
            elif best_tier1 is None:
                # Só calcula Silhouette no fallback se empatar ou melhorar o menor ruído atual
                if best_tier2 is None or (-pct_noise >= best_tier2[0] - 1e-9):
                    sil = float(
                        silhouette_score(X[mask], lab[mask], metric="euclidean")
                    )
                    cand2 = (-pct_noise, sil, eps, ms)
                    if best_tier2 is None or cand2 > best_tier2:
                        best_tier2 = cand2

    if best_tier1 is not None:
        suggestion = {"eps": round(best_tier1[2], 2), "min_samples": int(best_tier1[3])}
    elif best_tier2 is not None:
        suggestion = {"eps": round(best_tier2[2], 2), "min_samples": int(best_tier2[3])}
    else:
        default_ms = min(5, max(2, n - 1))
        k_dists = _k_distances_from_scaled(X, default_ms)
        knee_eps = round(float(np.clip(_find_knee_value(k_dists), 0.3, 4.0)), 2)
        suggestion = {"eps": knee_eps, "min_samples": int(default_ms)}

    if len(_DBSCAN_SUGGEST_CACHE) < _CACHE_MAX_SIZE:
        _DBSCAN_SUGGEST_CACHE[key] = dict(suggestion)
    return dict(suggestion)


def _select_spectral_neighbors(X_scaled: np.ndarray) -> int:
    """Seleciona n_neighbors partindo de min(10, n-1) e aumenta se o grafo não for conexo."""
    n = len(X_scaled)
    if n <= 2:
        return 1
    n_neighbors = min(10, n - 1)
    while n_neighbors < n - 1:
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean").fit(
            X_scaled
        )
        affinity = nbrs.kneighbors_graph(X_scaled, mode="connectivity")
        sym_affinity = 0.5 * (affinity + affinity.T)
        n_comp, _ = connected_components(sym_affinity, directed=False)
        if n_comp == 1:
            break
        n_neighbors = min(n - 1, n_neighbors + 2)
    return int(n_neighbors)


def run_clustering(
    df: pd.DataFrame,
    algorithm: str = "kmeans",
    k: int = 3,
    eps: float | None = None,
    min_samples: int | None = None,
    features: list[str] = FEATURES,
) -> ClusterResult:
    """Padroniza (scale_features), roda o algoritmo, renumera por PTS desc.

    `k` é ignorado no DBSCAN; `eps`/`min_samples` None => usa `suggest_dbscan_params`.
    Determinístico (`random_state = 42`).
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Algoritmo inválido: {algorithm!r}. Opções válidas: {list(ALGORITHMS)}."
        )

    n = len(df)
    if n < 2:
        raise ValueError("São necessárias pelo menos 2 observações para clustering.")

    features_tuple = tuple(features)
    k_int = int(k)
    if algorithm != "dbscan" and not (2 <= k_int <= n):
        raise ValueError(f"K inválido ({k_int}) para conjunto com {n} observações.")

    eps_key = None if eps is None else round(float(eps), 6)
    ms_key = None if min_samples is None else int(min_samples)
    cache_key = (
        _hash_df_features(df, features_tuple),
        algorithm,
        None if algorithm == "dbscan" else k_int,
        eps_key if algorithm == "dbscan" else None,
        ms_key if algorithm == "dbscan" else None,
        features_tuple,
    )
    if cache_key in _RESULT_CACHE:
        return _clone_result(_RESULT_CACHE[cache_key])

    X_scaled, scaler = scale_features(df, list(features_tuple))
    pts_col = "PTS" if "PTS" in df.columns else features_tuple[0]
    pts_values = df[pts_col].to_numpy(dtype=np.float64)

    params: dict
    extra: dict

    if algorithm == "kmeans":
        model = KMeans(
            n_clusters=k_int,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=RANDOM_STATE,
        )
        raw_labels = model.fit_predict(X_scaled)
        labels, old_order = _renumber_by_pts(raw_labels, pts_values)
        n_clusters = len(old_order)

        centers_orig = scaler.inverse_transform(model.cluster_centers_)
        reordered_centers = centers_orig[old_order]
        centroids_df = pd.DataFrame(
            reordered_centers,
            columns=list(features_tuple),
            index=range(1, n_clusters + 1),
        )
        centroids_df.index.name = "Cluster"

        params = {
            "n_clusters": k_int,
            "init": "k-means++",
            "n_init": 10,
            "max_iter": 300,
            "random_state": RANDOM_STATE,
        }
        extra = {
            "inertia": float(model.inertia_),
            "n_iter": int(model.n_iter_),
            "centroids": centroids_df,
        }

    elif algorithm == "hierarchical":
        model = AgglomerativeClustering(
            n_clusters=k_int,
            linkage="ward",
            metric="euclidean",
        )
        raw_labels = model.fit_predict(X_scaled)
        labels, old_order = _renumber_by_pts(raw_labels, pts_values)
        n_clusters = len(old_order)
        linkage_matrix = scipy_linkage(X_scaled, method="ward")

        params = {
            "n_clusters": k_int,
            "linkage": "ward",
            "metric": "euclidean",
        }
        extra = {
            "linkage_matrix": linkage_matrix,
        }

    elif algorithm == "dbscan":
        if eps is None or min_samples is None:
            suggested = suggest_dbscan_params(X_scaled)
            eps_eff = float(suggested["eps"]) if eps is None else float(eps)
            ms_eff = (
                int(suggested["min_samples"])
                if min_samples is None
                else int(min_samples)
            )
        else:
            eps_eff = float(eps)
            ms_eff = int(min_samples)

        eps_eff = max(eps_eff, 1e-6)
        ms_eff = max(ms_eff, 2)

        model = DBSCAN(eps=eps_eff, min_samples=ms_eff, metric="euclidean")
        raw_labels = model.fit_predict(X_scaled)
        labels, old_order = _renumber_by_pts(raw_labels, pts_values)
        n_clusters = len(old_order)
        n_noise = int(np.sum(labels == -1))
        pct_noise = float(n_noise / n * 100.0)

        params = {
            "eps": round(eps_eff, 4),
            "min_samples": ms_eff,
            "metric": "euclidean",
        }
        extra = {
            "eps": round(eps_eff, 4),
            "min_samples": ms_eff,
            "n_noise": n_noise,
            "pct_noise": pct_noise,
        }

    elif algorithm == "gmm":
        # Regra para amostras pequenas (ex.: 30 times): covariância cheia 7x7 por
        # componente exige muitos parâmetros quando n/k < 30; usa-se 'diag'.
        cov_type = "full" if (n / k_int) >= 30 else "diag"
        model = GaussianMixture(
            n_components=k_int,
            covariance_type=cov_type,
            n_init=5,
            random_state=RANDOM_STATE,
        )
        model.fit(X_scaled)
        proba_raw = model.predict_proba(X_scaled)
        raw_labels = np.argmax(proba_raw, axis=1)
        labels, old_order = _renumber_by_pts(raw_labels, pts_values)
        n_clusters = len(old_order)

        # Reordena colunas de proba conforme a renumeração (componentes vazios, se houver, vão ao final)
        remaining = [idx for idx in range(k_int) if idx not in old_order]
        proba_reordered = proba_raw[:, old_order + remaining]

        params = {
            "n_components": k_int,
            "covariance_type": cov_type,
            "n_init": 5,
            "random_state": RANDOM_STATE,
        }
        extra = {
            "bic": float(model.bic(X_scaled)),
            "aic": float(model.aic(X_scaled)),
            "proba": proba_reordered,
        }

    else:  # spectral
        n_neighbors = _select_spectral_neighbors(X_scaled)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Graph is not fully connected",
                category=UserWarning,
            )
            model = SpectralClustering(
                n_clusters=k_int,
                affinity="nearest_neighbors",
                n_neighbors=n_neighbors,
                assign_labels="kmeans",
                random_state=RANDOM_STATE,
            )
            raw_labels = model.fit_predict(X_scaled)

        labels, old_order = _renumber_by_pts(raw_labels, pts_values)
        n_clusters = len(old_order)

        params = {
            "n_clusters": k_int,
            "affinity": "nearest_neighbors",
            "n_neighbors": n_neighbors,
            "assign_labels": "kmeans",
            "random_state": RANDOM_STATE,
        }
        extra = {
            "affinity": "nearest_neighbors",
            "n_neighbors": n_neighbors,
        }

    sil, _, _ = _compute_metrics(X_scaled, labels)
    result = ClusterResult(
        algorithm=algorithm,
        labels=labels,
        n_clusters=n_clusters,
        silhouette=sil,
        params=params,
        extra=extra,
    )

    if len(_RESULT_CACHE) < _CACHE_MAX_SIZE:
        _RESULT_CACHE[cache_key] = _clone_result(result)
    return result


def compare_k(
    df: pd.DataFrame, algorithm: str, ks: Iterable[int] = (2, 3, 4)
) -> pd.DataFrame:
    """Compara valores de K para um algoritmo.

    Colunas: 'K', 'Silhouette' (+ 'Inércia' no kmeans, + 'BIC' no gmm).
    Não se aplica ao DBSCAN (lança ValueError).
    """
    if algorithm == "dbscan":
        raise ValueError(
            "compare_k não se aplica ao DBSCAN, pois o número de clusters emerge de eps e min_samples."
        )
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Algoritmo inválido: {algorithm!r}. Opções válidas: {list(ALGORITHMS)}."
        )

    rows: list[dict] = []
    for k in ks:
        k_int = int(k)
        res = run_clustering(df, algorithm=algorithm, k=k_int)
        row: dict = {
            "K": k_int,
            "Silhouette": res.silhouette,
        }
        if algorithm == "kmeans":
            row["Inércia"] = res.extra["inertia"]
        elif algorithm == "gmm":
            row["BIC"] = res.extra["bic"]
        rows.append(row)

    return pd.DataFrame(rows)


def compare_algorithms(
    df: pd.DataFrame,
    k: int = 3,
    eps: float | None = None,
    min_samples: int | None = None,
) -> pd.DataFrame:
    """Compara os 5 algoritmos sobre o mesmo conjunto de dados (ordem de ALGORITHMS).

    Colunas exatas: 'Algoritmo', 'Clusters encontrados', 'Silhouette',
    'Davies-Bouldin', 'Calinski-Harabasz', '% ruído', 'Maior cluster (% dos jogos)'.
    """
    X_scaled, _ = scale_features(df, FEATURES)
    n = len(df)
    rows: list[dict] = []

    for algo_key, algo_name in ALGORITHMS.items():
        res = run_clustering(
            df,
            algorithm=algo_key,
            k=k,
            eps=eps if algo_key == "dbscan" else None,
            min_samples=min_samples if algo_key == "dbscan" else None,
        )
        sil, dbi, ch = _compute_metrics(X_scaled, res.labels)
        n_noise = int(np.sum(res.labels == -1))
        pct_noise = float(n_noise / n * 100.0) if n > 0 else 0.0

        valid_labels = res.labels[res.labels != -1]
        if len(valid_labels) > 0:
            _, counts = np.unique(valid_labels, return_counts=True)
            largest_pct = float(np.max(counts) / n * 100.0)
        else:
            largest_pct = 0.0

        rows.append(
            {
                "Algoritmo": algo_name,
                "Clusters encontrados": int(res.n_clusters),
                "Silhouette": sil,
                "Davies-Bouldin": dbi,
                "Calinski-Harabasz": ch,
                "% ruído": pct_noise,
                "Maior cluster (% dos jogos)": largest_pct,
            }
        )

    return pd.DataFrame(rows)


def all_labels(
    df: pd.DataFrame,
    k: int = 3,
    eps: float | None = None,
    min_samples: int | None = None,
) -> dict[str, np.ndarray]:
    """Retorna `{nome legível do algoritmo: labels}` para os 5 algoritmos."""
    result_map: dict[str, np.ndarray] = {}
    for algo_key, algo_name in ALGORITHMS.items():
        res = run_clustering(
            df,
            algorithm=algo_key,
            k=k,
            eps=eps if algo_key == "dbscan" else None,
            min_samples=min_samples if algo_key == "dbscan" else None,
        )
        result_map[algo_name] = res.labels
    return result_map


def elbow_curve(df: pd.DataFrame, ks: Iterable[int] = range(1, 11)) -> pd.DataFrame:
    """Curva do cotovelo (K-Means): colunas 'K' e 'Inércia'."""
    ks_tuple = tuple(int(k) for k in ks if 1 <= int(k) <= len(df))
    key = (_hash_df_features(df, tuple(FEATURES)), ks_tuple)
    if key in _ELBOW_CACHE:
        return _ELBOW_CACHE[key].copy()

    X_scaled, _ = scale_features(df, FEATURES)
    rows: list[dict] = []
    for k_int in ks_tuple:
        model = KMeans(
            n_clusters=k_int,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=RANDOM_STATE,
        )
        model.fit(X_scaled)
        rows.append({"K": k_int, "Inércia": float(model.inertia_)})

    out = pd.DataFrame(rows, columns=["K", "Inércia"])
    if len(_ELBOW_CACHE) < _CACHE_MAX_SIZE:
        _ELBOW_CACHE[key] = out.copy()
    return out


def _print_full_summary() -> None:
    """Imprime o resumo completo nos 5 conjuntos para compartilhamento com o grupo (P4)."""
    from core.profiling import cluster_profile, highlight_clusters, name_clusters

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:.2f}")

    datasets: list[tuple[str, pd.DataFrame]] = [
        ("Ambos (Celtics + Pelicans — 150 jogos)", get_group_games("Ambos")),
        ("Boston Celtics (74 jogos)", get_group_games("Boston Celtics")),
        ("New Orleans Pelicans (76 jogos)", get_group_games("New Orleans Pelicans")),
        ("30 times (visão por time — 30 perfis)", get_team_profiles()),
        ("Todos os jogos (visão por jogo — 2238 jogos)", get_all_games()),
    ]

    for title, df in datasets:
        print("\n" + "=" * 90)
        print(f"CONJUNTO: {title} (n = {len(df)})")
        print("=" * 90)

        for algo_key in ("kmeans", "hierarchical", "gmm", "spectral"):
            print(f"\n--- compare_k ({ALGORITHMS[algo_key]}, K = 2, 3, 4) ---")
            print(compare_k(df, algorithm=algo_key, ks=(2, 3, 4)).to_string(index=False))

        print("\n--- compare_algorithms (K = 3) ---")
        print(compare_algorithms(df, k=3).to_string(index=False))

        db_res = run_clustering(df, algorithm="dbscan")
        print(
            f"\n--- DBSCAN (parâmetros sugeridos) ---\n"
            f"eps = {db_res.extra['eps']}, min_samples = {db_res.extra['min_samples']}, "
            f"clusters = {db_res.n_clusters}, ruído = {db_res.extra['n_noise']} "
            f"({db_res.extra['pct_noise']:.2f}%), silhouette = {db_res.silhouette}"
        )

        km_res = run_clustering(df, algorithm="kmeans", k=3)
        print("\n--- K-Means (K = 3): cluster_profile ---")
        print(cluster_profile(df, km_res.labels).to_string(index=False))

        print("\n--- K-Means (K = 3): highlight_clusters ---")
        print(highlight_clusters(df, km_res.labels).to_string(index=False))

        print("\n--- K-Means (K = 3): name_clusters ---")
        for cid, info in name_clusters(df, km_res.labels).items():
            print(f"  Cluster {cid} [{info['cor']}]: {info['nome']} — {info['descricao']}")


if __name__ == "__main__":
    _print_full_summary()
