"""Análise de perfil, destaques, nomeação e estatística descritiva por cluster (Pessoa 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.data import FEATURES, FEATURE_LABELS, FEATURE_UNIT, scale_features

# Paleta Okabe-Ito fixa do contrato (seção 2)
CLUSTER_COLORS: dict[int, str] = {
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
    4: "#CC79A7",
    5: "#56B4E9",
    6: "#D55E00",
    -1: "#999999",
}


def _is_team_view(df: pd.DataFrame) -> bool:
    """Identifica se `df` está na visão agregada por time (sem coluna MATCHUP)."""
    return "MATCHUP" not in df.columns


def _cluster_name(label: int) -> str:
    """Converte rótulo inteiro em rótulo textual padronizado."""
    return "Ruído" if int(label) == -1 else f"Cluster {int(label)}"


def _ordered_labels(labels: np.ndarray, include_noise: bool = True) -> list[int]:
    """Retorna rótulos únicos ordenados: 1..K crescentes e -1 ('Ruído') por último."""
    arr = np.asarray(labels, dtype=int)
    positives = sorted(int(lbl) for lbl in np.unique(arr) if int(lbl) != -1)
    if include_noise and np.any(arr == -1):
        positives.append(-1)
    return positives


def _fmt_pt_float(val: float, decimals: int = 2) -> str:
    """Formata float com vírgula decimal em pt-BR para descrições textuais."""
    return f"{float(val):.{decimals}f}".replace(".", ",")


def _validate_labels(df: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Valida compatibilidade de tamanho entre df e labels e retorna ndarray int."""
    arr = np.asarray(labels, dtype=int)
    if len(arr) != len(df):
        raise ValueError(
            f"Tamanho de labels ({len(arr)}) difere do número de linhas de df ({len(df)})."
        )
    return arr


def cluster_profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Perfil médio de cada cluster em unidades originais (1..K, 'Ruído' por último).

    Colunas: 'Cluster', 'Jogos' (ou 'Times' na visão por time), '% do total',
    seguidas pelas médias das 7 FEATURES em unidades originais.
    """
    arr = _validate_labels(df, labels)
    count_col = "Times" if _is_team_view(df) else "Jogos"
    total = len(df)

    rows: list[dict] = []
    for lbl in _ordered_labels(arr, include_noise=True):
        mask = arr == lbl
        count = int(np.sum(mask))
        row: dict = {
            "Cluster": _cluster_name(lbl),
            count_col: count,
            "% do total": float(count / total * 100.0) if total > 0 else 0.0,
        }
        sub = df.loc[mask, FEATURES]
        for feat in FEATURES:
            row[feat] = float(sub[feat].mean())
        rows.append(row)

    cols = ["Cluster", count_col, "% do total", *FEATURES]
    out = pd.DataFrame(rows, columns=cols)
    if not out.empty:
        out[count_col] = out[count_col].astype(int)
    return out


def cluster_profile_z(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Perfil médio de cada cluster em z-score (para gráfico de radar). Exclui 'Ruído'.

    Colunas: 'Cluster', 'Jogos' (ou 'Times' na visão por time), '% do total',
    seguidas pelas médias em z-score das 7 FEATURES.
    """
    arr = _validate_labels(df, labels)
    count_col = "Times" if _is_team_view(df) else "Jogos"
    total = len(df)
    X_scaled, _ = scale_features(df, FEATURES)
    z_df = pd.DataFrame(X_scaled, columns=FEATURES)

    rows: list[dict] = []
    for lbl in _ordered_labels(arr, include_noise=False):
        mask = arr == lbl
        count = int(np.sum(mask))
        row: dict = {
            "Cluster": _cluster_name(lbl),
            count_col: count,
            "% do total": float(count / total * 100.0) if total > 0 else 0.0,
        }
        sub_z = z_df.loc[mask, FEATURES]
        for feat in FEATURES:
            row[feat] = float(sub_z[feat].mean())
        rows.append(row)

    cols = ["Cluster", count_col, "% do total", *FEATURES]
    out = pd.DataFrame(rows, columns=cols)
    if not out.empty:
        out[count_col] = out[count_col].astype(int)
    return out


def highlight_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Identifica os 6 clusters em destaque na ordem exata do contrato.

    Linhas:
    1. 'Maior pontuação' (PTS)
    2. 'Maior número de assistências' (AST)
    3. 'Maior número de rebotes' (REB)
    4. 'Maior número de cestas de 3 pontos' (FG3M)
    5. 'Maior número de faltas' (PF)
    6. 'Características equilibradas' (menor norma Euclidiana do vetor médio em z-score)

    Colunas: 'Destaque', 'Cluster', 'Variável', 'Média no cluster', 'Média geral', 'Diferença (%)'.
    """
    arr = _validate_labels(df, labels)
    valid_labels = _ordered_labels(arr, include_noise=False)

    specs: list[tuple[str, str]] = [
        ("Maior pontuação", "PTS"),
        ("Maior número de assistências", "AST"),
        ("Maior número de rebotes", "REB"),
        ("Maior número de cestas de 3 pontos", "FG3M"),
        ("Maior número de faltas", "PF"),
    ]

    cols = [
        "Destaque",
        "Cluster",
        "Variável",
        "Média no cluster",
        "Média geral",
        "Diferença (%)",
    ]

    if not valid_labels:
        rows = [
            {
                "Destaque": title,
                "Cluster": "Nenhum",
                "Variável": FEATURE_LABELS[feat],
                "Média no cluster": np.nan,
                "Média geral": float(df[feat].mean()),
                "Diferença (%)": np.nan,
            }
            for title, feat in specs
        ]
        rows.append(
            {
                "Destaque": "Características equilibradas",
                "Cluster": "Nenhum",
                "Variável": "Todas",
                "Média no cluster": np.nan,
                "Média geral": 0.0,
                "Diferença (%)": np.nan,
            }
        )
        return pd.DataFrame(rows, columns=cols)

    # Médias por cluster válido em unidades originais
    means_by_cluster: dict[int, dict[str, float]] = {}
    for lbl in valid_labels:
        sub = df.loc[arr == lbl, FEATURES]
        means_by_cluster[lbl] = {feat: float(sub[feat].mean()) for feat in FEATURES}

    overall_means = {feat: float(df[feat].mean()) for feat in FEATURES}

    rows: list[dict] = []
    for title, feat in specs:
        # Maior média; em caso de empate exato, vence o cluster de menor número
        best_lbl = min(
            valid_labels,
            key=lambda lbl: (-means_by_cluster[lbl][feat], lbl),
        )
        cluster_mean = means_by_cluster[best_lbl][feat]
        overall_mean = overall_means[feat]
        diff_pct = (
            float((cluster_mean - overall_mean) / overall_mean * 100.0)
            if overall_mean != 0.0
            else 0.0
        )
        rows.append(
            {
                "Destaque": title,
                "Cluster": _cluster_name(best_lbl),
                "Variável": FEATURE_LABELS[feat],
                "Média no cluster": cluster_mean,
                "Média geral": overall_mean,
                "Diferença (%)": diff_pct,
            }
        )

    # 6ª linha: cluster mais equilibrado (menor norma Euclidiana do vetor de médias em z-score)
    X_scaled, _ = scale_features(df, FEATURES)
    norms: dict[int, float] = {}
    for lbl in valid_labels:
        mean_z_vec = np.mean(X_scaled[arr == lbl], axis=0)
        norms[lbl] = float(np.linalg.norm(mean_z_vec))

    balanced_lbl = min(valid_labels, key=lambda lbl: (norms[lbl], lbl))
    min_norm = norms[balanced_lbl]
    rows.append(
        {
            "Destaque": "Características equilibradas",
            "Cluster": _cluster_name(balanced_lbl),
            "Variável": "Todas",
            "Média no cluster": min_norm,
            "Média geral": 0.0,
            "Diferença (%)": np.nan,
        }
    )

    return pd.DataFrame(rows, columns=cols)


def _classify_cluster_name(z_means: dict[str, float], prefix: str) -> str:
    """Regras determinísticas de nomeação a partir do vetor de médias em z-score."""
    z_pts = z_means["PTS"]
    z_ast = z_means["AST"]
    z_fg3m = z_means["FG3M"]
    z_reb = z_means["REB"]
    z_stl = z_means["STL"]
    z_blk = z_means["BLK"]
    z_pf = z_means["PF"]

    if z_pts >= 0.5 and (z_ast >= 0.5 or z_fg3m >= 0.5):
        return f"{prefix} com maior produção ofensiva"
    if z_pts >= 0.5:
        return f"{prefix} de alta pontuação"
    if z_pts <= -0.5:
        return f"{prefix} de baixa produção ofensiva"
    if z_reb >= 0.5 and z_pts < 0.5:
        return f"{prefix} dominantes nos rebotes"
    if z_stl >= 0.5 or z_blk >= 0.5:
        return f"{prefix} de perfil defensivo"
    if z_pf >= 0.5:
        return f"{prefix} com muitas faltas"
    if all(abs(z_means[feat]) < 0.5 for feat in FEATURES):
        return f"{prefix} com características equilibradas"
    return f"{prefix} com perfil estatístico diferente"


def _join_pt_list(items: list[str]) -> str:
    """Junta lista de itens em português ('a e b' ou 'a, b e c')."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " e " + items[-1]


def _build_cluster_description(
    orig_means: dict[str, float],
    z_means: dict[str, float],
) -> str:
    """Gera descrição citando as 2–3 variáveis mais afastadas da média geral (com números)."""
    ranked = sorted(FEATURES, key=lambda feat: (-abs(z_means[feat]), feat))
    selected = ranked[:2]
    if len(ranked) >= 3 and abs(z_means[ranked[2]]) >= 0.35:
        selected.append(ranked[2])

    above = [f for f in selected if z_means[f] >= 0.0]
    below = [f for f in selected if z_means[f] < 0.0]

    def _fmt_part(feat: str) -> str:
        return f"{_fmt_pt_float(orig_means[feat])} {FEATURE_LABELS[feat].lower()}"

    clauses: list[str] = []
    if above:
        clauses.append(
            f"{_join_pt_list([_fmt_part(f) for f in above])} {FEATURE_UNIT} acima da média geral"
        )
    if below:
        clauses.append(
            f"{_join_pt_list([_fmt_part(f) for f in below])} {FEATURE_UNIT} abaixo da média geral"
        )

    if not clauses:
        return "Médias muito próximas do padrão geral em todas as variáveis."
    return "Média de " + "; ".join(clauses) + "."


def name_clusters(df: pd.DataFrame, labels: np.ndarray) -> dict[int, dict]:
    """Gera nome, descrição e cor (Okabe-Ito) determinísticos para cada cluster.

    Regras de nomeação sobre o z-score médio do cluster (ordem de precedência):
    1. z(PTS) >= +0,5 e (z(AST) >= +0,5 ou z(FG3M) >= +0,5) -> "{Prefixo} com maior produção ofensiva"
    2. z(PTS) >= +0,5 -> "{Prefixo} de alta pontuação"
    3. z(PTS) <= -0,5 -> "{Prefixo} de baixa produção ofensiva"
    4. z(REB) >= +0,5 e z(PTS) < +0,5 -> "{Prefixo} dominantes nos rebotes"
    5. z(STL) >= +0,5 ou z(BLK) >= +0,5 -> "{Prefixo} de perfil defensivo"
    6. z(PF) >= +0,5 -> "{Prefixo} com muitas faltas"
    7. |z| < 0,5 em todas as 7 variáveis -> "{Prefixo} com características equilibradas"
    8. Caso contrário -> "{Prefixo} com perfil estatístico diferente"
    Onde {Prefixo} = "Times" na visão agregada por time e "Jogos" na visão por jogo.
    """
    arr = _validate_labels(df, labels)
    team_view = _is_team_view(df)
    prefix = "Times" if team_view else "Jogos"
    unit_plural = "times" if team_view else "jogos"

    X_scaled, _ = scale_features(df, FEATURES)
    z_df = pd.DataFrame(X_scaled, columns=FEATURES)
    total = len(df)

    result: dict[int, dict] = {}
    for lbl in _ordered_labels(arr, include_noise=True):
        mask = arr == lbl
        color = CLUSTER_COLORS.get(lbl, "#999999")
        if lbl == -1:
            count = int(np.sum(mask))
            pct = float(count / total * 100.0) if total > 0 else 0.0
            result[-1] = {
                "nome": "Ruído (observações atípicas)",
                "descricao": (
                    f"{count} {unit_plural} ({_fmt_pt_float(pct)}% do total) classificados "
                    "como ruído pelo DBSCAN por ficarem fora das regiões de maior densidade."
                ),
                "cor": color,
            }
            continue

        orig_means = {feat: float(df.loc[mask, feat].mean()) for feat in FEATURES}
        z_means = {feat: float(z_df.loc[mask, feat].mean()) for feat in FEATURES}

        result[lbl] = {
            "nome": _classify_cluster_name(z_means, prefix=prefix),
            "descricao": _build_cluster_description(orig_means, z_means),
            "cor": color,
        }

    return result


def describe_by_cluster(
    df: pd.DataFrame, labels: np.ndarray, feature: str
) -> pd.DataFrame:
    """Estatística descritiva de uma variável por cluster (acompanha o boxplot).

    Colunas: 'Cluster', 'n', 'Média', 'Mediana', 'Desvio-padrão', 'Mínimo',
    'Q1', 'Q3', 'Máximo', 'IQR'.
    """
    arr = _validate_labels(df, labels)
    if feature not in df.columns:
        raise ValueError(
            f"Variável {feature!r} não encontrada no DataFrame. Colunas disponíveis: {list(df.columns)}."
        )

    rows: list[dict] = []
    for lbl in _ordered_labels(arr, include_noise=True):
        series = df.loc[arr == lbl, feature].astype(float)
        n = int(len(series))
        q1 = float(series.quantile(0.25, interpolation="linear"))
        med = float(series.quantile(0.50, interpolation="linear"))
        q3 = float(series.quantile(0.75, interpolation="linear"))
        std = float(series.std(ddof=1)) if n > 1 else 0.0

        rows.append(
            {
                "Cluster": _cluster_name(lbl),
                "n": n,
                "Média": float(series.mean()),
                "Mediana": med,
                "Desvio-padrão": std,
                "Mínimo": float(series.min()),
                "Q1": q1,
                "Q3": q3,
                "Máximo": float(series.max()),
                "IQR": float(q3 - q1),
            }
        )

    cols = [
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
    out = pd.DataFrame(rows, columns=cols)
    if not out.empty:
        out["n"] = out["n"].astype(int)
    return out


def team_distribution(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Distribuição percentual dos jogos (ou perfis) de cada time pelos clusters.

    Linhas = TEAM_NAME (ordenado alfabeticamente); colunas = 'Cluster 1'..'Cluster K'
    (+ 'Ruído' se houver -1); valores = % dos registros do time em cada cluster (soma 100%).
    """
    arr = _validate_labels(df, labels)
    if "TEAM_NAME" not in df.columns:
        raise ValueError("DataFrame precisa conter a coluna 'TEAM_NAME'.")

    ordered = _ordered_labels(arr, include_noise=True)
    col_names = [_cluster_name(lbl) for lbl in ordered]
    teams = sorted(df["TEAM_NAME"].dropna().unique().tolist())

    temp = pd.DataFrame(
        {
            "TEAM_NAME": df["TEAM_NAME"].to_numpy(),
            "Cluster": [_cluster_name(lbl) for lbl in arr],
        }
    )
    ct = pd.crosstab(temp["TEAM_NAME"], temp["Cluster"])
    ct = ct.reindex(index=teams, columns=col_names, fill_value=0)

    row_sums = ct.sum(axis=1).replace(0, np.nan)
    pct = ct.div(row_sums, axis=0) * 100.0
    pct = pct.fillna(0.0).astype(float)
    pct.index.name = "TEAM_NAME"
    return pct
