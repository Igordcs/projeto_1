"""Informação Mútua (Mutual Information) com estimador k-NN (Kraskov).

Módulo independente. `rank` só recebe X já tratado (em ordem cronológica) e y;
não lê arquivo e não chama outra técnica.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "mutual_info"
NAME: str = "Informação Mútua (Mutual Information)"
SHORT: str = "MI"

N_NEIGHBORS: int = 3
SEEDS: tuple[int, ...] = tuple(range(42, 52))  # 10 execuções: random_state 42..51
NONLINEAR_PEARSON_CUTOFF: float = 0.30

RANKING_RULE: str = (
    "Ordena pela Informação Mútua média (em nats, média de 10 execuções com sementes 42–51) "
    "em ordem decrescente: o Top 1 é a variável que mais reduz a incerteza sobre o alvo, "
    "seja a relação linear ou não linear."
)

CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        [
            "Maior MI (nats) entre as candidatas",
            "Top 1",
            "Variável que compartilha mais informação (linear ou não linear) com o alvo.",
        ],
        [
            "Posições 1 a 3 por MI",
            "Top 3",
            "Três variáveis que mais reduzem a entropia/incerteza sobre o alvo.",
        ],
        [
            "Posições 4 e 5 por MI",
            "Top 5",
            "Dependência relevante que complementa o conjunto principal.",
        ],
        [
            "Posições 6 a 10 por MI",
            "Top 10",
            "Ganho de informação menor; entram apenas na seleção ampliada.",
        ],
        [
            "MI ≥ 50% da maior MI do ranking",
            "Dependência alta",
            "Forte dependência estatística em relação ao alvo (linear ou não linear).",
        ],
        [
            "20% ≤ MI < 50% da maior MI",
            "Moderada",
            "Dependência intermediária; pode agregar sinal complementar ao conjunto.",
        ],
        [
            "0 < MI < 20% da maior MI",
            "Baixa",
            "Informação compartilhada reduzida frente à variável líder.",
        ],
        [
            "MI = 0",
            "Nenhuma dependência detectada",
            "Estimativa compatível com independência estatística nesta amostra.",
        ],
    ],
    columns=CRITERIA_COLUMNS,
)

THEORY_HTML: str = """
<p>A <strong>Informação Mútua</strong> (<em>Mutual Information</em>, MI) mede quanta informação
uma variável \\(X\\) carrega sobre o alvo \\(Y\\), sem exigir que a relação seja linear nem
monotônica. No basquete, ela consegue detectar efeitos em curva ou de limiar — por exemplo, quando
erros (<code>TOV</code>) ou arremessos de 3 só afetam a pontuação a partir de certo patamar.</p>

<p>No caso discreto, a informação mútua é definida como:</p>
<p>$$I(X; Y) = \\sum_{x} \\sum_{y} p(x, y) \\log \\frac{p(x, y)}{p(x)p(y)}$$</p>
<p>Para variáveis contínuas, a soma dá lugar à integral sobre a densidade conjunta:</p>
<p>$$I(X; Y) = \\iint p(x, y) \\log \\frac{p(x, y)}{p(x)p(y)} \\, dx \\, dy$$</p>
<p>Sempre vale \\(I(X; Y) \\ge 0\\), e \\(I(X; Y) = 0 \\iff X\\) e \\(Y\\) são estatisticamente
independentes (isto é, \\(p(x, y) = p(x)p(y)\\)). Usando logaritmo natural, a unidade é
<strong>nats</strong>.</p>

<p><strong>Estimação adotada.</strong> Como a maioria das estatísticas do jogo é contínua em amostras
pequenas (~74 jogos por time), utilizamos o estimador não paramétrico baseado nos \\(k\\)-vizinhos
mais próximos de Kraskov (<code>mutual_info_regression</code> com <code>n_neighbors=3</code>),
marcando explicitamente <code>HOME</code> como variável discreta (0/1). Como o estimador adiciona
pequeno ruído aleatório para quebrar empates, calculamos a <strong>média de 10 execuções</strong>
(<code>random_state</code> de 42 a 51) e reportamos o desvio-padrão entre execuções.</p>

<p><strong>Como ler.</strong> Quanto maior a MI, mais forte a dependência. A classificação compara
cada variável à líder do ranking (MI normalizada em 0–1): ≥ 50% é <em>Dependência alta</em>;
20–50%, <em>Moderada</em>; entre 0 e 20%, <em>Baixa</em>; e 0 indica <em>Nenhuma dependência
detectada</em>. Quando uma variável entra no Top 5 da MI mas tem \\(|r|\\) de Pearson abaixo de 0,30,
o sistema sinaliza uma possível relação não linear que Pearson não captura.</p>

<p><strong>Vantagens.</strong> Captura relações lineares e não lineares, independe de escala e não
exige normalidade das distribuições.</p>

<p><strong>Limitações.</strong> É univariada (avalia cada candidata isoladamente, sem controlar
redundância entre preditores), não indica a direção do efeito (positivo ou negativo) e tem maior
variância amostral quando \\(n\\) é pequeno.</p>
"""


def _local_abs_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    return abs(r) if np.isfinite(r) else float("nan")


def _classify(mi_mean: np.ndarray, mi_norm: np.ndarray) -> list[str]:
    classes: list[str] = []
    for val, norm in zip(mi_mean, mi_norm):
        if val <= 0.0:
            classes.append("Nenhuma dependência detectada")
        elif norm >= 0.50:
            classes.append("Dependência alta")
        elif norm >= 0.20:
            classes.append("Moderada")
        else:
            classes.append("Baixa")
    return classes


def _rank_impl(X: pd.DataFrame, y: pd.Series, seeds: tuple[int, ...] = SEEDS) -> MethodResult:
    cols = list(X.columns)
    if not cols:
        empty = make_ranking(
            [], [], [], [], {"MI normalizada (0–1)": [], "Desvio entre execuções": []}
        )
        return MethodResult(
            method=KEY,
            ranking=empty,
            value_label="Informação Mútua (nats)",
            score_label="MI (nats)",
            notes=["Nenhuma variável candidata disponível."],
            extra={"n_runs": len(seeds), "n_neighbors": N_NEIGHBORS},
        )

    X_arr = X.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    discrete_mask = [str(col) == "HOME" for col in cols]
    n_neighbors = min(N_NEIGHBORS, max(1, len(y_arr) - 1))

    runs = np.vstack(
        [
            mutual_info_regression(
                X_arr,
                y_arr,
                n_neighbors=n_neighbors,
                discrete_features=discrete_mask,
                random_state=seed,
            )
            for seed in seeds
        ]
    )

    mi_mean = runs.mean(axis=0)
    mi_std = runs.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(len(cols), dtype=float)
    max_mi = float(mi_mean.max()) if len(mi_mean) else 0.0
    mi_norm = (mi_mean / max_mi) if max_mi > 0.0 else np.zeros(len(cols), dtype=float)

    classes = _classify(mi_mean, mi_norm)
    ranking = make_ranking(
        cols,
        mi_mean,
        mi_mean,
        classes,
        {
            "MI normalizada (0–1)": mi_norm,
            "Desvio entre execuções": mi_std,
        },
    )

    notes: list[str] = [
        f"Estimativa estabilizada pela média de {len(seeds)} execuções (random_state {seeds[0]}–{seeds[-1]}, "
        f"n_neighbors={n_neighbors}; HOME tratada como discreta)."
    ]

    # Verifica variáveis no Top 5 da MI com |r| de Pearson < 0,30 (possível relação não linear)
    nonlinear_flags: list[str] = []
    for _, row in ranking.head(5).iterrows():
        if float(row["Valor"]) <= 0.0:
            continue
        var = str(row["Variável"])
        abs_r = _local_abs_pearson(X[var].to_numpy(dtype=float), y_arr)
        if not np.isfinite(abs_r) or abs_r < NONLINEAR_PEARSON_CUTOFF:
            r_txt = f"{abs_r:.3f}".replace(".", ",") if np.isfinite(abs_r) else "indefinido"
            nonlinear_flags.append(f"{var} (|r| = {r_txt})")

    if nonlinear_flags:
        notes.append(
            "Top 5 na MI com |r| < 0,30 em "
            + ", ".join(nonlinear_flags)
            + ": possível relação não linear que Pearson não captura."
        )

    if max_mi <= 0.0:
        notes.append("Todas as candidatas tiveram MI = 0 nesta configuração.")

    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="Informação Mútua (nats)",
        score_label="MI (nats)",
        notes=notes,
        extra={
            "n_runs": len(seeds),
            "n_neighbors": n_neighbors,
            "nonlinear_candidates": nonlinear_flags,
        },
    )


def _rank_fast(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Versão reduzida (3 sementes) usada no bootstrap de estabilidade."""
    return _rank_impl(X, y, seeds=(42, 43, 44))


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Informação Mútua média (10 execuções, seeds 42–51) sobre X já tratado e y."""
    return _rank_impl(X, y, seeds=SEEDS)


if __name__ == "__main__":
    import argparse

    from core.fs_preprocess import diagnose

    parser = argparse.ArgumentParser(description=NAME)
    parser.add_argument("--time", default="Boston Celtics")
    parser.add_argument("--alvo", default="PTS")
    parser.add_argument("--modo", default="mesmo_jogo")
    parser.add_argument("--janela", type=int, default=5)
    parser.add_argument("--tratamento", type=int, default=1)
    args = parser.parse_args()

    diag = diagnose(args.time, args.alvo, args.modo, args.janela, bool(args.tratamento))
    resultado = rank(diag.X, diag.y)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"{NAME} — {args.time} — alvo {args.alvo} — {args.modo}")
    print(resultado.ranking.to_string(index=False))
    for nota in resultado.notes:
        print("Nota:", nota)
    print(CRITERIA.to_string(index=False))
