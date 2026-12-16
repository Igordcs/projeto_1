"""Permutation Importance fora da amostra (técnica extra de interesse do grupo).

Módulo independente. `rank` só recebe X já tratado (em ordem cronológica) e y;
não lê arquivo e não chama outra técnica.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "permutation"
NAME: str = "Permutation Importance"
SHORT: str = "Permutation"

N_ESTIMATORS: int = 500
MIN_SAMPLES_LEAF: int = 3
MAX_FEATURES: float = 0.5
N_SPLITS: int = 5
N_REPEATS: int = 20
RANDOM_STATE: int = 42

RANKING_RULE: str = (
    "Ordena pela queda média do R² fora da amostra (validação cronológica TimeSeriesSplit(5), "
    "20 permutações por dobra) em ordem decrescente: o Top 1 é a variável cujo embaralhamento "
    "mais degrada o desempenho preditivo."
)

CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        [
            "Maior queda média de R² na validação",
            "Top 1",
            "Variável mais indispensável para a capacidade preditiva fora da amostra.",
        ],
        [
            "Posições 1 a 3 por queda de R²",
            "Top 3",
            "Três variáveis que mais sustentam a generalização temporal do modelo.",
        ],
        [
            "Posições 4 e 5 por queda de R²",
            "Top 5",
            "Contribuem para a validação fora da amostra e fecham o núcleo curto.",
        ],
        [
            "Posições 6 a 10 por queda de R²",
            "Top 10",
            "Impacto pequeno ou instável na validação; só entram na lista ampliada.",
        ],
        [
            "Valor − 2·DP > 0",
            "Importante (queda consistente)",
            "A piora ao embaralhar supera dois desvios-padrão, indicando sinal estável entre dobras.",
        ],
        [
            "Valor > 0 e Valor − 2·DP ≤ 0",
            "Fraca",
            "Há queda média positiva, mas com variação alta entre dobras e repetições.",
        ],
        [
            "Valor ≤ 0",
            "Irrelevante (embaralhar não piora)",
            "Embaralhar a variável não reduz o R² (ou até o melhora levemente por ruído).",
        ],
    ],
    columns=CRITERIA_COLUMNS,
)

THEORY_HTML: str = """
<p>A <strong>Permutation Importance</strong> (importância por permutação) é a técnica extra
escolhida pelo grupo — alinhada ao exemplo do enunciado — para medir a relevância real das
variáveis <strong>fora da amostra</strong>, corrigindo o principal viés da importância por impureza
(MDI) da Random Forest.</p>

<p>Para cada dobra \\(d \\in \\{1, \\dots, 5\\}\\) da validação cronológica
<code>TimeSeriesSplit(5)</code>, treinamos a Random Forest (<code>n_estimators=500</code>,
<code>min_samples_leaf=3</code>, <code>max_features=0.5</code>) apenas nos jogos passados e
avaliamos o \\(R^2\\) de referência \\(s_d\\) nos jogos futuros de validação. Em seguida, para cada
variável \\(j\\), embaralhamos apenas a coluna \\(j\\) na validação por \\(R = 20\\) repetições e
calculamos a queda de desempenho:</p>
<p>$$\\text{PI}_{j, d, r} = s_d - s_{d, \\pi(j, r)}$$</p>
<p>A importância final é a média sobre todas as dobras e repetições
\\(\\overline{\\text{PI}}_j = \\frac{1}{5R}\\sum_{d=1}^{5}\\sum_{r=1}^{R} \\text{PI}_{j, d, r}\\),
acompanhada do desvio-padrão \\(\\text{DP}_j\\) entre as \\(5 \\times 20 = 100\\) avaliações.</p>

<p><strong>Por que escolher Permutation Importance.</strong> Enquanto o MDI mede quanto uma variável
ajudou a ajustar o <em>treino</em> (favorecendo variáveis contínuas com muitos valores únicos), a
permutação testa se a variável realmente faz falta para prever jogos <em>ainda não vistos</em>.
No basquete, se embaralhar <code>FG_PCT</code> derruba drasticamente o \\(R^2\\) na previsão de
<code>PTS</code>, temos evidência direta de importância fora da amostra; se embaralhar
<code>REST_DAYS</code> não piora (ou até melhora) o \\(R^2\\), a variável não contribui para a
generalização.</p>

<p><strong>Como ler.</strong> Valores positivos indicam piora do modelo quando a variável é
destruída. Classificamos como <em>Importante (queda consistente)</em> quando
\\(\\text{Valor} - 2\\cdot\\text{DP} > 0\\); <em>Fraca</em> quando \\(\\text{Valor} > 0\\) mas a
incerteza cruza zero; e <em>Irrelevante (embaralhar não piora)</em> quando \\(\\text{Valor} \\le 0\\).</p>

<p><strong>Vantagens.</strong> Avalia generalização fora da amostra, é agnóstica ao modelo e não
favorece artificialmente variáveis de alta cardinalidade.</p>

<p><strong>Limitações.</strong> Tem maior custo computacional; quando duas variáveis são fortemente
correlacionadas, embaralhar apenas uma delas pode subestimar sua importância (o modelo compensa pela
outra); e, em dobras pequenas (~12 jogos por dobra), o desvio-padrão tende a ser maior.</p>
"""


class _FastRFPredictor(RegressorMixin, BaseEstimator):
    """Envoltório sem overhead de validação/threads para predição repetida na permutação (idêntico a rf.predict)."""

    def __init__(self, forest: RandomForestRegressor):
        self.forest = forest
        self._trees = [est.tree_ for est in forest.estimators_]

    def fit(self, X, y):
        return self

    def predict(self, X):
        x32 = np.ascontiguousarray(X, dtype=np.float32)
        acc = np.zeros(x32.shape[0], dtype=np.float64)
        for tree in self._trees:
            acc += tree.predict(x32)[:, 0]
        return acc / len(self._trees)


def _classify(mean_drop: np.ndarray, std_drop: np.ndarray) -> list[str]:
    classes: list[str] = []
    for val, sd in zip(mean_drop, std_drop):
        if val - 2.0 * sd > 0.0:
            classes.append("Importante (queda consistente)")
        elif val > 0.0:
            classes.append("Fraca")
        else:
            classes.append("Irrelevante (embaralhar não piora)")
    return classes


def _rank_impl(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = N_ESTIMATORS,
    n_repeats: int = N_REPEATS,
    rf_n_jobs: int = -1,
) -> MethodResult:
    cols = list(X.columns)
    if not cols:
        empty = make_ranking([], [], [], [], {"Desvio-padrão": []})
        return MethodResult(
            method=KEY,
            ranking=empty,
            value_label="Queda média no R²",
            score_label="Queda média no R²",
            notes=["Nenhuma variável candidata disponível."],
            extra={"n_splits": 0, "n_repeats": n_repeats, "fold_means": []},
        )

    X_arr = X.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    n_splits = min(N_SPLITS, max(2, len(y_arr) - 2))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    fold_importances: list[np.ndarray] = []
    fold_means: list[list[float]] = []

    for train_idx, val_idx in tscv.split(X_arr):
        if len(val_idx) < 2 or np.std(y_arr[val_idx]) == 0:
            continue
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            max_features=MAX_FEATURES,
            oob_score=False,
            random_state=RANDOM_STATE,
            n_jobs=rf_n_jobs,
        )
        rf.fit(X_arr[train_idx], y_arr[train_idx])
        perm = permutation_importance(
            _FastRFPredictor(rf),
            X_arr[val_idx],
            y_arr[val_idx],
            n_repeats=n_repeats,
            random_state=RANDOM_STATE,
            scoring="r2",
            n_jobs=1,
        )
        fold_importances.append(perm.importances)
        fold_means.append([float(v) for v in perm.importances_mean])

    if fold_importances:
        all_drops = np.hstack(fold_importances)  # (n_features, n_valid_folds * n_repeats)
        mean_drop = all_drops.mean(axis=1)
        std_drop = (
            all_drops.std(axis=1, ddof=1)
            if all_drops.shape[1] > 1
            else np.zeros(len(cols), dtype=float)
        )
    else:
        mean_drop = np.zeros(len(cols), dtype=float)
        std_drop = np.zeros(len(cols), dtype=float)

    classes = _classify(mean_drop, std_drop)
    ranking = make_ranking(
        cols,
        mean_drop,
        mean_drop,
        classes,
        {"Desvio-padrão": std_drop},
    )

    n_consistent = int(sum(c == "Importante (queda consistente)" for c in classes))
    n_irrelevant = int(sum(c == "Irrelevante (embaralhar não piora)" for c in classes))
    notes: list[str] = [
        f"Avaliação fora da amostra em {len(fold_importances)} dobras cronológicas (TimeSeriesSplit) "
        f"× {n_repeats} permutações por dobra ({n_consistent} consistente(s), {n_irrelevant} irrelevante(s))."
    ]
    if n_consistent == 0:
        notes.append(
            "Nenhuma variável superou o critério Valor − 2·DP > 0: alta variabilidade entre dobras "
            "ou sinal preditivo limitado fora da amostra."
        )

    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="Queda média no R²",
        score_label="Queda média no R²",
        notes=notes,
        extra={
            "n_splits": len(fold_importances),
            "n_repeats": n_repeats,
            "fold_means": fold_means,
        },
    )


def _rank_fast(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Versão reduzida (100 árvores, 5 repetições) usada no bootstrap de estabilidade."""
    return _rank_impl(X, y, n_estimators=100, n_repeats=5, rf_n_jobs=1)


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Permutation Importance cronológica (TimeSeriesSplit(5), 20 repetições) sobre X e y."""
    return _rank_impl(X, y, n_estimators=N_ESTIMATORS, n_repeats=N_REPEATS, rf_n_jobs=-1)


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
