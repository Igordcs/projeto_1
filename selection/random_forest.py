"""Random Forest Feature Importance (MDI — Mean Decrease in Impurity).

Módulo independente. `rank` só recebe X já tratado (em ordem cronológica) e y;
não lê arquivo e não chama outra técnica.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "random_forest"
NAME: str = "Random Forest Feature Importance"
SHORT: str = "RF"

N_ESTIMATORS: int = 500
MIN_SAMPLES_LEAF: int = 3
MAX_FEATURES: float = 0.5
RANDOM_STATE: int = 42
N_SPLITS: int = 5

RANKING_RULE: str = (
    "Ordena pela importância média de redução de impureza (MDI, soma igual a 1) em ordem decrescente: "
    "o Top 1 é a variável que mais reduz a variância do alvo nos cortes das 500 árvores."
)

CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        [
            "Maior importância MDI entre as candidatas",
            "Top 1",
            "Variável que mais contribui para reduzir a variância do alvo ao longo das 500 árvores.",
        ],
        [
            "Posições 1 a 3 por MDI",
            "Top 3",
            "Núcleo principal de preditores não lineares e de interações capturados pela floresta.",
        ],
        [
            "Posições 4 e 5 por MDI",
            "Top 5",
            "Contribuem de forma relevante em parte das árvores, compondo o conjunto curto.",
        ],
        [
            "Posições 6 a 10 por MDI",
            "Top 10",
            "Importância secundária; entram na lista ampliada, mas com menor peso nos cortes.",
        ],
        [
            "Importância ≥ 2/p (dobro da média uniforme)",
            "Alta",
            "Recebe pelo menos o dobro do peso esperado caso todas as p variáveis fossem equivalentes.",
        ],
        [
            "1/p ≤ Importância < 2/p",
            "Acima da média",
            "Contribuição superior ao patamar uniforme (1/p), indicando sinal útil acima do ruído médio.",
        ],
        [
            "Importância < 1/p",
            "Abaixo da média",
            "Contribuição inferior à divisão igualitária; baixa prioridade isolada para a seleção.",
        ],
    ],
    columns=CRITERIA_COLUMNS,
)

THEORY_HTML: str = """
<p>A <strong>Random Forest</strong> (floresta aleatória) combina um conjunto de árvores de decisão treinadas
em reamostras bootstrap dos jogos e com subconjuntos aleatórios de variáveis em cada divisão.
No basquete, cada árvore pode capturar regras não lineares e interações (por exemplo, jogos com alto
aproveitamento de arremessos <em>e</em> baixo número de turnovers gerando pontuação muito acima da média).</p>

<p>Em cada nó interno \\(t\\) de uma árvore, a divisão usando a variável \\(j\\) reduz a impureza
(medida pela variância do alvo \\(y\\)) em:</p>
<p>$$\\Delta I(t) = I(t) - \\frac{n_L}{n_t} I(t_L) - \\frac{n_R}{n_t} I(t_R)$$</p>
<p>onde \\(I(t) = \\frac{1}{n_t}\\sum_{i \\in t}(y_i - \\bar{y}_t)^2\\) é a variância no nó \\(t\\), e
\\(n_L, n_R\\) são as quantidades de jogos nos nós filhos esquerdo e direito.
A importância <strong>MDI</strong> (<em>Mean Decrease in Impurity</em>) da variável \\(j\\) é a soma
dessas reduções ponderadas por \\(n_t / n\\) em todas as \\(B = 500\\) árvores, normalizada para que
\\(\\sum_{j=1}^{p} \\text{MDI}_j = 1\\).</p>

<p><strong>Hiperparâmetros adotados.</strong> Usamos <code>n_estimators=500</code> para estabilizar
as importâncias médias; <code>min_samples_leaf=3</code> porque cada time tem apenas ~74 jogos (evita
folhas com 1 jogo e reduz overfitting); <code>max_features=0.5</code> para descorrelacionar as árvores e
permitir que variáveis fortes não ofusquem completamente as demais; <code>oob_score=True</code> para obter
uma estimativa fora da amostra (<em>out-of-bag</em>); e <code>random_state=42</code> para reprodutibilidade.
A validação cruzada usa <code>TimeSeriesSplit(5)</code> (estritamente cronológica).</p>

<p><strong>Como ler.</strong> A referência uniforme é \\(1/p\\) (com \\(p\\) candidatas). Variáveis com
MDI \\(\\ge 2/p\\) são classificadas como <em>Alta</em>; entre \\(1/p\\) e \\(2/p\\), <em>Acima da média</em>;
abaixo de \\(1/p\\), <em>Abaixo da média</em>. O desvio entre árvores mostra o quanto a importância oscila
de uma árvore para outra.</p>

<p><strong>Vantagens.</strong> Captura relações não lineares e interações automaticamente, é invariante à
escala das variáveis e resistente a outliers nas candidatas.</p>

<p><strong>Limitações.</strong> O MDI é calculado sobre os dados de treino, tende a favorecer variáveis
contínuas ou com muitos valores distintos (em detrimento de binárias como <code>HOME</code>) e divide
a importância entre variáveis correlacionadas. Por isso, complementamos a floresta com a
<strong>Permutation Importance</strong> fora da amostra.</p>
"""


def _build_forest(
    n_estimators: int = N_ESTIMATORS, oob_score: bool = True, n_jobs: int = -1
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MAX_FEATURES,
        oob_score=oob_score,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )


def _classify(importances: np.ndarray) -> list[str]:
    p = len(importances)
    if p == 0:
        return []
    baseline = 1.0 / p
    classes: list[str] = []
    for imp in importances:
        if imp >= 2.0 * baseline:
            classes.append("Alta")
        elif imp >= baseline:
            classes.append("Acima da média")
        else:
            classes.append("Abaixo da média")
    return classes


def _cv_r2_chronological(X_arr: np.ndarray, y_arr: np.ndarray, n_estimators: int) -> float:
    n_samples = len(y_arr)
    n_splits = min(N_SPLITS, max(2, n_samples - 2)) if n_samples >= 4 else 0
    if n_splits < 2:
        return float("nan")
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores: list[float] = []
    for train_idx, val_idx in tscv.split(X_arr):
        if len(val_idx) < 2 or np.std(y_arr[val_idx]) == 0:
            continue
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            max_features=MAX_FEATURES,
            oob_score=False,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_arr[train_idx], y_arr[train_idx])
        pred = model.predict(X_arr[val_idx])
        scores.append(float(r2_score(y_arr[val_idx], pred)))
    return float(np.mean(scores)) if scores else float("nan")


def _rank_impl(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = N_ESTIMATORS,
    compute_cv: bool = True,
    oob_score: bool = True,
    n_jobs: int = -1,
) -> MethodResult:
    cols = list(X.columns)
    if not cols:
        empty = make_ranking([], [], [], [], {"Desvio entre árvores": []})
        return MethodResult(
            method=KEY,
            ranking=empty,
            value_label="Importância (MDI)",
            score_label="Importância (MDI)",
            notes=["Nenhuma variável candidata disponível."],
            extra={"oob_r2": float("nan"), "cv_r2": float("nan"), "train_r2": float("nan")},
        )

    X_arr = X.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)

    rf = _build_forest(n_estimators=n_estimators, oob_score=oob_score, n_jobs=n_jobs)
    rf.fit(X_arr, y_arr)

    importances = np.asarray(rf.feature_importances_, dtype=float)
    tree_imps = np.asarray([est.feature_importances_ for est in rf.estimators_], dtype=float)
    std_trees = (
        tree_imps.std(axis=0, ddof=1)
        if tree_imps.shape[0] > 1
        else np.zeros(len(cols), dtype=float)
    )

    train_r2 = float(rf.score(X_arr, y_arr)) if np.std(y_arr) > 0 else float("nan")
    oob_r2 = float(rf.oob_score_) if hasattr(rf, "oob_score_") else float("nan")
    cv_r2 = _cv_r2_chronological(X_arr, y_arr, n_estimators=n_estimators) if compute_cv else float("nan")

    classes = _classify(importances)
    ranking = make_ranking(
        cols,
        importances,
        importances,
        classes,
        {"Desvio entre árvores": std_trees},
    )

    notes: list[str] = []
    if np.isfinite(train_r2) and np.isfinite(cv_r2):
        gap = train_r2 - cv_r2
        notes.append(
            f"Desempenho da floresta ({n_estimators} árvores): R² treino = {train_r2:.3f}, "
            f"OOB R² = {oob_r2:.3f}, R² validação cronológica (TimeSeriesSplit) = {cv_r2:.3f}."
        )
        if cv_r2 < 0:
            notes.append(
                "R² de validação negativo indica que o alvo tem baixo poder preditivo com estas candidatas; "
                "interprete as importâncias MDI com cautela."
            )
        elif gap > 0.25:
            notes.append(
                f"Diferença expressiva entre treino e validação ({gap:.3f}): sinal de sobreajuste (overfitting) "
                "no conjunto de treino."
            )

    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="Importância (MDI)",
        score_label="Importância (MDI)",
        notes=notes,
        extra={
            "oob_r2": oob_r2,
            "cv_r2": cv_r2,
            "train_r2": train_r2,
        },
    )


def _rank_fast(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Versão reduzida (100 árvores, sem OOB/CV extra) usada apenas no bootstrap de estabilidade."""
    return _rank_impl(X, y, n_estimators=100, compute_cv=False, oob_score=False, n_jobs=1)


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Random Forest Feature Importance (MDI) sobre X já tratado e y em ordem cronológica."""
    return _rank_impl(X, y, n_estimators=N_ESTIMATORS, compute_cv=True, oob_score=True, n_jobs=-1)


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
