"""LASSO Regression (regularização L1 com seleção cronológica de alpha).

Módulo independente. `rank` só recebe X já tratado (em ordem cronológica) e y;
não lê arquivo e não chama outra técnica.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoCV, lasso_path
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from selection.base import CRITERIA_COLUMNS, MethodResult, make_ranking

KEY: str = "lasso"
NAME: str = "LASSO Regression"
SHORT: str = "LASSO"

N_ALPHAS: int = 100
MAX_ITER: int = 50000
RANDOM_STATE: int = 42
N_SPLITS: int = 5
ZERO_TOL: float = 1e-10

RANKING_RULE: str = (
    "Ordena primeiro as variáveis selecionadas (coeficiente ≠ 0) por |coeficiente padronizado| decrescente. "
    "As variáveis zeradas vêm sempre depois, ordenadas pelo maior α de entrada no caminho de regularização."
)

CRITERIA: pd.DataFrame = pd.DataFrame(
    [
        [
            "Maior |coeficiente padronizado| entre as selecionadas",
            "Top 1",
            "Maior efeito linear direto sobre o alvo após padronização e penalização L1.",
        ],
        [
            "Posições 1 a 3 no ranking do LASSO",
            "Top 3",
            "Três variáveis com maior peso padronizado sobrevivente (ou entrada mais precoce no caminho).",
        ],
        [
            "Posições 4 e 5 no ranking do LASSO",
            "Top 5",
            "Completam o subconjunto enxuto selecionado com controle de complexidade.",
        ],
        [
            "Posições 6 a 10 no ranking do LASSO",
            "Top 10",
            "Variáveis com menor efeito padronizado ou zeradas apenas em penalizações mais fortes.",
        ],
        [
            "Coeficiente padronizado > 0 no α escolhido",
            "Selecionada (efeito positivo)",
            "Sobreviveu à regularização L1 com associação positiva em relação ao alvo.",
        ],
        [
            "Coeficiente padronizado < 0 no α escolhido",
            "Selecionada (efeito negativo)",
            "Sobreviveu à regularização L1 com associação negativa em relação ao alvo.",
        ],
        [
            "Coeficiente padronizado = 0 no α escolhido",
            "Eliminada (coeficiente zerado)",
            "A penalização L1 reduziu seu peso exatamente a zero; ordenada pela ordem de entrada no caminho.",
        ],
    ],
    columns=CRITERIA_COLUMNS,
)

THEORY_HTML: str = """
<p>O <strong>LASSO</strong> (<em>Least Absolute Shrinkage and Selection Operator</em>) é uma regressão
linear regularizada que penaliza a soma dos módulos dos coeficientes (norma \\(\\ell_1\\)), realizando
simultaneamente ajuste do modelo e seleção automática de variáveis.</p>

<p>Com as candidatas padronizadas em z-score (<code>StandardScaler</code>), o LASSO resolve:</p>
<p>$$\\min_{\\beta_0, \\beta} \\frac{1}{2n}\\lVert y - \\beta_0 - X\\beta \\rVert_2^2 + \\alpha \\lVert \\beta \\rVert_1$$</p>
<p>onde \\(\\lVert \\beta \\rVert_1 = \\sum_{j=1}^{p} |\\beta_j|\\) e \\(\\alpha > 0\\) controla a intensidade
da penalização.</p>

<p><strong>Por que a norma \\(\\ell_1\\) zera coeficientes.</strong> Geometricamente, a restrição
\\(\\sum_j |\\beta_j| \\le t\\) forma um losango (poliedro com vértices sobre os eixos coordenados).
As curvas de nível elípticas do erro quadrático tendem a tangenciar essa região exatamente nos vértices,
onde uma ou mais coordenadas são rigorosamente zero — diferentemente da regularização Ridge (\\(\\ell_2\\),
esférica), que apenas encolhe os pesos sem zerá-los.</p>

<p><strong>Escolha de \\(\\alpha\\) e combate ao overfitting.</strong> O valor de \\(\\alpha\\) é escolhido
automaticamente por <code>LassoCV</code> com <code>TimeSeriesSplit(5)</code> (validação estritamente
cronológica, sem embaralhar jogos). Penalizar coeficientes fracos ou redundantes reduz a variância das
estimativas e protege contra <em>overfitting</em> em amostras pequenas (~74 jogos por time).
A padronização prévia é indispensável porque \\(\\alpha\\) penaliza todas as variáveis igualmente:
sem <code>StandardScaler</code>, variáveis em escala pequena (como <code>FG_PCT</code>, entre 0 e 1)
teriam coeficientes numericamente grandes e seriam punidas de forma injusta.</p>

<p><strong>Exemplo no basquete.</strong> Ao explicar pontos (<code>PTS</code>) dos Celtics, variáveis
fortemente associadas ao volume e à eficiência ofensiva mantêm coeficientes diferentes de zero mesmo sob
penalização, enquanto estatísticas redundantes ou com baixo sinal são zeradas e ranqueadas pelo maior
\\(\\alpha\\) em que entram no caminho de regularização.</p>

<p><strong>Vantagens.</strong> Faz seleção embutida (<em>embedded</em>), gera modelos parcimoniosos e
interpretáveis (coeficientes padronizados comparáveis entre si) e ajuda a conter overfitting.</p>

<p><strong>Limitações.</strong> Captura apenas relações lineares; diante de duas variáveis altamente
correlacionadas, tende a escolher arbitrariamente uma delas e zerar a outra; e, quando o alvo tem pouco
sinal linear (comum no modo preditivo), pode zerar todas as candidatas.</p>
"""


def _lasso_cv_alpha_kwargs(n_alphas: int) -> dict:
    """Compatível com scikit-learn <= 1.6 (n_alphas) e >= 1.7/1.9 (alphas=int)."""
    params = inspect.signature(LassoCV.__init__).parameters
    if "n_alphas" in params:
        return {"n_alphas": n_alphas}
    return {"alphas": n_alphas}


def _compute_entry_alphas(
    alphas_path: np.ndarray, coefs_path: np.ndarray
) -> np.ndarray:
    """Para cada variável, devolve o maior α em que |coef| > ZERO_TOL (0.0 se nunca entra)."""
    n_features = coefs_path.shape[0]
    order = np.argsort(alphas_path)[::-1]
    alphas_desc = alphas_path[order]
    coefs_desc = np.abs(coefs_path[:, order])

    entry = np.zeros(n_features, dtype=float)
    for j in range(n_features):
        nz = np.flatnonzero(coefs_desc[j] > ZERO_TOL)
        if len(nz) > 0:
            entry[j] = float(alphas_desc[nz[0]])
    return entry


def _cv_r2_for_alpha(
    X_arr: np.ndarray, y_arr: np.ndarray, alpha: float, max_iter: int
) -> float:
    n_samples = len(y_arr)
    n_splits = min(N_SPLITS, max(2, n_samples - 2)) if n_samples >= 4 else 0
    if n_splits < 2:
        return float("nan")
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for train_idx, val_idx in tscv.split(X_arr):
            if len(val_idx) < 2 or np.std(y_arr[val_idx]) == 0:
                continue
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("lasso", Lasso(alpha=alpha, max_iter=max_iter, random_state=RANDOM_STATE)),
                ]
            )
            pipe.fit(X_arr[train_idx], y_arr[train_idx])
            pred = pipe.predict(X_arr[val_idx])
            scores.append(float(r2_score(y_arr[val_idx], pred)))
    return float(np.mean(scores)) if scores else float("nan")


def _rank_impl(
    X: pd.DataFrame,
    y: pd.Series,
    n_alphas: int = N_ALPHAS,
    max_iter: int = MAX_ITER,
    compute_cv_r2: bool = True,
) -> MethodResult:
    cols = list(X.columns)
    if not cols:
        empty = make_ranking([], [], [], [], {"α de entrada no caminho": []})
        return MethodResult(
            method=KEY,
            ranking=empty,
            value_label="Coeficiente padronizado",
            score_label="|coef.| (ou ordem de entrada)",
            notes=["Nenhuma variável candidata disponível."],
            extra={
                "alpha": float("nan"),
                "path": pd.DataFrame(columns=["alpha"]),
                "cv_r2": float("nan"),
                "n_selected": 0,
            },
        )

    X_arr = X.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    n_splits = min(N_SPLITS, max(2, len(y_arr) - 2))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lasso",
                LassoCV(
                    cv=tscv,
                    max_iter=max_iter,
                    random_state=RANDOM_STATE,
                    **_lasso_cv_alpha_kwargs(n_alphas),
                ),
            ),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipe.fit(X_arr, y_arr)

    lasso_cv: LassoCV = pipe.named_steps["lasso"]
    scaler: StandardScaler = pipe.named_steps["scaler"]
    best_alpha = float(lasso_cv.alpha_)

    raw_coefs = np.asarray(lasso_cv.coef_, dtype=float)
    coefs = np.where(np.abs(raw_coefs) > ZERO_TOL, raw_coefs, 0.0)
    selected_mask = coefs != 0.0
    n_selected = int(selected_mask.sum())
    n_zeroed = int(len(cols) - n_selected)

    # Caminho de regularização nas mesmas variáveis padronizadas e grade de alphas
    X_scaled = scaler.transform(X_arr)
    y_centered = y_arr - float(np.mean(y_arr))
    alphas_grid = np.asarray(lasso_cv.alphas_, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        alphas_path, coefs_path, _ = lasso_path(
            X_scaled, y_centered, alphas=alphas_grid, max_iter=max_iter
        )

    entry_alphas = _compute_entry_alphas(alphas_path, coefs_path)

    path_df = pd.DataFrame(coefs_path.T, columns=cols)
    path_df.insert(0, "alpha", alphas_path)

    # Score: selecionadas usam |coef|; zeradas ficam estritamente abaixo do menor |coef| não nulo,
    # ordenadas pelo maior alpha de entrada no caminho de regularização.
    abs_coefs = np.abs(coefs)
    max_entry = float(entry_alphas.max()) if len(entry_alphas) else 0.0
    if n_selected > 0:
        min_selected = float(abs_coefs[selected_mask].min())
        zero_cap = min_selected * 0.5
        if max_entry > 0:
            zero_scores = zero_cap * (entry_alphas / (max_entry * 1.05))
        else:
            zero_scores = np.zeros(len(cols), dtype=float)
        scores = np.where(selected_mask, abs_coefs, zero_scores)
    else:
        scores = (entry_alphas / max_entry) if max_entry > 0 else np.zeros(len(cols), dtype=float)

    classes: list[str] = []
    for c in coefs:
        if c > 0:
            classes.append("Selecionada (efeito positivo)")
        elif c < 0:
            classes.append("Selecionada (efeito negativo)")
        else:
            classes.append("Eliminada (coeficiente zerado)")

    ranking = make_ranking(
        cols,
        coefs,
        scores,
        classes,
        {"α de entrada no caminho": entry_alphas},
    )

    cv_r2 = (
        _cv_r2_for_alpha(X_arr, y_arr, best_alpha, max_iter=max_iter)
        if compute_cv_r2
        else float("nan")
    )

    notes: list[str] = [
        f"LASSO zerou {n_zeroed} de {len(cols)} variáveis (α escolhido = {best_alpha:.4f})."
    ]
    if n_selected == 0:
        notes.append(
            "Nenhuma variável sobreviveu: o alvo é pouco previsível com essas candidatas nesta configuração."
        )

    return MethodResult(
        method=KEY,
        ranking=ranking,
        value_label="Coeficiente padronizado",
        score_label="|coef.| (ou entrada no caminho)",
        notes=notes,
        extra={
            "alpha": best_alpha,
            "path": path_df,
            "cv_r2": cv_r2,
            "n_selected": n_selected,
        },
    )


def _rank_fast(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """Versão reduzida (grade menor, sem recálculo extra de CV R²) usada no bootstrap de estabilidade."""
    return _rank_impl(X, y, n_alphas=40, max_iter=15000, compute_cv_r2=False)


def rank(X: pd.DataFrame, y: pd.Series) -> MethodResult:
    """LASSO Regression com StandardScaler e LassoCV cronológico (TimeSeriesSplit(5))."""
    return _rank_impl(X, y, n_alphas=N_ALPHAS, max_iter=MAX_ITER, compute_cv_r2=True)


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
