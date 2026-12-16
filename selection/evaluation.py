"""Avaliação da seleção de variáveis: estabilidade (bootstrap em blocos) e overfitting (TimeSeriesSplit).

Execução como script (`python -m selection.evaluation`) gera o resumo completo para BOS e NOP
nos 5 alvos principais e nos 2 modos, pronto para salvar em `docs/resultados_selecao.md`.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.fs_data import GROUP_TEAMS, MODES, RANDOM_STATE, var_label
from core.fs_formatting import fmt_number
from core.fs_preprocess import diagnose
from selection import DEFAULT_HYBRID, METHOD_KEYS, get_module, run_method
from selection.hybrid import hybrid_ranking

BLOCK_SIZE: int = 5
N_SPLITS: int = 5

EVALUATION_COLUMNS: list[str] = [
    "Conjunto",
    "Nº de variáveis",
    "Modelo",
    "R² treino",
    "R² validação",
    "MAE validação",
    "Diferença treino − validação",
]


def _block_bootstrap_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Sorteia blocos consecutivos de jogos (preservando autocorrelação local) até completar n linhas."""
    if n <= block_size:
        return rng.integers(0, n, size=n)
    max_start = n - block_size + 1
    n_blocks = int(math.ceil(n / block_size))
    starts = rng.integers(0, max_start, size=n_blocks)
    indices = np.concatenate([np.arange(s, s + block_size) for s in starts])
    return indices[:n]


@lru_cache(maxsize=64)
def _stability_cached(
    team: str,
    target: str,
    mode: str,
    window: int,
    treat: bool,
    methods: tuple[str, ...],
    n_boot: int,
    k: int,
) -> pd.DataFrame:
    diag = diagnose(team, target, mode, window, treat)
    X, y = diag.X, diag.y
    cols = list(X.columns)

    ordered_methods = list(dict.fromkeys(methods))
    active_methods: list[tuple[str, str, object]] = []
    for key in ordered_methods:
        mod = get_module(key)
        fn = getattr(mod, "_rank_fast", mod.rank)
        active_methods.append((key, str(mod.SHORT), fn))

    if not cols or not active_methods or n_boot <= 0:
        return pd.DataFrame(columns=["Variável", "Nome", "Média"])

    counts: dict[str, dict[str, int]] = {
        key: {var: 0 for var in cols} for key, _, _ in active_methods
    }
    valid_boots: dict[str, int] = {key: 0 for key, _, _ in active_methods}
    skipped: set[str] = set()

    rng = np.random.default_rng(RANDOM_STATE)
    n_obs = len(y)

    for _ in range(n_boot):
        # Garante amostra com variação no alvo
        idx = _block_bootstrap_indices(n_obs, BLOCK_SIZE, rng)
        y_b = y.iloc[idx].reset_index(drop=True)
        for _retry in range(10):
            if y_b.nunique() >= 2:
                break
            idx = _block_bootstrap_indices(n_obs, BLOCK_SIZE, rng)
            y_b = y.iloc[idx].reset_index(drop=True)
        X_b = X.iloc[idx].reset_index(drop=True)

        for key, _short, fn in active_methods:
            if key in skipped:
                continue
            try:
                res = fn(X_b, y_b)
            except NotImplementedError:
                skipped.add(key)
                warnings.warn(
                    f"Método '{key}' ainda não implementado (stub) e foi ignorado na estabilidade.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            top_vars = res.ranking.head(k)["Variável"].astype(str).tolist()
            for var in top_vars:
                if var in counts[key]:
                    counts[key][var] += 1
            valid_boots[key] += 1

    kept = [(key, short) for key, short, _ in active_methods if key not in skipped and valid_boots[key] > 0]
    if not kept:
        return pd.DataFrame(columns=["Variável", "Nome", "Média"])

    rows: list[dict] = []
    for var in cols:
        row: dict = {"Variável": var, "Nome": var_label(var)}
        pcts: list[float] = []
        for key, short in kept:
            pct = 100.0 * counts[key][var] / valid_boots[key]
            row[short] = pct
            pcts.append(pct)
        row["Média"] = float(np.mean(pcts))
        rows.append(row)

    short_cols = [short for _, short in kept]
    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["Média", "Variável"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    return df[["Variável", "Nome"] + short_cols + ["Média"]]


def stability(
    team: str,
    target: str,
    mode: str,
    window: int,
    treat: bool,
    methods: list[str],
    n_boot: int = 20,
    k: int = 5,
) -> pd.DataFrame:
    """Bootstrap em blocos de 5 jogos consecutivos (respeita o tempo).

    Colunas: 'Variável', 'Nome', uma coluna por método com '% das reamostragens no Top k' (0–100), 'Média'.
    """
    return _stability_cached(
        team, target, mode, int(window), bool(treat), tuple(methods), int(n_boot), int(k)
    ).copy()


def _make_models() -> list[tuple[str, object]]:
    return [
        (
            "Regressão Linear",
            Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())]),
        ),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=500,
                min_samples_leaf=3,
                max_features=0.5,
                oob_score=False,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]


def evaluate_subsets(
    team: str,
    target: str,
    mode: str,
    window: int,
    treat: bool,
    hybrid: pd.DataFrame,
) -> pd.DataFrame:
    """Compara Top 3, Top 5, Top 10 (do híbrido) e 'Todas as candidatas' com TimeSeriesSplit(5).

    Colunas: 'Conjunto', 'Nº de variáveis', 'Modelo' ("Regressão Linear" | "Random Forest"),
    'R² treino', 'R² validação', 'MAE validação', 'Diferença treino − validação'.
    """
    diag = diagnose(team, target, mode, window, treat)
    X, y = diag.X, diag.y
    y_arr = y.to_numpy(dtype=float)

    available_set = set(X.columns)
    if hybrid is not None and not hybrid.empty and "Variável" in hybrid.columns:
        hyb_sorted = (
            hybrid.sort_values("Posição híbrida")
            if "Posição híbrida" in hybrid.columns
            else hybrid
        )
        ordered = [str(v) for v in hyb_sorted["Variável"].tolist() if str(v) in available_set]
    else:
        ordered = list(X.columns)

    # Garante completude caso falte alguma candidata
    for col in X.columns:
        if col not in ordered:
            ordered.append(col)

    subsets: list[tuple[str, list[str]]] = [
        ("Top 3", ordered[:3]),
        ("Top 5", ordered[:5]),
        ("Top 10", ordered[:10]),
        ("Todas as candidatas", list(X.columns)),
    ]

    n_splits = min(N_SPLITS, max(2, len(y_arr) - 2))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    rows: list[dict] = []
    for subset_name, cols in subsets:
        X_sub = X[cols].to_numpy(dtype=float)
        for model_name, model in _make_models():
            train_r2s: list[float] = []
            val_r2s: list[float] = []
            val_maes: list[float] = []

            for train_idx, val_idx in tscv.split(X_sub):
                if len(val_idx) < 2 or np.std(y_arr[val_idx]) == 0:
                    continue
                if hasattr(model, "n_jobs"):
                    model.n_jobs = -1
                model.fit(X_sub[train_idx], y_arr[train_idx])
                if hasattr(model, "n_jobs"):
                    model.n_jobs = 1
                pred_train = model.predict(X_sub[train_idx])
                pred_val = model.predict(X_sub[val_idx])

                if np.std(y_arr[train_idx]) > 0:
                    train_r2s.append(float(r2_score(y_arr[train_idx], pred_train)))
                val_r2s.append(float(r2_score(y_arr[val_idx], pred_val)))
                val_maes.append(float(mean_absolute_error(y_arr[val_idx], pred_val)))

            mean_train_r2 = float(np.mean(train_r2s)) if train_r2s else float("nan")
            mean_val_r2 = float(np.mean(val_r2s)) if val_r2s else float("nan")
            mean_val_mae = float(np.mean(val_maes)) if val_maes else float("nan")
            gap = (
                mean_train_r2 - mean_val_r2
                if np.isfinite(mean_train_r2) and np.isfinite(mean_val_r2)
                else float("nan")
            )

            rows.append(
                {
                    "Conjunto": subset_name,
                    "Nº de variáveis": int(len(cols)),
                    "Modelo": model_name,
                    "R² treino": mean_train_r2,
                    "R² validação": mean_val_r2,
                    "MAE validação": mean_val_mae,
                    "Diferença treino − validação": gap,
                }
            )

    return pd.DataFrame(rows, columns=EVALUATION_COLUMNS)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Converte DataFrame em tabela Markdown com formatação pt-BR (3 casas, vírgula decimal)."""
    if df.empty:
        return "_Nenhuma linha._"
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for h in headers:
            v = row[h]
            if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append(fmt_number(float(v), 3))
            else:
                cells.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_results_markdown(
    teams: list[str] | None = None,
    targets: list[str] | None = None,
    modes: list[str] | None = None,
    window: int = 5,
    treat: bool = True,
) -> str:
    """Gera o relatório oficial em Markdown com todos os resultados reais sobre o CSV."""
    teams = teams or list(GROUP_TEAMS)
    targets = targets or ["PTS", "AST", "REB", "FG3M", "TOV"]
    modes = modes or ["mesmo_jogo", "proximo_jogo"]

    out: list[str] = [
        "# Resultados da Seleção de Variáveis (Pessoa 3)",
        "",
        "Saída oficial gerada diretamente por `python -m selection.evaluation` sobre "
        "`data/stats_times_regular_final.csv` (`random_state = 42`, validação estritamente "
        "cronológica com `TimeSeriesSplit(n_splits=5)`, tratamento ativado, janela = 5 no modo preditivo).",
        "",
        f"> **Métodos no ranking híbrido padrão (`DEFAULT_HYBRID`):** `{', '.join(DEFAULT_HYBRID)}`.",
        "",
    ]

    section_idx = 0
    for team in teams:
        for target in targets:
            for mode in modes:
                section_idx += 1
                diag = diagnose(team, target, mode, window, treat)
                mode_desc = MODES.get(mode, mode)
                out.append("---")
                out.append(
                    f"## {section_idx}. {team} — Alvo `{target}` ({var_label(target)}) — `{mode}`"
                )
                out.append("")
                out.append(
                    f"- **Modo:** {mode_desc} | **Observações (`n`):** `{diag.params['n_obs']}` | "
                    f"**Candidatas:** `{diag.params['n_candidatas_antes']}` → `{diag.params['n_candidatas_depois']}` após tratamento"
                )
                out.append("")

                out.append("### Variáveis removidas no tratamento (`diagnose.removed`)")
                out.append("")
                if diag.removed.empty:
                    out.append("_Nenhuma variável removida nesta configuração._")
                else:
                    out.append(_df_to_markdown(diag.removed))
                out.append("")

                results = {}
                skipped: list[str] = []
                for key in METHOD_KEYS:
                    try:
                        results[key] = run_method(key, team, target, mode, window, treat)
                    except NotImplementedError:
                        skipped.append(key)

                if skipped:
                    out.append(f"> Métodos ignorados (stub): `{', '.join(skipped)}`")
                    out.append("")

                out.append("### Top 5 por técnica (8 métodos)")
                out.append("")
                top5_rows: list[dict] = []
                for key in METHOD_KEYS:
                    if key not in results:
                        continue
                    res = results[key]
                    mod = get_module(key)
                    top5 = res.ranking.head(5)
                    itens = [
                        f"{int(r['Posição'])}. `{r['Variável']}` ({fmt_number(r['Valor'], 3)})"
                        for _, r in top5.iterrows()
                    ]
                    top5_rows.append(
                        {
                            "Método": mod.SHORT,
                            "Métrica": res.value_label,
                            "Top 5 (posição, código e valor)": " · ".join(itens),
                        }
                    )
                out.append(_df_to_markdown(pd.DataFrame(top5_rows)))
                out.append("")

                hyb_methods = [m for m in DEFAULT_HYBRID if m in results]
                if len(hyb_methods) >= 2:
                    hyb = hybrid_ranking(results, hyb_methods)
                    out.append(f"### Ranking híbrido (`DEFAULT_HYBRID = {hyb_methods}`)")
                    out.append("")
                    out.append(_df_to_markdown(hyb))
                    out.append("")

                    ev = evaluate_subsets(team, target, mode, window, treat, hyb)
                    out.append("### Validação cronológica dos subconjuntos (`evaluate_subsets`)")
                    out.append("")
                    out.append(_df_to_markdown(ev))
                    out.append("")

    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Executa os 8 métodos, o ranking híbrido e a validação cronológica para BOS e NOP."
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Caminho opcional para salvar a saída Markdown (ex.: docs/resultados_selecao.md).",
    )
    parser.add_argument("--janela", type=int, default=5)
    args = parser.parse_args()

    md = build_results_markdown(window=args.janela, treat=True)
    if args.out:
        target_path = Path(args.out)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(md, encoding="utf-8")
        print(f"Relatório salvo em {target_path} ({len(md.splitlines())} linhas).")
    else:
        print(md)
