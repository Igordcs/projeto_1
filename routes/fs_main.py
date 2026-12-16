"""Projeto 3 — rotas de entrada: /projeto3/ (início) e /projeto3/metodologia."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Blueprint, render_template

from core.fs_data import (
    BASE_CANDIDATES,
    GROUP_TEAMS,
    LEAKAGE_REASONS,
    LEAKAGE_RULES,
    MODES,
    TARGETS,
    TEAMS,
    VAR_UNITS,
    WINDOWS,
    load_games_fs,
    var_label,
)
from core.fs_formatting import df_to_html, fmt_number
from core.fs_preprocess import (
    IRRELEVANT_THRESHOLD,
    LOW_VARIABILITY_THRESHOLD,
    NEAR_DUPLICATE_THRESHOLD,
    diagnose,
)
from selection import DEFAULT_HYBRID, METHOD_FAMILIES, METHOD_KEYS, get_module

fs_main_bp = Blueprint("fs_main", __name__, url_prefix="/projeto3")

_ABBR = {"Boston Celtics": "BOS", "New Orleans Pelicans": "NOP"}
_SUMMARY_VARS = ["PTS", "AST", "REB", "FG3M", "FG_PCT", "TOV", "STL", "BLK"]


def _team_frames() -> list[tuple[str, pd.DataFrame]]:
    games = load_games_fs()
    frames = [(_ABBR[t], games[games["TEAM_NAME"] == t]) for t in GROUP_TEAMS]
    frames.append(("Liga (30 times)", games))
    return frames


@lru_cache(maxsize=1)
def _index_context() -> dict:
    games = load_games_fs()
    group = games[games["TEAM_NAME"].isin(GROUP_TEAMS)]
    frames = _team_frames()

    summary = pd.DataFrame({"Variável": _SUMMARY_VARS})
    summary["Unidade"] = [VAR_UNITS[v] for v in _SUMMARY_VARS]
    for name, df in frames:
        summary[f"Média — {name}"] = [float(df[v].mean()) for v in _SUMMARY_VARS]

    methods = pd.DataFrame({
        "Técnica": [get_module(k).NAME for k in METHOD_KEYS],
        "Família (PDF)": [METHOD_FAMILIES[k] for k in METHOD_KEYS],
        "No híbrido padrão": ["Sim" if k in DEFAULT_HYBRID else "Não" for k in METHOD_KEYS],
    })

    return {
        "n_bos": int((group["TEAM_NAME"] == GROUP_TEAMS[0]).sum()),
        "n_nop": int((group["TEAM_NAME"] == GROUP_TEAMS[1]).sum()),
        "n_total": int(len(games)),
        "n_teams": len(TEAMS),
        "data_ini": games["GAME_DATE"].min().strftime("%d/%m/%Y"),
        "data_fim": games["GAME_DATE"].max().strftime("%d/%m/%Y"),
        "n_targets": len(TARGETS),
        "n_candidates": len(BASE_CANDIDATES),
        "targets": [(t, var_label(t)) for t in TARGETS],
        "tabela_medias": df_to_html(summary, caption="Médias por jogo na temporada regular 2025-26 (proporção 0–1 em FG_PCT)."),
        "tabela_metodos": df_to_html(methods, caption="As 8 técnicas do Projeto 3 e a família de métodos do PDF a que pertencem."),
    }


def _identity_share(df: pd.DataFrame, kind: str) -> float:
    if kind == "pts":
        ok = df["PTS"] == 2 * df["FGM"] + df["FG3M"] + df["FTM"]
    elif kind == "reb":
        ok = df["REB"] == df["OREB"] + df["DREB"]
    else:
        made, att, pct = {"fg": ("FGM", "FGA", "FG_PCT"), "fg3": ("FG3M", "FG3A", "FG3_PCT"),
                          "ft": ("FTM", "FTA", "FT_PCT")}[kind]
        ok = (df[made] / df[att] - df[pct]).abs() <= 0.0005 + 1e-9
    return 100 * float(ok.mean())


@lru_cache(maxsize=1)
def _metodologia_context() -> dict:
    frames = _team_frames()

    identities = [
        ("PTS = 2·FGM + FG3M + FTM", "Exata", "pts"),
        ("REB = OREB + DREB", "Exata", "reb"),
        ("FG_PCT = FGM / FGA", "Até o arredondamento (3 casas)", "fg"),
        ("FG3_PCT = FG3M / FG3A", "Até o arredondamento (3 casas)", "fg3"),
        ("FT_PCT = FTM / FTA", "Até o arredondamento (3 casas)", "ft"),
    ]
    ident = pd.DataFrame({"Identidade": [i[0] for i in identities], "Tipo": [i[1] for i in identities]})
    for name, df in frames:
        ident[f"% dos jogos em que vale — {name}"] = [_identity_share(df, i[2]) for i in identities]

    leak_rows = []
    for target in TARGETS:
        removed = LEAKAGE_RULES[target]
        leak_rows.append({
            "Alvo": f"{target} — {var_label(target)}",
            "Candidatas removidas por vazamento": ", ".join(removed) if removed else "nenhuma",
            "Motivo": "; ".join(LEAKAGE_REASONS[(target, v)] for v in removed) if removed
                      else "Nenhuma candidata compõe o alvo por definição.",
        })
    leak = pd.DataFrame(leak_rows)

    lowvar_rows, dup_rows = [], []
    for name, df in frames:
        share_240 = 100 * float((df["MIN"] == 240).mean())
        lowvar_rows.append({"Conjunto": name, "Jogos": int(len(df)),
                            "% dos jogos com MIN = 240": share_240,
                            "Removida (> 90%)?": "Sim" if share_240 > 100 * LOW_VARIABILITY_THRESHOLD else "Não"})
        r = float(np.corrcoef(df["FTM"], df["FTA"])[0, 1])
        dup_rows.append({"Conjunto": name, "|r(FTM, FTA)|": abs(r),
                         "Quase duplicadas (≥ 0,90)?": "Sim" if abs(r) >= NEAR_DUPLICATE_THRESHOLD else "Não"})

    candidates = pd.DataFrame({
        "Variável": BASE_CANDIDATES,
        "Unidade": [VAR_UNITS[c] for c in BASE_CANDIDATES],
        "Origem": ["Derivada (MATCHUP)" if c == "HOME" else "Derivada (GAME_DATE)" if c == "REST_DAYS"
                   else "CSV" for c in BASE_CANDIDATES],
    })

    example = diagnose(GROUP_TEAMS[0], "PTS")
    example_pred = diagnose(GROUP_TEAMS[0], "PTS", "proximo_jogo", 5)

    return {
        "tabela_identidades": df_to_html(ident, caption="Verificação das identidades nos dados do CSV."),
        "tabela_vazamento": df_to_html(leak, caption="Regra de vazamento aplicada a cada alvo (modo explicativo)."),
        "tabela_baixa_var": df_to_html(pd.DataFrame(lowvar_rows),
                                       caption="Baixa variabilidade de MIN (240 minutos = jogo sem prorrogação)."),
        "tabela_duplicadas": df_to_html(pd.DataFrame(dup_rows), caption="Correlação entre lances livres convertidos e tentados."),
        "tabela_candidatas": df_to_html(candidates, caption="As 21 candidatas base (o alvo nunca é candidato de si mesmo)."),
        "tabela_exemplo": df_to_html(example.removed, caption="Exemplo real: Boston Celtics, alvo PTS, modo explicativo."),
        "tabela_exemplo_pred": df_to_html(example_pred.removed, caption="Exemplo real: Boston Celtics, alvo PTS, modo preditivo (janela 5)."),
        "ex_antes": example.params["n_candidatas_antes"],
        "ex_depois": example.params["n_candidatas_depois"],
        "ex_pred_antes": example_pred.params["n_candidatas_antes"],
        "ex_pred_depois": example_pred.params["n_candidatas_depois"],
        "ex_pred_obs": example_pred.params["n_obs"],
        "modes": MODES,
        "windows": WINDOWS,
        "lowvar_pct": fmt_number(100 * LOW_VARIABILITY_THRESHOLD, 0),
        "dup_thr": fmt_number(NEAR_DUPLICATE_THRESHOLD, 2),
        "irr_thr": fmt_number(IRRELEVANT_THRESHOLD, 1),
    }


@fs_main_bp.route("/")
def index():
    """Início do Projeto 3: problema, técnicas, dados e navegação."""
    return render_template("projeto3/index.html", active_page="fs_index", **_index_context())


@fs_main_bp.route("/metodologia")
def metodologia():
    """Decisões metodológicas do Projeto 3, tratamento das variáveis e seleção × redução de dimensionalidade."""
    return render_template("projeto3/metodologia.html", active_page="fs_metodologia", **_metodologia_context())
