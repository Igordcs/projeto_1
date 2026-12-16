"""Projeto 3 — páginas de resultados da seleção de variáveis (Pessoa 4).

Rotas: /projeto3/selecao, /hibrido, /qualidade, /comparacao-times e /relatorio.
Todo cálculo vem de `diagnose`, `run_method`, `hybrid_ranking`, `stability` e `evaluate_subsets`
(já cacheados); aqui só se lê a query string, monta tabelas/gráficos e chama os textos.
"""

from __future__ import annotations

import html
from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Blueprint, render_template, request, url_for

from content.fs_interpretacoes import (
    CRITICA,
    LIMITACOES,
    MEDE,
    analise_fixa,
    jaccard,
    recomendar_conjunto,
    texto_antes_depois,
    texto_avaliacao,
    texto_comparacao_times,
    texto_concordancia,
    texto_doze_problemas,
    texto_estabilidade,
    texto_hibrido,
    texto_metodo,
    texto_qualidade,
    texto_resumo_relatorio,
)
from core.fs_charts import (
    correlation_heatmap,
    distribution_chart,
    evaluation_chart,
    hybrid_bar,
    hybrid_heatmap,
    importance_chart,
    lasso_path_chart,
    pvalue_chart,
    ranking_bar,
    scatter_target,
    stability_heatmap,
    team_comparison_chart,
    vif_chart,
)
from core.fs_data import (
    DEFAULT_MODE,
    DEFAULT_TARGET,
    DEFAULT_TEAM,
    DEFAULT_TOP,
    DEFAULT_WINDOW,
    GROUP_TEAMS,
    MODES,
    TARGETS,
    TEAMS,
    TOP_OPTIONS,
    WINDOWS,
    var_label,
)
from core.fs_formatting import df_to_html, fmt_number, fmt_pvalue
from core.fs_preprocess import diagnose
from selection import DEFAULT_HYBRID, METHOD_FAMILIES, METHOD_KEYS, get_module, run_method
from selection.base import top_k
from selection.evaluation import evaluate_subsets, stability
from selection.hybrid import HYBRID_CRITERIA, HYBRID_RULE, hybrid_ranking

fs_bp = Blueprint("fs", __name__, url_prefix="/projeto3")

DEFAULT_TEAM_B = "New Orleans Pelicans"
DEFAULT_METODO = "pearson"
ABA_GERAL = "geral"
RESUMO_ALVOS = ["PTS", "AST", "REB", "FG3M", "TOV"]
ERRO_COL = {
    "mutual_info": "Desvio entre execuções",
    "random_forest": "Desvio entre árvores",
    "permutation": "Desvio-padrão",
}
AVISO_LENTO = (
    '<div class="alert alert-secondary small">A primeira carga de uma configuração pode levar alguns '
    "segundos (ou mais, se muitas técnicas forem escolhidas). Depois ela fica em cache.</div>"
)


# ---------------------------------------------------------------------------
# Parâmetros
# ---------------------------------------------------------------------------

def _parse_int(raw: str | None) -> int | None:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _parse_params() -> dict:
    """Lê e valida a query string. Valor inválido volta ao padrão (nunca erro 500)."""
    a = request.args

    time = a.get("time", DEFAULT_TEAM)
    if time not in TEAMS:
        time = DEFAULT_TEAM
    alvo = a.get("alvo", DEFAULT_TARGET)
    if alvo not in TARGETS:
        alvo = DEFAULT_TARGET
    modo = a.get("modo", DEFAULT_MODE)
    if modo not in MODES:
        modo = DEFAULT_MODE
    janela = _parse_int(a.get("janela"))
    if janela not in WINDOWS:
        janela = DEFAULT_WINDOW
    tratamento = a.get("tratamento", "1").strip() != "0"
    top = _parse_int(a.get("top"))
    if top not in TOP_OPTIONS:
        top = DEFAULT_TOP

    metodo = a.get("metodo", DEFAULT_METODO)
    if metodo not in METHOD_KEYS and metodo != ABA_GERAL:
        metodo = DEFAULT_METODO

    escolhidos: list[str] = []
    for m in a.getlist("metodos"):
        if m in METHOD_KEYS and m not in escolhidos:
            escolhidos.append(m)
    aviso_metodos = False
    if len(escolhidos) < 2:
        aviso_metodos = "metodos" in a
        escolhidos = list(DEFAULT_HYBRID)
    escolhidos = [m for m in METHOD_KEYS if m in escolhidos]

    time_b = a.get("time_b", DEFAULT_TEAM_B)
    if time_b not in TEAMS:
        time_b = DEFAULT_TEAM_B
    if time_b == time:
        time_b = GROUP_TEAMS[0] if time == GROUP_TEAMS[1] else GROUP_TEAMS[1]

    return {
        "time": time,
        "alvo": alvo,
        "modo": modo,
        "janela": int(janela),
        "tratamento": bool(tratamento),
        "top": int(top),
        "metodo": metodo,
        "metodos": escolhidos,
        "aviso_metodos": aviso_metodos,
        "time_b": time_b,
        "var": a.get("var", ""),
        "estab": a.get("estab", "") == "1",
        "resumo": a.get("resumo", "") == "1",
    }


def _diag(params: dict, time: str | None = None):
    return diagnose(
        time or params["time"], params["alvo"], params["modo"], params["janela"], params["tratamento"]
    )


def _escolher_var(params: dict, diag, preferida: str | None = None) -> str:
    colunas = list(diag.X.columns)
    if params["var"] in colunas:
        return params["var"]
    if preferida in colunas:
        return str(preferida)
    return colunas[0] if colunas else ""


def _modo_curto(modo: str) -> str:
    return MODES[modo].split(" — ")[0]


def _contexto(params: dict, diag, time: str | None = None) -> str:
    p = diag.params
    trat = "tratamento ligado" if params["tratamento"] else "tratamento desligado"
    modo = _modo_curto(params["modo"])
    if params["modo"] == "proximo_jogo":
        modo += f" (janela {params['janela']})"
    return (
        f"{time or params['time']} · alvo: {var_label(params['alvo'])} · {modo} · {trat} · "
        f"{p['n_candidatas_depois']} candidatas · {p['n_obs']} jogos"
    )


# ---------------------------------------------------------------------------
# Controles
# ---------------------------------------------------------------------------

def _controles(params: dict, diag, *, show: set[str], contexto: str) -> dict:
    mostrados = {
        "time": "time" in show,
        "time_b": "time_b" in show,
        "metodo": "metodo" in show,
        "metodos": "metodos" in show,
        "var": "var" in show,
    }
    ocultos: list[tuple[str, str]] = []
    for nome in ("metodo", "metodos", "time_b", "var"):
        if not mostrados[nome]:
            ocultos.extend((nome, v) for v in request.args.getlist(nome))
    if params["modo"] != "proximo_jogo":
        ocultos.append(("janela", str(params["janela"])))

    return {
        **{f"show_{k}": v for k, v in mostrados.items()},
        "show_janela": params["modo"] == "proximo_jogo",
        "grupo": list(GROUP_TEAMS),
        "outros": [t for t in TEAMS if t not in GROUP_TEAMS],
        "alvos": [(t, var_label(t)) for t in TARGETS],
        "modos": list(MODES.items()),
        "janelas": WINDOWS,
        "tops": TOP_OPTIONS,
        "tecnicas": [("geral", "Visão geral (8 técnicas)")] if "geral" in show else [],
        "metodos_opcoes": [(k, get_module(k).NAME) for k in METHOD_KEYS],
        "vars": [(c, var_label(c)) for c in diag.X.columns],
        "p": params,
        "ocultos": ocultos,
        "resumo": contexto,
    }


def _secao(ident: str, titulo: str, resultados: str, interpretacao: str) -> dict:
    return {"id": ident, "titulo": titulo, "resultados": resultados, "interpretacao": interpretacao}


def _chart(func, *args, **kwargs) -> str:
    try:
        return func(*args, **kwargs)
    except NotImplementedError:
        return '<div class="alert alert-secondary">Gráfico ainda não disponível.</div>'
    except Exception as exc:
        return f'<div class="alert alert-warning">Gráfico indisponível: {html.escape(str(exc))}</div>'


def _run(key: str, params: dict, diag_time: str | None = None):
    return run_method(
        key,
        diag_time or params["time"],
        params["alvo"],
        params["modo"],
        params["janela"],
        params["tratamento"],
    )


def _results(keys: list[str], params: dict, time: str | None = None) -> dict:
    out = {}
    for k in keys:
        try:
            out[k] = _run(k, params, time)
        except NotImplementedError:
            continue
    return out


def _alerta(texto: str, tipo: str = "warning") -> str:
    return f'<div class="alert alert-{tipo} py-2 mb-2">{html.escape(texto)}</div>'


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------

def _fmt_cel(col: str, val) -> str:
    if col == "p-valor":
        return fmt_pvalue(val)
    if isinstance(val, (bool, np.bool_)):
        return "Sim" if val else "Não"
    if col in {"Posição", "Eliminada na rodada"}:
        return "—" if pd.isna(val) else str(int(val))
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return fmt_number(val)
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return "—"
    return str(val)


def _ranking_html(ranking: pd.DataFrame) -> str:
    """Ranking completo com selos .badge-top."""
    cols = list(ranking.columns)
    num = {
        c: pd.api.types.is_numeric_dtype(ranking[c]) and not pd.api.types.is_bool_dtype(ranking[c])
        for c in cols
    }
    partes = [
        '<div class="table-responsive"><table class="table table-sm table-striped table-hover tabela-padrao">',
        "<caption>Ranking completo: todas as candidatas, da melhor para a pior.</caption><thead><tr>",
    ]
    for c in cols:
        attr = ' class="text-end"' if num[c] else ""
        partes.append(f"<th{attr}>{html.escape(str(c))}</th>")
    partes.append("</tr></thead><tbody>")
    for _, row in ranking.iterrows():
        partes.append("<tr>")
        for c in cols:
            val = row[c]
            if c == "Top":
                texto = str(val)
                if texto == "—":
                    cel = "—"
                else:
                    classe = "top-" + texto.split()[-1]
                    cel = f'<span class="badge-top {classe}">{html.escape(texto)}</span>'
            else:
                cel = html.escape(_fmt_cel(str(c), val))
            attr = ' class="text-end"' if num[c] else ""
            partes.append(f"<td{attr}>{cel}</td>")
        partes.append("</tr>")
    partes.append("</tbody></table></div>")
    return "".join(partes)


def _tabelas_top(result) -> str:
    cols = ["Posição", "Nome", "Valor", "Classificação"]
    blocos = []
    for k in (3, 5, 10):
        t = top_k(result, k)[cols]
        blocos.append(f'<div class="col-12 col-xl-4">{df_to_html(t, caption=f"Top {k}")}</div>')
    return '<div class="row g-3">' + "".join(blocos) + "</div>"


def _criterios_html(mod) -> str:
    return (
        '<div class="criterios"><div class="criterios-titulo">Tabela de critérios: o que faz uma variável ser '
        "Top 1, Top 3, Top 5 ou Top 10</div>"
        + df_to_html(mod.CRITERIA)
        + f'<p class="small mb-0 mt-2"><strong>Regra do ranking.</strong> {html.escape(mod.RANKING_RULE)}</p></div>'
    )


def _top_hibrido(hyb: pd.DataFrame, k: int) -> pd.DataFrame:
    cols = ["Posição híbrida", "Nome", "Posição média", "Vezes no Top 5", "Consistência"]
    return hyb.sort_values("Posição híbrida").head(k)[cols]


# ---------------------------------------------------------------------------
# /projeto3/selecao
# ---------------------------------------------------------------------------

def _graficos_metodo(key: str, res, diag, params: dict, ctx: str, var: str) -> str:
    k = params["top"]
    mod = get_module(key)
    partes: list[str] = []
    if key in {"pearson", "spearman"}:
        partes.append(_chart(ranking_bar, res.ranking, k, mod.NAME, res.value_label, ctx))
        partes.append(_chart(correlation_heatmap, diag.X, diag.y, key, ctx))
    elif key == "pvalue":
        partes.append(_chart(pvalue_chart, res.ranking, k))
        e = res.extra
        partes.append(
            df_to_html(
                pd.DataFrame(
                    [
                        {
                            "R²": e.get("r2"),
                            "R² ajustado": e.get("r2_adj"),
                            "p-valor": e.get("f_pvalue"),
                            "Observações": e.get("n_obs"),
                            "Candidatas": e.get("n_vars"),
                        }
                    ]
                ),
                caption="Ajuste do modelo completo (p-valor do teste F)",
            )
        )
    elif key == "vif":
        partes.append(_chart(vif_chart, res.ranking))
        ordem = res.extra.get("eliminated_order") or []
        if ordem:
            partes.append(
                df_to_html(
                    pd.DataFrame({"Ordem": range(1, len(ordem) + 1), "Variável": ordem}),
                    caption="Ordem de eliminação (maior VIF primeiro)",
                    int_cols=["Ordem"],
                )
            )
    elif key in ERRO_COL:
        partes.append(_chart(importance_chart, res.ranking, k, mod.NAME, ERRO_COL[key]))
    elif key == "lasso":
        partes.append(_chart(lasso_path_chart, res.extra.get("path"), res.extra.get("alpha", float("nan"))))
        partes.append(_chart(ranking_bar, res.ranking, k, mod.NAME, res.value_label, ctx))
    if var:
        partes.append(_chart(scatter_target, diag.X, diag.y, var, diag.meta))
    return "".join(partes)


def _visao_geral(params: dict, diag, ctx: str) -> list[dict]:
    resultados = _results(list(METHOD_KEYS), params)
    linhas = []
    for pos in range(1, 6):
        linha: dict = {"Posição": pos}
        for key, res in resultados.items():
            if pos <= len(res.ranking):
                r = res.ranking.iloc[pos - 1]
                linha[get_module(key).SHORT] = f"{r['Nome']} ({fmt_number(r['Valor'])})"
            else:
                linha[get_module(key).SHORT] = "—"
        linhas.append(linha)
    tabela = df_to_html(pd.DataFrame(linhas), caption="Top 5 de cada técnica, lado a lado (valor entre parênteses)")
    famil = pd.DataFrame(
        {
            "Técnica": [get_module(k).NAME for k in resultados],
            "Família": [METHOD_FAMILIES[k] for k in resultados],
            "O que mede": [MEDE[k] for k in resultados],
        }
    )
    return [
        _secao(
            "visao-geral",
            "Visão geral — Top 5 das 8 técnicas",
            tabela + df_to_html(famil),
            texto_concordancia(resultados, 5, ctx),
        ),
    ]


@fs_bp.route("/selecao")
def selecao():
    params = _parse_params()
    diag = _diag(params)
    ctx = _contexto(params, diag)
    var = _escolher_var(params, diag, None)
    secoes: list[dict] = []
    ficha = None

    if params["metodo"] == ABA_GERAL:
        secoes = _visao_geral(params, diag, ctx)
        var = ""
    else:
        key = params["metodo"]
        mod = get_module(key)
        res = _run(key, params)
        if not params["var"] or params["var"] not in diag.X.columns:
            var = str(res.ranking.iloc[0]["Variável"]) if len(res.ranking) else var
        ficha = {
            "key": key,
            "nome": mod.NAME,
            "familia": METHOD_FAMILIES[key],
            "mede": MEDE[key],
            "criterios": _criterios_html(mod),
            "link_relatorio": url_for("fs.relatorio") + f"#metodo-{key}",
        }
        notas = "".join(_alerta(n) for n in res.notes)
        secoes.append(
            _secao(
                "top",
                "Top 3, Top 5 e Top 10",
                _tabelas_top(res) + _ranking_html(res.ranking),
                texto_metodo(key, res, params["top"], ctx),
            )
        )
        secoes.append(
            _secao(
                "graficos",
                f"Gráficos — {mod.NAME}",
                notas + _graficos_metodo(key, res, diag, params, ctx, var),
                f"<p>Na configuração selecionada ({html.escape(ctx)}), os gráficos acima mostram o Top {params['top']} "
                "e a dispersão da variável escolhida contra o alvo. " + html.escape(CRITICA[key]) + "</p>",
            )
        )
        fixa = analise_fixa(params["time"], params["alvo"], params["modo"])
        if fixa and params["tratamento"]:
            secoes.append(_secao("analise-grupo", "Análise do grupo", "", fixa))

    controles = _controles(params, diag, show={"time", "metodo", "var", "geral"}, contexto=ctx)
    controles["p"] = {**params, "var": var}
    abas = [(ABA_GERAL, "Visão geral")] + [(k, get_module(k).SHORT) for k in METHOD_KEYS]
    return render_template(
        "projeto3/selecao.html",
        secoes=secoes,
        ficha=ficha,
        controles=controles,
        abas=abas,
        metodo=params["metodo"],
        aviso_lento=AVISO_LENTO,
        link_abas={k: url_for("fs.selecao", **{**request.args.to_dict(), "metodo": k}) for k, _ in abas},
        active_page="fs_selecao",
    )


# ---------------------------------------------------------------------------
# /projeto3/hibrido
# ---------------------------------------------------------------------------

def _hibrido(params: dict, time: str | None = None, treat: bool | None = None):
    p = {**params, "tratamento": params["tratamento"] if treat is None else treat}
    results = _results(params["metodos"], p, time)
    usados = [m for m in params["metodos"] if m in results]
    return hybrid_ranking(results, usados), usados


@fs_bp.route("/hibrido")
def hibrido():
    params = _parse_params()
    diag = _diag(params)
    ctx = _contexto(params, diag)
    k = params["top"]
    hyb, usados = _hibrido(params)

    avisos = ""
    if params["aviso_metodos"]:
        avisos += _alerta("Escolha pelo menos 2 técnicas: usei o padrão (Pearson, Random Forest, Permutation e LASSO).")
    if "vif" in usados:
        avisos += _alerta(
            "O VIF mede redundância, não relevância. Ele entrou no híbrido porque você escolheu, "
            "mas uma variável com VIF baixo não é necessariamente importante para o alvo.",
            "info",
        )

    topos = (
        '<div class="row g-3">'
        + "".join(
            f'<div class="col-12 col-xl-4">{df_to_html(_top_hibrido(hyb, n), caption=f"Top {n} híbrido")}</div>'
            for n in (3, 5, 10)
        )
        + "</div>"
    )
    regra = (
        '<div class="criterios"><div class="criterios-titulo">Critérios do ranking híbrido</div>'
        f"{df_to_html(HYBRID_CRITERIA)}<p class=\"small mb-0 mt-2\"><strong>Regra.</strong> "
        f"{html.escape(HYBRID_RULE)}</p></div>"
    )
    secoes = [
        _secao(
            "ranking-hibrido",
            "Ranking híbrido",
            avisos
            + df_to_html(hyb, caption="Posição de cada variável em cada técnica, posição média e consistência")
            + regra
            + topos
            + _chart(hybrid_heatmap, hyb, k)
            + _chart(hybrid_bar, hyb, k),
            texto_hibrido(hyb, usados, ctx),
        )
    ]

    if params["estab"]:
        stab = stability(
            params["time"],
            params["alvo"],
            params["modo"],
            params["janela"],
            params["tratamento"],
            usados,
            n_boot=20,
            k=k,
        )
        secoes.append(
            _secao(
                "estabilidade",
                "Estabilidade das variáveis (bootstrap em blocos)",
                df_to_html(stab, caption=f"% das reamostragens em que a variável fica no Top {k}")
                + _chart(stability_heatmap, stab),
                texto_estabilidade(stab, ctx, k),
            )
        )
    else:
        link = url_for("fs.hibrido", **{**request.args.to_dict(flat=False), "estab": ["1"]})
        secoes.append(
            _secao(
                "estabilidade",
                "Estabilidade das variáveis (bootstrap em blocos)",
                '<div class="alert alert-secondary">O bootstrap refaz o ranking 20 vezes com blocos de 5 jogos '
                f'consecutivos e leva alguns segundos. <a class="btn btn-sm btn-primary ms-2" href="{link}#estabilidade">'
                "Calcular estabilidade</a></div>",
                "<p>A estabilidade verifica o problema de instabilidade das variáveis: ela mostra em que percentual "
                "das reamostragens cada variável continua no Top k de cada técnica.</p>",
            )
        )

    ev = evaluate_subsets(
        params["time"], params["alvo"], params["modo"], params["janela"], params["tratamento"], hyb
    )
    rec = recomendar_conjunto(ev)
    destaque = ""
    if rec:
        destaque = (
            '<div class="alert alert-success"><strong>Seleção definitiva recomendada:</strong> '
            f'{html.escape(rec["conjunto"])} ({rec["n"]} variáveis), com R² de validação médio de '
            f'{fmt_number(rec["r2_val"])} e diferença treino − validação de {fmt_number(rec["gap"])}.</div>'
        )
    secoes.append(
        _secao(
            "selecao-definitiva",
            "Seleção definitiva (validação cronológica)",
            destaque
            + df_to_html(ev, caption="Top 3, Top 5, Top 10 e todas as candidatas — TimeSeriesSplit(5)")
            + _chart(evaluation_chart, ev),
            texto_avaliacao(ev, ctx),
        )
    )

    fixa = analise_fixa(params["time"], params["alvo"], params["modo"])
    if fixa and params["tratamento"]:
        secoes.append(_secao("analise-grupo", "Análise do grupo", "", fixa))

    controles = _controles(params, diag, show={"time", "metodos"}, contexto=ctx)
    return render_template(
        "projeto3/hibrido.html",
        secoes=secoes,
        controles=controles,
        aviso_lento=AVISO_LENTO,
        active_page="fs_hibrido",
    )


# ---------------------------------------------------------------------------
# /projeto3/qualidade
# ---------------------------------------------------------------------------

def _primeira_linha(df: pd.DataFrame, problema: str) -> dict:
    sub = df[df["Problema"] == problema]
    return sub.iloc[0].to_dict() if len(sub) else {}


def _doze_problemas(params: dict, diag, hyb: pd.DataFrame) -> pd.DataFrame:
    checks = diag.checks
    nomes = {
        "leak": "Data leakage (vazamento de dados)",
        "red": "Redundância de variáveis",
        "var": "Variáveis com baixa variabilidade",
        "out": "Outliers",
        "aus": "Dados ausentes",
        "ass": "Distribuições assimétricas",
        "esc": "Variáveis com escalas diferentes",
        "irr": "Variáveis irrelevantes",
        "vies": "Viés de seleção",
    }
    ch = {k: _primeira_linha(checks, v) for k, v in nomes.items()}

    vif = _run("vif", params)
    valores = pd.to_numeric(vif.ranking["Valor"], errors="coerce")
    altos = int(((valores > 10) | np.isinf(valores)).sum())
    medios = int(((valores > 5) & (valores <= 10)).sum())
    multi = {
        "Problema": "Multicolinearidade",
        "Como foi verificado": "VIF de cada candidata contra as demais (módulo vif).",
        "Resultado": f"{altos} candidata(s) com VIF acima de 10 e {medios} entre 5 e 10.",
        "Tratamento": "Pares quase duplicados (|r| ≥ 0,90) saem no tratamento; o VIF restante é mostrado e interpretado, "
        "não removido.",
    }

    ev = evaluate_subsets(
        params["time"], params["alvo"], params["modo"], params["janela"], params["tratamento"], hyb
    )
    rec = recomendar_conjunto(ev)
    if rec:
        over_res = (
            f"Diferença treino − validação média: {fmt_number(rec['gap_todas'])} com todas as candidatas e "
            f"{fmt_number(rec['gap'])} com o {rec['conjunto']}."
        )
    else:
        over_res = "Não calculado."
    over = {
        "Problema": "Overfitting",
        "Como foi verificado": "R² de treino × validação em TimeSeriesSplit(5), por subconjunto e por modelo.",
        "Resultado": over_res,
        "Tratamento": "Validação sempre cronológica, LASSO com penalização L1 e escolha de um subconjunto menor.",
    }

    stab = stability(
        params["time"],
        params["alvo"],
        params["modo"],
        params["janela"],
        params["tratamento"],
        ["pearson", "mutual_info", "lasso"],
        n_boot=20,
        k=5,
    )
    if stab is not None and not stab.empty:
        cols = [c for c in stab.columns if c not in {"Variável", "Nome", "Média"}]
        mx = stab[cols].max(axis=1)
        inst_res = (
            f"{int((mx >= 80).sum())} variável(is) ficam no Top 5 em ≥ 80% das reamostragens de alguma técnica "
            f"e {int(((mx > 0) & (mx < 60)).sum())} aparecem e somem (< 60%)."
        )
    else:
        inst_res = "Não calculado."
    inst = {
        "Problema": "Instabilidade das variáveis",
        "Como foi verificado": "Bootstrap em blocos de 5 jogos (20 reamostragens; Pearson, MI e LASSO).",
        "Resultado": inst_res,
        "Tratamento": "Variáveis instáveis são sinalizadas e não devem ser tratadas como achado firme.",
    }

    ordem = [
        multi,
        ch["red"],
        ch["leak"],
        over,
        ch["irr"],
        ch["var"],
        ch["out"],
        ch["aus"],
        ch["ass"],
        inst,
        ch["esc"],
        ch["vies"],
    ]
    return pd.DataFrame(ordem)[["Problema", "Como foi verificado", "Resultado", "Tratamento"]]


def _hib_como_ranking(hyb: pd.DataFrame) -> pd.DataFrame:
    return hyb.sort_values("Posição híbrida")[["Variável", "Nome"]].reset_index(drop=True)


@fs_bp.route("/qualidade")
def qualidade():
    params = _parse_params()
    diag = _diag(params)
    ctx = _contexto(params, diag)
    var = _escolher_var(params, diag, None)

    hyb, _ = _hibrido(params)
    tabela12 = _doze_problemas(params, diag, hyb)

    removidas = ""
    if diag.removed.empty:
        removidas = _alerta("Nenhuma variável foi removida nesta configuração.", "success")
    else:
        for _, r in diag.removed.iterrows():
            removidas += (
                '<div class="alerta-problema"><strong>'
                f"{html.escape(var_label(r['Variável']))} ({html.escape(str(r['Variável']))})</strong> — "
                f"{html.escape(str(r['Problema']))}. <em>Critério:</em> {html.escape(str(r['Regra/critério']))}. "
                f"<em>Observado:</em> {html.escape(str(r['Valor observado']))}. "
                f"<em>Tratamento:</em> {html.escape(str(r['Tratamento']))}</div>"
            )

    bruto = {**params, "tratamento": False}
    tratado = {**params, "tratamento": True}
    p_sem, p_com = _run("pearson", bruto), _run("pearson", tratado)
    h_sem, _ = _hibrido(params, treat=False)
    h_com, _ = _hibrido(params, treat=True)

    def _lado(sem, com):
        return pd.DataFrame(
            {
                "Posição": range(1, 6),
                "Sem tratamento": sem["Nome"].head(5).tolist(),
                "Com tratamento": com["Nome"].head(5).tolist(),
            }
        )

    tab_pearson = df_to_html(_lado(p_sem.ranking, p_com.ranking), caption="Top 5 de Pearson")
    tab_hib = df_to_html(
        _lado(h_sem.sort_values("Posição híbrida"), h_com.sort_values("Posição híbrida")),
        caption="Top 5 do ranking híbrido",
    )
    d_sem, d_com = _diag(bruto), _diag(tratado)
    antes_depois = (
        '<div class="row g-3"><div class="col-12 col-xl-6">'
        + tab_pearson
        + '</div><div class="col-12 col-xl-6">'
        + tab_hib
        + "</div></div>"
        + _chart(correlation_heatmap, d_sem.X, d_sem.y, "pearson", "antes do tratamento")
        + _chart(correlation_heatmap, d_com.X, d_com.y, "pearson", "depois do tratamento")
    )
    ctx_com = _contexto({**params, "tratamento": True}, d_com)
    texto_ad = texto_antes_depois(p_sem.ranking, p_com.ranking, "Pearson", ctx_com) + texto_antes_depois(
        _hib_como_ranking(h_sem), _hib_como_ranking(h_com), "o ranking híbrido", ctx_com
    )

    quality = df_to_html(diag.quality, caption="Estatísticas, assimetria e valores atípicos de cada candidata")
    dist = _chart(distribution_chart, diag.X, var) if var else ""

    secoes = [
        _secao(
            "doze-problemas",
            'Os 12 problemas do "Sempre verifique"',
            df_to_html(tabela12, caption="Verificação dos 12 problemas e tratamento aplicado"),
            texto_doze_problemas(tabela12, ctx),
        ),
        _secao(
            "removidas",
            "Variáveis redundantes, inadequadas ou problemáticas",
            removidas,
            texto_qualidade(diag, ctx),
        ),
        _secao("antes-depois", "Antes × depois do tratamento", antes_depois, texto_ad),
        _secao(
            "qualidade",
            "Qualidade das candidatas",
            quality + dist,
            f"<p>{html.escape('Na configuração selecionada (' + ctx + ')')}, a tabela mostra média, desvio-padrão, "
            "coeficiente de variação, assimetria, valores atípicos e a fração do valor mais frequente de cada "
            "candidata. O gráfico mostra a distribuição da variável escolhida, com boxplot marginal.</p>",
        ),
    ]
    controles = _controles(params, diag, show={"time", "var"}, contexto=ctx)
    controles["p"] = {**params, "var": var}
    return render_template(
        "projeto3/qualidade.html",
        secoes=secoes,
        controles=controles,
        aviso_lento=AVISO_LENTO,
        active_page="fs_qualidade",
    )


# ---------------------------------------------------------------------------
# /projeto3/comparacao-times
# ---------------------------------------------------------------------------

@fs_bp.route("/comparacao-times")
def comparacao_times():
    params = _parse_params()
    diag = _diag(params)
    ctx = _contexto(params, diag)
    a, b = params["time"], params["time_b"]
    k = params["top"]

    hyb_a, _ = _hibrido(params, a)
    hyb_b, _ = _hibrido(params, b)

    def _tab(hyb, time):
        return df_to_html(_top_hibrido(hyb, 10), caption=f"Top 10 híbrido — {time}")

    lado = (
        '<div class="row g-3"><div class="col-12 col-xl-6">'
        + _tab(hyb_a, a)
        + '</div><div class="col-12 col-xl-6">'
        + _tab(hyb_b, b)
        + "</div></div>"
    )

    def _codigos(hyb, n):
        return hyb.sort_values("Posição híbrida").head(n)["Variável"].tolist()

    linhas = []
    for n in TOP_OPTIONS:
        ca, cb = _codigos(hyb_a, n), _codigos(hyb_b, n)
        linhas.append(
            {
                "Conjunto": f"Top {n}",
                "Jaccard": jaccard(ca, cb),
                "Em comum": len(set(ca) & set(cb)),
                f"Só em {a}": ", ".join(var_label(c) for c in ca if c not in cb) or "—",
                f"Só em {b}": ", ".join(var_label(c) for c in cb if c not in ca) or "—",
            }
        )
    jac = df_to_html(
        pd.DataFrame(linhas),
        caption="Índice de Jaccard entre os Top 3, Top 5 e Top 10 (|A∩B| / |A∪B|)",
        int_cols=["Em comum"],
    )

    secoes = [
        _secao(
            "comparacao",
            f"{a} × {b}",
            _chart(team_comparison_chart, hyb_a, hyb_b, a, b, k) + lado + jac,
            texto_comparacao_times(hyb_a, hyb_b, a, b, k, ctx),
        ),
    ]
    controles = _controles(params, diag, show={"time", "time_b", "metodos"}, contexto=ctx)
    return render_template(
        "projeto3/comparacao_times.html",
        secoes=secoes,
        controles=controles,
        aviso_lento=AVISO_LENTO,
        active_page="fs_comparacao",
    )


# ---------------------------------------------------------------------------
# /projeto3/relatorio
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _resumo_hibrido(times: tuple[str, ...], alvos: tuple[str, ...]) -> pd.DataFrame:
    linhas = []
    for time in times:
        for alvo in alvos:
            p = {
                "alvo": alvo,
                "modo": "mesmo_jogo",
                "janela": DEFAULT_WINDOW,
                "tratamento": True,
                "metodos": list(DEFAULT_HYBRID),
            }
            hyb, _ = _hibrido(p, time)
            top = hyb.sort_values("Posição híbrida").head(5)["Nome"].tolist()
            linhas.append({"Time": time, "Alvo": var_label(alvo), "Top 5 híbrido": ", ".join(top)})
    return pd.DataFrame(linhas)


@fs_bp.route("/relatorio")
def relatorio():
    params = _parse_params()
    diag = _diag(params)
    ctx = _contexto(params, diag)

    blocos = []
    for key in METHOD_KEYS:
        mod = get_module(key)
        blocos.append(
            f'<div id="metodo-{key}" class="mb-4"><h3 class="h5">{html.escape(mod.NAME)} '
            f'<span class="badge text-bg-secondary">{html.escape(METHOD_FAMILIES[key])}</span></h3>'
            f"{mod.THEORY_HTML}{_criterios_html(mod)}</div>"
        )
    blocos.append(
        '<div id="metodo-hibrido" class="mb-2"><h3 class="h5">Ranking híbrido '
        '<span class="badge text-bg-secondary">Agregação de posições (Borda)</span></h3>'
        f'<p>{html.escape(HYBRID_RULE)}</p><div class="criterios">{df_to_html(HYBRID_CRITERIA)}</div></div>'
    )

    if params["resumo"]:
        resumo = _resumo_hibrido(tuple(GROUP_TEAMS), tuple(RESUMO_ALVOS))
        resumo_html = df_to_html(
            resumo,
            caption="Top 5 híbrido (Pearson, RF, Permutation e LASSO), modo explicativo, tratamento ligado",
        )
    else:
        link = url_for("fs.relatorio", resumo="1")
        resumo, resumo_html = (
            None,
            '<div class="alert alert-secondary">A tabela-resumo calcula o ranking híbrido de Boston Celtics e '
            "New Orleans Pelicans para PTS, AST, REB, FG3M e TOV. Ela pode levar alguns segundos na primeira vez e "
            f'depois fica em cache. <a class="btn btn-sm btn-primary ms-2" href="{link}#resultados">Calcular</a></div>',
        )

    limitacoes = (
        "<ul>"
        + "".join(f"<li><strong>{html.escape(t)}.</strong> {html.escape(d)}</li>" for t, d in LIMITACOES)
        + "</ul>"
    )
    unica = (
        "<p><strong>Não existe uma única técnica correta.</strong> Cada técnica responde a uma pergunta diferente "
        "(relação linear, monotônica, condicional, não linear, redundância), por isso o ranking híbrido combina várias "
        "e a estabilidade e a validação cronológica ajudam a decidir.</p>"
        "<p><strong>Seleção de variáveis não é redução de dimensionalidade.</strong> Aqui escolhemos algumas das "
        "variáveis originais e descartamos o resto; a PCA cria novas variáveis (combinações de todas as originais), "
        "perdendo a leitura direta no basquete. "
        f'Veja a <a href="{url_for("fs_main.metodologia")}">metodologia</a>.</p>'
    )
    secoes = [
        _secao(
            "criterios",
            "1. Critérios matemáticos das técnicas",
            "".join(blocos),
            "<p>Cada técnica traz a teoria, a fórmula, a tabela de critérios e a regra do ranking. "
            "O ranking híbrido combina as posições obtidas em cada técnica.</p>",
        ),
        _secao("resultados", "2. Resultados", resumo_html, texto_resumo_relatorio(resumo)),
        _secao(
            "limitacoes",
            "3. Limitações encontradas",
            limitacoes,
            "<p>Estas limitações valem para todas as páginas do Projeto 3 e devem acompanhar qualquer conclusão.</p>",
        ),
        _secao("conclusao", "4. Seleção × redução de dimensionalidade", unica, ""),
    ]
    controles = _controles(params, diag, show={"time"}, contexto=ctx)
    return render_template(
        "projeto3/relatorio.html",
        secoes=secoes,
        controles=controles,
        active_page="fs_relatorio",
    )
