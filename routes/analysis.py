"""Páginas de resultado do clustering: Partes 1, 2 e 3 e a comparação (Pessoa 4)."""

from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
from flask import Blueprint, render_template, request

from content.interpretacoes import (
    analise_fixa_algoritmo_ambos,
    analise_fixa_comparacao,
    analise_fixa_kmeans_ambos,
    analise_fixa_times,
    leitura_barras,
    leitura_box,
    leitura_dispersao,
    leitura_histograma,
    leitura_k,
    leitura_linha,
    leitura_pca,
    leitura_radar,
    texto_comparacao_algoritmos,
    texto_conclusao_k,
    texto_dbscan,
    texto_destaques,
    texto_distribuicao_times,
    texto_escolha_k,
    texto_gmm,
    texto_hierarquico,
    texto_perfil,
    texto_perguntas,
    texto_preprocessamento,
    texto_spectral,
)
from content.justificativas import HYPERPARAMS, PREPROCESSING_TEXT
from core.charts import (
    algorithms_agreement_heatmap,
    algorithms_metrics_chart,
    bar_games_per_cluster,
    boxplot_by_cluster,
    dendrogram_chart,
    elbow_chart,
    gmm_bic_chart,
    histogram_feature,
    k_comparison,
    k_distance_chart,
    line_evolution,
    radar_profiles,
    scatter_clusters,
    scatter_pca,
    silhouette_bar,
    team_distribution_chart,
)
from core.data import (
    DEFAULT_K,
    FEATURE_LABELS,
    FEATURES,
    GROUP_TEAMS,
    K_OPTIONS,
    TEAM_OPTIONS,
    get_all_games,
    get_group_games,
    get_team_profiles,
)
from core.formatting import df_to_html, fmt_number
from core.models import (
    ALGORITHMS,
    all_labels,
    compare_algorithms,
    compare_k,
    elbow_curve,
    k_distance_curve,
    run_clustering,
)
from core.profiling import (
    cluster_profile,
    cluster_profile_z,
    describe_by_cluster,
    highlight_clusters,
    name_clusters,
    team_distribution,
)

analysis_bp = Blueprint("analysis", __name__)

_ALGOS_PARTE2 = ("hierarchical", "dbscan", "gmm", "spectral")
_KS_PAINEL = (2, 3, 4)


def _parse_int(raw: str | None) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def _parse_float(raw: str | None) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return float(str(raw).strip().replace(",", "."))
    except ValueError:
        return None


def _parse_params(default_algo: str, algo_choices: tuple[str, ...] | list[str]) -> dict:
    """Lê a query string e devolve o padrão quando o valor é inválido."""
    time = request.args.get("time", "Ambos")
    if time not in TEAM_OPTIONS:
        time = "Ambos"

    k = _parse_int(request.args.get("k"))
    if k not in K_OPTIONS:
        k = DEFAULT_K

    algo = request.args.get("algo", default_algo)
    if algo not in algo_choices:
        algo = default_algo

    x = request.args.get("x", "PTS")
    if x not in FEATURES:
        x = "PTS"
    y = request.args.get("y", "AST")
    if y not in FEATURES:
        y = "AST"
    var = request.args.get("var", "PTS")
    if var not in FEATURES:
        var = "PTS"

    visao = request.args.get("visao", "times")
    if visao not in {"times", "jogos"}:
        visao = "times"

    eps = _parse_float(request.args.get("eps"))
    if eps is not None and not (0.3 - 1e-9 <= eps <= 4.0 + 1e-9):
        eps = None
    min_samples = _parse_int(request.args.get("min_samples"))
    if min_samples is not None and not (2 <= min_samples <= 20):
        min_samples = None

    return {
        "time": time,
        "k": int(k),
        "algo": algo,
        "x": x,
        "y": y,
        "var": var,
        "visao": visao,
        "eps": eps,
        "min_samples": min_samples,
    }


def _run(df: pd.DataFrame, params: dict):
    kwargs = {
        "algorithm": params["algo"],
        "k": params["k"],
    }
    if params["algo"] == "dbscan":
        kwargs["eps"] = params["eps"]
        kwargs["min_samples"] = params["min_samples"]
    return run_clustering(df, **kwargs)


def _chart(func, *args, **kwargs) -> str:
    try:
        return func(*args, **kwargs)
    except Exception as exc:  # gráfico da P3 não pode derrubar a página
        return (
            '<div class="alert alert-warning">Gráfico indisponível: '
            f"{html.escape(str(exc))}</div>"
        )


def _bold_best(df: pd.DataFrame, rules: dict[str, str]) -> str:
    """Tabela padronizada com o melhor valor de cada métrica em negrito."""
    table_html = df_to_html(df)
    alvos: dict[int, str] = {}
    for col, how in rules.items():
        if col not in df.columns:
            continue
        serie = pd.to_numeric(df[col], errors="coerce")
        if not serie.notna().any():
            continue
        valor = float(serie.max() if how == "max" else serie.min())
        alvos[list(df.columns).index(col)] = fmt_number(valor)

    linhas = re.findall(r"<tr>(.*?)</tr>", table_html, flags=re.S)
    if len(linhas) < 2 or not alvos:
        return table_html

    novas = [linhas[0]]
    for i, linha in enumerate(linhas[1:]):
        celulas = re.findall(r"<td([^>]*)>(.*?)</td>", linha, flags=re.S)
        if len(celulas) != len(df.columns):
            return table_html
        editadas = []
        for idx, (attrs, inner) in enumerate(celulas):
            if idx in alvos and inner == alvos[idx]:
                inner = f"<strong>{inner}</strong>"
            editadas.append(f"<td{attrs}>{inner}</td>")
        novas.append("".join(editadas))

    resultado = table_html
    for antiga, nova in zip(linhas, novas):
        resultado = resultado.replace(f"<tr>{antiga}</tr>", f"<tr>{nova}</tr>", 1)
    return resultado


def _descritiva(df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for feat in FEATURES:
        serie = df[feat].astype(float)
        linhas.append(
            {
                "Variável": FEATURE_LABELS[feat],
                "Média": float(serie.mean()),
                "Desvio-padrão": float(serie.std(ddof=1)) if len(serie) > 1 else 0.0,
                "Mínimo": float(serie.min()),
                "Máximo": float(serie.max()),
            }
        )
    return pd.DataFrame(linhas)


def _times_no_cluster(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    arr = np.asarray(labels)
    linhas = []
    chaves = sorted(int(v) for v in np.unique(arr) if int(v) != -1)
    if np.any(arr == -1):
        chaves.append(-1)
    for chave in chaves:
        nomes = sorted(df.loc[arr == chave, "TEAM_NAME"].astype(str).unique())
        rotulo = "Ruído" if chave == -1 else f"Cluster {chave}"
        linhas.append({"Cluster": rotulo, "Times": ", ".join(nomes) if nomes else "—"})
    return pd.DataFrame(linhas)


def _onde_estao(df: pd.DataFrame, labels: np.ndarray) -> str:
    arr = np.asarray(labels)
    frases = []
    for time in GROUP_TEAMS:
        mask = df["TEAM_NAME"].astype(str) == time
        if not mask.any():
            continue
        valores, contagens = np.unique(arr[mask.to_numpy()], return_counts=True)
        ordem = np.argsort(-contagens)
        chave = int(valores[ordem[0]])
        rotulo = "Ruído" if chave == -1 else f"Cluster {chave}"
        if mask.sum() == 1:
            frases.append(f"{html.escape(time)} está no {html.escape(rotulo)}")
        else:
            pct = 100.0 * contagens[ordem[0]] / mask.sum()
            frases.append(
                f"{html.escape(time)} tem {fmt_number(pct)}% dos jogos no {html.escape(rotulo)}"
            )
    if not frases:
        return ""
    return "<p>" + "; ".join(frases) + ".</p>"


def _tabela_ruido(df: pd.DataFrame, labels: np.ndarray) -> tuple[str, int]:
    arr = np.asarray(labels)
    mask = arr == -1
    total = int(mask.sum())
    if total == 0:
        return "<p>Nenhuma observação ficou no ruído.</p>", 0

    if "GAME_DATE" in df.columns:
        colunas = [c for c in ("GAME_DATE", "TEAM_NAME", "OPPONENT", "PTS", "MIN") if c in df.columns]
        sub = df.loc[mask, colunas].copy()
        sub = sub.sort_values("PTS", ascending=False)
        limite = 20
        visivel = sub.head(limite).copy()
        visivel["Data"] = pd.to_datetime(visivel["GAME_DATE"]).dt.strftime("%d/%m/%Y")
        if "MIN" in visivel.columns:
            visivel["Prorrogação"] = np.where(visivel["MIN"].astype(float) > 240, "Sim", "Não")
        ordem = [c for c in ("Data", "TEAM_NAME", "OPPONENT", "PTS", "Prorrogação") if c in visivel.columns]
        visivel = visivel[ordem].rename(
            columns={
                "TEAM_NAME": "Time",
                "OPPONENT": "Adversário",
                "PTS": "Pontos",
            }
        )
        aviso = ""
        if total > limite:
            aviso = (
                f"<p>Há {total} jogos no ruído. A tabela mostra os {limite} de maior pontuação.</p>"
            )
        return aviso + df_to_html(visivel, caption="Jogos de ruído"), total

    colunas = ["TEAM_NAME", *FEATURES]
    sub = df.loc[mask, colunas].sort_values("PTS", ascending=False)
    return df_to_html(sub, caption="Times marcados como ruído"), total


def _tabela_eps(df: pd.DataFrame, params: dict, eps_base: float) -> pd.DataFrame:
    candidatos: list[float] = []
    for delta in (-0.4, -0.2, 0.0, 0.3):
        valor = round(float(eps_base) + delta, 1)
        valor = min(4.0, max(0.3, valor))
        if valor not in candidatos:
            candidatos.append(valor)
    linhas = []
    for eps in candidatos:
        res = run_clustering(
            df,
            algorithm="dbscan",
            eps=eps,
            min_samples=params["min_samples"],
        )
        linhas.append(
            {
                "eps": eps,
                "min_samples": int(res.params["min_samples"]),
                "Clusters": int(res.n_clusters),
                "Ruído": int(res.extra["n_noise"]),
                "% ruído": float(res.extra["pct_noise"]),
                "Silhouette": res.silhouette,
            }
        )
    return pd.DataFrame(linhas)


def _bloco(titulo: str, grafico: str, leitura: str) -> str:
    return (
        f"<h3 class=\"h5 mt-4\">{html.escape(titulo)}</h3>"
        f"{grafico}"
        f"<div class=\"interpretacao mt-2\">{leitura}</div>"
    )


def _controles(params: dict, *, pagina: str, n: int, unidade: str, eps_eff=None, ms_eff=None) -> dict:
    algo_nome = ALGORITHMS[params["algo"]]
    if params["algo"] == "dbscan":
        k_txt = (
            f"eps = {fmt_number(eps_eff)} · min_samples = {int(ms_eff)}"
            if eps_eff is not None
            else "eps sugerido"
        )
    else:
        k_txt = f"K = {params['k']}"
    if pagina == "parte3":
        conjunto = "30 times" if params["visao"] == "times" else "2.238 jogos"
    elif params["time"] == "Ambos":
        conjunto = "Ambos os times"
    else:
        conjunto = params["time"]
    resumo = f"Mostrando: {conjunto} · {algo_nome} · {k_txt} · {n} {unidade}"
    return {
        "show_time": pagina in {"parte1", "parte2", "comparacao"},
        "show_visao": pagina == "parte3",
        "show_algo": pagina in {"parte2", "parte3"},
        "show_k": params["algo"] != "dbscan",
        "show_dbscan": params["algo"] == "dbscan",
        "show_xy": pagina != "comparacao",
        "opcoes_time": TEAM_OPTIONS,
        "opcoes_algo": [
            (chave, ALGORITHMS[chave])
            for chave in (ALGORITHMS if pagina == "parte3" else _ALGOS_PARTE2)
        ],
        "opcoes_k": K_OPTIONS,
        "opcoes_var": list(FEATURE_LABELS.items()),
        "time": params["time"],
        "visao": params["visao"],
        "algo": params["algo"],
        "k": params["k"],
        "x": params["x"],
        "y": params["y"],
        "var": params["var"],
        "eps": "" if eps_eff is None else f"{float(eps_eff):.1f}",
        "min_samples": "" if ms_eff is None else int(ms_eff),
        "resumo": resumo,
    }


def _secao(ident: str, titulo: str, resultados: str, interpretacao: str) -> dict:
    return {
        "id": ident,
        "titulo": titulo,
        "resultados": resultados,
        "interpretacao": interpretacao,
    }


def _montar_algoritmo(df: pd.DataFrame, params: dict, *, pagina: str, df_linha: pd.DataFrame | None = None) -> tuple[list[dict], dict]:
    resultado = _run(df, params)
    labels = resultado.labels
    contexto = ""  # preenchido depois do resumo
    unidade = "times" if "MATCHUP" not in df.columns else "jogos"
    foco_times = unidade == "times"
    eps_eff = resultado.params.get("eps") if params["algo"] == "dbscan" else None
    ms_eff = resultado.params.get("min_samples") if params["algo"] == "dbscan" else None
    controles = _controles(
        params, pagina=pagina, n=len(df), unidade=unidade, eps_eff=eps_eff, ms_eff=ms_eff
    )
    contexto = controles["resumo"].replace("Mostrando: ", "")
    titulo_ctx = contexto

    perfil = cluster_profile(df, labels)
    perfil_z = cluster_profile_z(df, labels)
    nomes = name_clusters(df, labels)
    destaques = highlight_clusters(df, labels)
    descr = describe_by_cluster(df, labels, params["var"])
    cards = []
    chaves = sorted(k for k in nomes if k != -1) + ([-1] if -1 in nomes else [])
    for chave in chaves:
        info = nomes[chave]
        cards.append(
            {
                "rotulo": "Ruído" if chave == -1 else f"Cluster {chave}",
                "nome": info["nome"],
                "descricao": info["descricao"],
                "cor": info["cor"],
            }
        )
    cards_html = render_template("partials/_clusters_cards.html", cards=cards)

    hiper = pd.DataFrame(HYPERPARAMS[params["algo"]])
    link_teoria = f"/teoria/{params['algo']}"

    secoes: list[dict] = []
    prefixo = "1" if pagina != "parte3" else "3"

    secoes.append(
        _secao(
            "dados",
            f"{prefixo}.1 Dados e pré-processamento",
            PREPROCESSING_TEXT
            + df_to_html(_descritiva(df), caption="Estatística descritiva das 7 variáveis"),
            texto_preprocessamento(df, contexto, unidade),
        )
    )
    secoes.append(
        _secao(
            "hiperparametros",
            f"{prefixo}.2 Implementação — {ALGORITHMS[params['algo']]}",
            df_to_html(hiper, caption="Hiperparâmetros usados")
            + f'<p class="mt-3"><a href="{link_teoria}">Ver a teoria deste algoritmo</a></p>',
            (
                f"<p>Na configuração selecionada ({html.escape(contexto)}), a tabela lista "
                "os hiperparâmetros efetivos e o motivo de cada um. "
                f"<code>random_state = 42</code> fixa a reprodutibilidade. "
                "Os rótulos exibidos já foram renumerados pela média de pontos.</p>"
            ),
        )
    )

    if params["algo"] == "dbscan":
        distancias = k_distance_curve(df, int(ms_eff))
        eps_tbl = _tabela_eps(df, {**params, "min_samples": int(ms_eff)}, float(eps_eff))
        ruido_html, _ = _tabela_ruido(df, labels)
        secoes.append(
            _secao(
                "escolha",
                f"{prefixo}.3 Vizinhança, eps e ruído",
                _chart(k_distance_chart, distancias, float(eps_eff))
                + df_to_html(eps_tbl, caption="O que muda quando eps muda")
                + ruido_html,
                texto_dbscan(resultado, df, contexto, unidade),
            )
        )
    else:
        tabela_k = compare_k(df, params["algo"], ks=K_OPTIONS)
        graficos_k = ""
        if params["algo"] == "kmeans":
            graficos_k += _chart(elbow_chart, elbow_curve(df))
        graficos_k += _chart(silhouette_bar, tabela_k, x_col="K")
        if params["algo"] == "gmm":
            graficos_k += _chart(gmm_bic_chart, compare_k(df, "gmm", ks=K_OPTIONS))
        graficos_k += df_to_html(tabela_k, caption="Silhouette para K de 2 a 6")
        extra_algo = ""
        if params["algo"] == "gmm":
            extra_algo = texto_gmm(resultado, contexto)
        elif params["algo"] == "spectral":
            extra_algo = texto_spectral(resultado, contexto)
        elif params["algo"] == "hierarchical":
            extra_algo = texto_hierarquico(contexto)
        secoes.append(
            _secao(
                "escolha",
                f"{prefixo}.3 Escolha de K",
                graficos_k,
                texto_escolha_k(tabela_k, contexto) + extra_algo,
            )
        )

    centroides = ""
    if params["algo"] == "kmeans" and "centroids" in resultado.extra:
        centroides = df_to_html(
            resultado.extra["centroids"].reset_index(),
            caption="Centroides nas unidades originais",
        )
    membros = ""
    if foco_times and "TEAM_NAME" in df.columns:
        membros = df_to_html(
            _times_no_cluster(df, labels),
            caption="Quais times estão em cada cluster",
        ) + _onde_estao(df, labels)
    secoes.append(
        _secao(
            "perfil",
            f"{prefixo}.4 Perfil dos clusters",
            df_to_html(perfil, caption="Média de cada variável por cluster")
            + cards_html
            + centroides
            + membros,
            texto_perfil(perfil, nomes, contexto),
        )
    )
    secoes.append(
        _secao(
            "destaques",
            f"{prefixo}.5 Clusters em destaque",
            df_to_html(destaques, caption="Seis recortes do enunciado"),
            texto_destaques(destaques, contexto),
        )
    )

    especifico = ""
    if params["algo"] == "hierarchical":
        especifico = _bloco(
            "Dendrograma (Ward)",
            _chart(dendrogram_chart, df),
            texto_hierarquico(contexto),
        )
    elif params["algo"] == "gmm":
        especifico = _bloco(
            "BIC do GMM por K",
            _chart(gmm_bic_chart, compare_k(df, "gmm", ks=K_OPTIONS)),
            texto_gmm(resultado, contexto),
        )

    labels_k = {}
    sil_k = {}
    if params["algo"] != "dbscan":
        for k_painel in _KS_PAINEL:
            rodada = run_clustering(df, algorithm=params["algo"], k=k_painel)
            labels_k[k_painel] = rodada.labels
            sil_k[k_painel] = rodada.silhouette

    df_para_linha = df_linha if df_linha is not None else df
    if df_linha is not None and df_linha is not df:
        labels_linha = _run(df_linha, params).labels
        forcar_jogos = True
    else:
        labels_linha = labels
        forcar_jogos = False

    graficos = "".join(
        [
            _bloco(
                "Dispersão",
                _chart(scatter_clusters, df, labels, params["x"], params["y"], titulo_ctx),
                leitura_dispersao(df, params["x"], params["y"], contexto),
            ),
            _bloco(
                "Dispersão na PCA",
                _chart(scatter_pca, df, labels, titulo_ctx),
                leitura_pca(contexto),
            ),
            _bloco(
                "Boxplot por cluster",
                '<div class="row g-3"><div class="col-lg-7">'
                + _chart(boxplot_by_cluster, df, labels, params["var"])
                + '</div><div class="col-lg-5">'
                + df_to_html(descr, caption="Estatística descritiva da variável")
                + "</div></div>",
                leitura_box(params["var"], descr, contexto),
            ),
            _bloco(
                "Radar dos perfis",
                _chart(radar_profiles, perfil_z),
                leitura_radar(contexto),
            ),
            _bloco(
                "Histograma",
                _chart(histogram_feature, df, params["var"], labels),
                leitura_histograma(params["var"], contexto),
            ),
            _bloco(
                "Evolução na temporada",
                _chart(line_evolution, df_para_linha, labels_linha),
                leitura_linha(contexto, forcar_jogos),
            ),
            _bloco(
                "Quantidade por cluster",
                _chart(bar_games_per_cluster, labels, unidade),
                leitura_barras(perfil, contexto, unidade),
            ),
        ]
    )
    if params["algo"] != "dbscan":
        graficos += _bloco(
            "Comparação K = 2, K = 3 e K = 4",
            _chart(k_comparison, df, labels_k, sil_k),
            leitura_k(contexto),
        )
    graficos += especifico
    secoes.append(
        _secao(
            "graficos",
            f"{prefixo}.6 Gráficos",
            graficos,
            (
                f"<p>Na configuração selecionada ({html.escape(contexto)}), os sete gráficos "
                "do enunciado estão acima, com a leitura logo abaixo de cada um. "
                "Cores e rótulos seguem a paleta fixa do grupo.</p>"
            ),
        )
    )

    if pagina == "parte3" or (pagina in {"parte1", "parte2"} and params["time"] == "Ambos"):
        dist = team_distribution(df, labels).reset_index()
        dist_html = df_to_html(dist, caption="Percentual de cada time em cada cluster")
        dist_html += _chart(team_distribution_chart, dist.set_index("TEAM_NAME"))
        leitura_dist = texto_distribuicao_times(dist, contexto)
    elif pagina in {"parte1", "parte2"}:
        dist = None
        dist_html = (
            '<div class="alert alert-info mb-0">A comparação Celtics × Pelicans usa o '
            "conjunto “Ambos”. Selecione “Ambos os times” na barra de controles.</div>"
        )
        leitura_dist = (
            f"<p>Na configuração selecionada ({html.escape(contexto)}), só um time está "
            "na tela. A pergunta sobre equipes semelhantes precisa dos dois juntos.</p>"
        )
    else:
        dist = None
        dist_html = ""
        leitura_dist = ""

    if pagina != "comparacao":
        secoes.append(
            _secao(
                "times",
                f"{prefixo}.7 Celtics × Pelicans" if pagina != "parte3" else f"{prefixo}.7 Onde estão os times",
                dist_html,
                leitura_dist,
            )
        )

    secoes.append(
        _secao(
            "perguntas",
            f"{prefixo}.8 Respostas às 6 perguntas",
            "",
            texto_perguntas(
                df,
                labels,
                nomes,
                dist,
                destaques,
                resultado.silhouette,
                contexto,
                foco_times=foco_times,
            ),
        )
    )

    if params["algo"] == "dbscan":
        conclusao = texto_dbscan(resultado, df, contexto, unidade)
        compare_df = None
    else:
        compare_df = compare_k(df, params["algo"], ks=_KS_PAINEL)
        conclusao = texto_conclusao_k(compare_df, contexto, params["k"])
    secoes.append(
        _secao(
            "conclusao",
            f"{prefixo}.9 Conclusão — qual K",
            "" if compare_df is None else df_to_html(compare_df, caption="Silhouette em K = 2, 3 e 4"),
            conclusao,
        )
    )

    padrao_ambos = params["time"] == "Ambos" and params["k"] == 3
    if pagina == "parte1" and padrao_ambos:
        secoes.append(
            _secao("analise-grupo", "Análise do grupo", "", analise_fixa_kmeans_ambos())
        )
    elif pagina == "parte2" and padrao_ambos:
        fixo = analise_fixa_algoritmo_ambos(params["algo"])
        if fixo:
            secoes.append(_secao("analise-grupo", "Análise do grupo", "", fixo))
    elif pagina == "parte3" and params["visao"] == "times" and params["algo"] == "kmeans" and params["k"] == 3:
        secoes.append(_secao("analise-grupo", "Análise do grupo", "", analise_fixa_times()))

    if pagina == "parte3":
        secoes.append(_secao_comparacao_embutida(df, params, contexto))

    return secoes, controles


def _secao_comparacao_embutida(df: pd.DataFrame, params: dict, contexto: str) -> dict:
    tabela = compare_algorithms(
        df,
        k=params["k"],
        eps=params["eps"],
        min_samples=params["min_samples"],
    )
    silhuetas = []
    for chave, nome in ALGORITHMS.items():
        if chave == "dbscan":
            continue
        comp = compare_k(df, chave, ks=_KS_PAINEL)
        linha = {"Algoritmo": nome}
        for _, row in comp.iterrows():
            linha[f"K = {int(row['K'])}"] = row["Silhouette"]
        silhuetas.append(linha)
    return _secao(
        "comparacao-liga",
        "3.10 Comparação dos cinco algoritmos neste conjunto",
        _bold_best(
            tabela,
            {
                "Silhouette": "max",
                "Davies-Bouldin": "min",
                "Calinski-Harabasz": "max",
                "% ruído": "min",
            },
        )
        + _chart(algorithms_metrics_chart, tabela)
        + _chart(silhouette_bar, tabela, x_col="Algoritmo")
        + df_to_html(pd.DataFrame(silhuetas), caption="Silhouette de cada algoritmo para K = 2, 3 e 4"),
        texto_comparacao_algoritmos(tabela, contexto),
    )


def _montar_comparacao(df: pd.DataFrame, params: dict) -> tuple[list[dict], dict]:
    tabela = compare_algorithms(
        df, k=params["k"], eps=params["eps"], min_samples=params["min_samples"]
    )
    controles = _controles(params, pagina="comparacao", n=len(df), unidade="jogos")
    contexto = controles["resumo"].replace("Mostrando: ", "")
    rotulos = all_labels(df, k=params["k"], eps=params["eps"], min_samples=params["min_samples"])
    silhuetas = []
    for chave, nome in ALGORITHMS.items():
        if chave == "dbscan":
            continue
        comp = compare_k(df, chave, ks=_KS_PAINEL)
        linha = {"Algoritmo": nome}
        for _, row in comp.iterrows():
            linha[f"K = {int(row['K'])}"] = row["Silhouette"]
        silhuetas.append(linha)
    secoes = [
        _secao(
            "metricas",
            "Comparação dos cinco algoritmos",
            _bold_best(
                tabela,
                {
                    "Silhouette": "max",
                    "Davies-Bouldin": "min",
                    "Calinski-Harabasz": "max",
                    "% ruído": "min",
                },
            )
            + "<p class=\"small text-muted\">Em negrito, o melhor valor da coluna: "
            "Silhouette e Calinski-Harabasz maiores; Davies-Bouldin e percentual de ruído menores.</p>"
            + _chart(algorithms_metrics_chart, tabela)
            + _chart(algorithms_agreement_heatmap, rotulos)
            + _chart(silhouette_bar, tabela, x_col="Algoritmo"),
            texto_comparacao_algoritmos(tabela, contexto),
        ),
        _secao(
            "silhouette-k",
            "Silhouette de cada algoritmo para K = 2, 3 e 4",
            df_to_html(pd.DataFrame(silhuetas)),
            texto_escolha_k(
                compare_k(df, "kmeans", ks=_KS_PAINEL).rename(columns={"Silhouette": "Silhouette"}),
                contexto + " · referência K-Means",
            ),
        ),
    ]
    if params["time"] == "Ambos" and params["k"] == 3:
        secoes.append(_secao("decisao", "Quadro de decisão", "", analise_fixa_comparacao()))
    return secoes, controles


def _render(template: str, secoes: list[dict], controles: dict, active_page: str):
    return render_template(
        template,
        secoes=secoes,
        controles=controles,
        active_page=active_page,
    )


@analysis_bp.route("/parte1")
def parte1():
    params = _parse_params("kmeans", ("kmeans",))
    df = get_group_games(params["time"])
    secoes, controles = _montar_algoritmo(df, params, pagina="parte1")
    return _render("parte1.html", secoes, controles, "clustering_parte1")


@analysis_bp.route("/parte2")
def parte2():
    params = _parse_params("hierarchical", _ALGOS_PARTE2)
    df = get_group_games(params["time"])
    secoes, controles = _montar_algoritmo(df, params, pagina="parte2")
    return _render("parte2.html", secoes, controles, "clustering_parte2")


@analysis_bp.route("/comparacao")
def comparacao():
    params = _parse_params("kmeans", tuple(ALGORITHMS))
    df = get_group_games(params["time"])
    secoes, controles = _montar_comparacao(df, params)
    return _render("comparacao.html", secoes, controles, "clustering_comparacao")


@analysis_bp.route("/parte3")
def parte3():
    params = _parse_params("kmeans", tuple(ALGORITHMS))
    if params["visao"] == "times":
        df = get_team_profiles()
        df_linha = get_all_games()
    else:
        df = get_all_games()
        df_linha = None
    secoes, controles = _montar_algoritmo(df, params, pagina="parte3", df_linha=df_linha)
    return _render("parte3.html", secoes, controles, "clustering_parte3")
