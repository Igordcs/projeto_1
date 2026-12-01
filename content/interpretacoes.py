"""Textos de interpretação do relatório de clustering (Pessoa 4).

Há duas camadas:
- funções dinâmicas, que leem os DataFrames da configuração escolhida na tela;
- análises fixas da configuração padrão do grupo, com números copiados da saída
  de ``python -m core.models`` registrada em ``docs/resultados_motor.md``.
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd

from core.data import FEATURES, FEATURE_LABELS, GROUP_TEAMS, scale_features
from core.formatting import fmt_number

_OFENSIVO = ("produção ofensiva", "alta pontuação")


def _esc(value: object) -> str:
    return html.escape(str(value))


def _abre(contexto: str) -> str:
    return f"Na configuração selecionada ({_esc(contexto)})"


def texto_preprocessamento(df: pd.DataFrame, contexto: str, unidade: str) -> str:
    """Leitura da tabela descritiva das 7 variáveis do conjunto selecionado."""
    medias = {feat: float(df[feat].mean()) for feat in FEATURES}
    return (
        f"<p>{_abre(contexto)}, o agrupamento usa {len(df)} {unidade}. "
        f"A média de pontos é {fmt_number(medias['PTS'])} por jogo, com "
        f"{fmt_number(medias['AST'])} assistências, {fmt_number(medias['REB'])} rebotes e "
        f"{fmt_number(medias['FG3M'])} cestas de 3. Tocos "
        f"({fmt_number(medias['BLK'])}) e roubos ({fmt_number(medias['STL'])}) estão em outra "
        "escala: por isso a padronização z-score acontece antes da distância Euclidiana, "
        "e as tabelas abaixo voltam às unidades originais.</p>"
        "<p>Os totais não foram divididos por 48 minutos. Jogo com prorrogação entra com "
        "mais posses e pode puxar pontos, rebotes e assistências para cima. Isso é uma "
        "limitação de leitura, não um filtro aplicado aos dados.</p>"
    )


def texto_escolha_k(compare_df: pd.DataFrame, contexto: str) -> str:
    """Comenta Silhouette (e inércia ou BIC, se existirem) para os K comparados."""
    if compare_df is None or compare_df.empty:
        return f"<p>{_abre(contexto)}, não há comparação de K para este algoritmo.</p>"

    sil = pd.to_numeric(compare_df["Silhouette"], errors="coerce")
    valid = compare_df.loc[sil.notna()]
    if valid.empty:
        return (
            f"<p>{_abre(contexto)}, o Silhouette não pôde ser calculado "
            "(menos de dois clusters válidos).</p>"
        )

    best = valid.loc[sil.loc[valid.index].idxmax()]
    partes = [
        f"<p>{_abre(contexto)}, o maior Silhouette foi com K = {int(best['K'])} "
        f"({fmt_number(best['Silhouette'])})."
    ]
    if "Inércia" in compare_df.columns:
        primeiro = compare_df.iloc[0]
        ultimo = compare_df.iloc[-1]
        partes.append(
            f" A inércia cai de {fmt_number(primeiro['Inércia'])} (K = {int(primeiro['K'])}) "
            f"para {fmt_number(ultimo['Inércia'])} (K = {int(ultimo['K'])}). "
            "A queda é contínua, sem um cotovelo único."
        )
    if "BIC" in compare_df.columns:
        bic = pd.to_numeric(compare_df["BIC"], errors="coerce")
        if bic.notna().any():
            row = compare_df.loc[bic.idxmin()]
            partes.append(
                f" O menor BIC foi em K = {int(row['K'])} ({fmt_number(row['BIC'])}). "
                "BIC penaliza modelos mais complexos; Silhouette olha a separação dos grupos."
            )
    partes.append(
        " Silhouette abaixo de 0,25 indica grupos sobrepostos: a escolha de K não pode "
        "repousar só no índice.</p>"
    )
    return "".join(partes)


def texto_perfil(profile_df: pd.DataFrame, nomes: dict, contexto: str) -> str:
    """Resume o perfil médio e o nome de cada cluster."""
    if profile_df is None or profile_df.empty:
        return f"<p>{_abre(contexto)}, não há clusters válidos para descrever.</p>"

    count_col = "Times" if "Times" in profile_df.columns else "Jogos"
    blocos = [
        f"<p>{_abre(contexto)}, cada cluster abaixo está em unidades originais, "
        "já renumerado pela média de pontos (Cluster 1 = maior pontuação).</p>"
    ]
    for _, row in profile_df.iterrows():
        rotulo = str(row["Cluster"])
        chave = -1 if rotulo == "Ruído" else int(rotulo.replace("Cluster ", ""))
        info = nomes.get(chave, {})
        nome = info.get("nome", rotulo)
        descricao = info.get("descricao", "")
        blocos.append(
            f"<p><strong>{_esc(rotulo)} — {_esc(nome)}.</strong> "
            f"{fmt_number(int(row[count_col]))} "
            f"{count_col.lower()} ({fmt_number(row['% do total'])}% do total). "
            f"{_esc(descricao)}</p>"
        )
    return "".join(blocos)


def texto_destaques(highlight_df: pd.DataFrame, contexto: str) -> str:
    """Um parágrafo para cada um dos seis destaques do enunciado."""
    if highlight_df is None or highlight_df.empty:
        return f"<p>{_abre(contexto)}, os destaques não puderam ser calculados.</p>"

    blocos = [
        f"<p>{_abre(contexto)}, os seis recortes pedidos no enunciado são estes.</p>"
    ]
    for _, row in highlight_df.iterrows():
        destaque = str(row["Destaque"])
        cluster = str(row["Cluster"])
        if destaque == "Características equilibradas":
            blocos.append(
                f"<p><strong>{_esc(destaque)}.</strong> {_esc(cluster)} é o grupo cuja média "
                f"padronizada fica mais perto da média geral (norma Euclidiana "
                f"{fmt_number(row['Média no cluster'])}). Não é um grupo “mediano” em todas "
                "as colunas ao mesmo tempo; é o que menos se afasta do centro do conjunto.</p>"
            )
            continue
        blocos.append(
            f"<p><strong>{_esc(destaque)}.</strong> {_esc(cluster)} lidera em "
            f"{_esc(row['Variável'])}: média de {fmt_number(row['Média no cluster'])}, "
            f"contra {fmt_number(row['Média geral'])} no conjunto "
            f"({fmt_number(row['Diferença (%)'])}%).</p>"
        )
    return "".join(blocos)


def texto_distribuicao_times(dist_df: pd.DataFrame | None, contexto: str) -> str:
    """Compara a mistura de clusters de Celtics e Pelicans, ou dos times da liga."""
    if dist_df is None or dist_df.empty:
        return (
            f"<p>{_abre(contexto)}, a comparação entre times pede o conjunto "
            "“Ambos” nas Partes 1 e 2, ou a visão da liga na Parte 3.</p>"
        )

    tabela = dist_df.copy()
    if "TEAM_NAME" in tabela.columns:
        tabela = tabela.set_index("TEAM_NAME")
    dominante = tabela.idxmax(axis=1)
    frases = []
    for time in GROUP_TEAMS:
        if time not in dominante.index:
            continue
        cluster = str(dominante.loc[time])
        pct = float(tabela.loc[time, cluster])
        frases.append(
            f"{_esc(time)} tem {fmt_number(pct)}% dos registros em {_esc(cluster)}"
        )
    abertura = f"<p>{_abre(contexto)}, "
    if len(frases) == 2:
        return (
            abertura
            + frases[0]
            + " e "
            + frases[1]
            + ". Percentuais altos no mesmo cluster indicam jogos (ou perfis) parecidos; "
            "a mistura diferente mostra que os dois times não ocupam a temporada do mesmo jeito.</p>"
        )
    if frases:
        return abertura + ". ".join(frases) + ".</p>"

    grupos: dict[str, list[str]] = {}
    for time, cluster in dominante.items():
        grupos.setdefault(str(cluster), []).append(str(time))
    maiores = sorted(grupos.items(), key=lambda item: len(item[1]), reverse=True)[:3]
    detalhes = "; ".join(
        f"{_esc(cluster)} reúne {len(times)} times (entre eles {_esc(', '.join(times[:4]))})"
        for cluster, times in maiores
    )
    return (
        abertura
        + "times com o mesmo cluster dominante compartilham o perfil médio desta configuração. "
        + detalhes
        + ".</p>"
    )


def texto_comparacao_algoritmos(table: pd.DataFrame, contexto: str) -> str:
    """Aponta o melhor valor de cada métrica e recomenda quando usar cada família."""
    if table is None or table.empty:
        return f"<p>{_abre(contexto)}, a comparação entre algoritmos não está disponível.</p>"

    def _melhor(coluna: str, maior: bool) -> str:
        serie = pd.to_numeric(table[coluna], errors="coerce")
        if not serie.notna().any():
            return f"{coluna} sem valor calculável"
        idx = serie.idxmax() if maior else serie.idxmin()
        nome = str(table.loc[idx, "Algoritmo"])
        return f"{coluna} favorece {_esc(nome)} ({fmt_number(table.loc[idx, coluna])})"

    ruido = pd.to_numeric(table["% ruído"], errors="coerce")
    dbscan = table.loc[table["Algoritmo"].astype(str).str.startswith("DBSCAN")]
    aviso_ruido = ""
    if not dbscan.empty:
        pct = float(dbscan.iloc[0]["% ruído"])
        n_cl = int(dbscan.iloc[0]["Clusters encontrados"])
        aviso_ruido = (
            f" O DBSCAN encontrou {n_cl} clusters e marcou {fmt_number(pct)}% das "
            "observações como ruído. O Silhouette dele ignora esses pontos, então não "
            "se compara direto com os métodos que classificam todo mundo."
        )
    return (
        f"<p>{_abre(contexto)}, {_melhor('Silhouette', True)}; "
        f"{_melhor('Davies-Bouldin', False)}; "
        f"{_melhor('Calinski-Harabasz', True)}. "
        f"O menor percentual de ruído é {fmt_number(ruido.min())}%."
        f"{aviso_ruido}</p>"
        "<p><strong>Qual algoritmo usar e quando.</strong> "
        "K-Means é a referência do grupo quando se quer um K escolhido, grupos de tamanho "
        "legível e centroides em unidades de jogo. Hierarchical (Ward) serve para conferir "
        "se a mesma partição aparece sem recomeçar os centroides ao acaso, e o dendrograma "
        "mostra o custo de fundir grupos. GMM entra quando a pergunta é de mistura e de "
        "dúvida (probabilidade por cluster), não quando se quer a fronteira mais nítida. "
        "Spectral ajuda se a separação for mais de vizinhança do que de esfera em torno de "
        "um centro. DBSCAN é o detector de jogos ou times atípicos; com ruído acima de "
        "cerca de 30% ele deixa de ser uma partição da temporada e passa a ser um alarme.</p>"
    )


def texto_conclusao_k(compare_df: pd.DataFrame | None, contexto: str, k_atual: int | None) -> str:
    """Justifica a leitura de K com o Silhouette calculado e a escolha padrão do grupo."""
    dinamico = texto_escolha_k(compare_df, contexto) if compare_df is not None else ""
    escolha = (
        f"<p>O K exibido nesta tela é {int(k_atual)}. "
        "A configuração padrão do grupo é K = 3. Nas saídas do motor, K = 2 costuma ter "
        "Silhouette igual ou um pouco maior, mas a diferença é pequena e a inércia não "
        "mostra um cotovelo. K = 3 é o que separa, no basquete, um bloco de produção "
        "ofensiva (pontos, assistências e cestas de 3), um bloco de rebote ou defesa, "
        "e um bloco de produção mais baixa. K = 4 em diante fatia grupos que já se "
        "sobrepõem, com Silhouette menor.</p>"
    )
    return dinamico + escolha


def texto_dbscan(resultado, df: pd.DataFrame, contexto: str, unidade: str) -> str:
    """Leitura dos parâmetros, do ruído e da curva de eps."""
    extra = resultado.extra or {}
    n_noise = int(extra.get("n_noise", 0))
    pct = extra.get("pct_noise")
    sil = resultado.silhouette
    sil_txt = fmt_number(sil) if sil is not None else "indisponível"
    return (
        f"<p>{_abre(contexto)}, o DBSCAN usou eps = {fmt_number(extra.get('eps'))} e "
        f"min_samples = {fmt_number(int(extra.get('min_samples', 0)))}. "
        f"Surgiram {resultado.n_clusters} clusters e {n_noise} {unidade} de ruído "
        f"({fmt_number(pct)}%). Silhouette, calculado sem o ruído: {sil_txt}. "
        "A tabela de eps ao lado mostra como o número de clusters e o ruído mudam "
        "quando a vizinhança aumenta ou diminui, com o mesmo min_samples.</p>"
        "<p>Ruído aqui não é erro de tabela. É jogo (ou time) fora das regiões densas "
        "do espaço padronizado: placar muito alto ou muito baixo, combinação rara de "
        "rebote e bolas de 3, ou prorrogação. A lista ordena os casos de ruído pela "
        "pontuação.</p>"
    )


def texto_gmm(resultado, contexto: str) -> str:
    """Comenta BIC e a parcela de atribuições pouco confiantes."""
    proba = resultado.extra.get("proba")
    extra = ""
    if proba is not None and len(proba):
        conf = np.max(np.asarray(proba), axis=1)
        frac = float(np.mean(conf < 0.6) * 100.0)
        extra = (
            f" Em {fmt_number(frac)}% das observações a probabilidade máxima fica abaixo "
            "de 0,60: a atribuição é dura na tabela de clusters, mas o modelo está em dúvida."
        )
    return (
        f"<p>{_abre(contexto)}, o GMM usa covariância "
        f"{_esc(resultado.params.get('covariance_type', ''))}. "
        f"BIC = {fmt_number(resultado.extra.get('bic'))} e "
        f"AIC = {fmt_number(resultado.extra.get('aic'))}. "
        "Na visão de 30 times a covariância cheia tem parâmetros demais, e o motor troca "
        f"para diagonal quando n/K &lt; 30.{extra}</p>"
    )


def texto_spectral(resultado, contexto: str) -> str:
    """Comenta a vizinhança usada no grafo espectral."""
    vizinhos = resultado.params.get("n_neighbors")
    return (
        f"<p>{_abre(contexto)}, o Spectral Clustering liga cada observação aos "
        f"{vizinhos} vizinhos mais próximos no espaço padronizado e corta os "
        f"{resultado.params.get('n_clusters', resultado.n_clusters)} grupos no espaço dos "
        "autovetores. O número de vizinhos sobe, se preciso, até o grafo ficar conectado. "
        "O método ajuda quando o grupo não é uma bola em torno de um centroide; com "
        "Silhouette parecido com o do K-Means, os dois estão enxergando a mesma "
        "separação grosseira.</p>"
    )


def texto_hierarquico(contexto: str) -> str:
    return (
        f"<p>{_abre(contexto)}, o agrupamento hierárquico usa ligação de Ward: cada fusão "
        "é a que menos aumenta a variância dentro dos grupos, no mesmo espaço Euclidiano "
        "padronizado do K-Means. O dendrograma é esse histórico de fusões. Cortar em K "
        "grupos é escolher a altura em que restam K ramos. Com muitas observações, a "
        "figura mostra uma amostra de folhas para continuar legível.</p>"
    )


def leitura_dispersao(df: pd.DataFrame, x: str, y: str, contexto: str) -> str:
    corr = float(df[[x, y]].corr().iloc[0, 1]) if len(df) > 2 else float("nan")
    return (
        f"<p>{_abre(contexto)}, o gráfico cruza {_esc(FEATURE_LABELS.get(x, x))} e "
        f"{_esc(FEATURE_LABELS.get(y, y))} nas unidades originais. A correlação de Pearson "
        f"entre as duas, neste conjunto, é {fmt_number(corr)}. "
        "Pontos da mesma cor caem no mesmo cluster. Se as nuvens se misturam, o Silhouette "
        "baixo está visível: a fronteira não é um placar único.</p>"
    )


def leitura_pca(contexto: str) -> str:
    return (
        f"<p>{_abre(contexto)}, a PCA resume as 7 variáveis padronizadas em duas "
        "componentes. A porcentagem no eixo é a variância que aquela componente guarda. "
        "Proximidade no plano é semelhança no perfil padronizado, não identidade de placar.</p>"
    )


def leitura_box(feature: str, descr: pd.DataFrame, contexto: str) -> str:
    rotulo = FEATURE_LABELS.get(feature, feature)
    if descr is None or descr.empty:
        return f"<p>{_abre(contexto)}, não há descritiva de {_esc(rotulo)} por cluster.</p>"
    topo = descr.iloc[0]
    return (
        f"<p>{_abre(contexto)}, o boxplot de {_esc(rotulo)} mostra mediana, quartis e "
        f"caudas dentro de cada cluster. {_esc(topo['Cluster'])} tem média "
        f"{fmt_number(topo['Média'])} e mediana {fmt_number(topo['Mediana'])} "
        f"(n = {int(topo['n'])}). A tabela ao lado repete média, quartis e IQR com a "
        "mesma regra de duas casas.</p>"
    )


def leitura_radar(contexto: str) -> str:
    return (
        f"<p>{_abre(contexto)}, o radar usa a média de cada cluster em z-score, não em "
        "pontos. Zero é a média do conjunto. Um vértice acima de zero é produção acima "
        "da média naquela estatística. O ruído do DBSCAN fica de fora deste gráfico.</p>"
    )


def leitura_histograma(feature: str, contexto: str) -> str:
    rotulo = FEATURE_LABELS.get(feature, feature)
    return (
        f"<p>{_abre(contexto)}, o histograma de {_esc(rotulo)} sobrepõe os clusters. "
        "Barras no mesmo intervalo mostram que grupos diferentes dividem a mesma faixa "
        "de placar: a separação, quando existe, está na combinação das sete variáveis.</p>"
    )


def leitura_linha(contexto: str, visao_jogos_forcada: bool) -> str:
    extra = ""
    if visao_jogos_forcada:
        extra = (
            " Nesta página a linha usa os 2.238 jogos da liga, mesmo quando a visão "
            "principal está em médias por time: uma média sazonal não tem mês."
        )
    return (
        f"<p>{_abre(contexto)}, cada ponto é a porcentagem dos jogos daquele mês que "
        f"caíram no cluster. As linhas de um mês somam 100%.{extra} "
        "Uma linha estável significa que o perfil não é só de um pedaço da temporada.</p>"
    )


def leitura_barras(profile_df: pd.DataFrame, contexto: str, unidade: str) -> str:
    if profile_df is None or profile_df.empty:
        return f"<p>{_abre(contexto)}, não há contagem por cluster.</p>"
    count_col = "Times" if "Times" in profile_df.columns else "Jogos"
    maior = profile_df.loc[profile_df[count_col].idxmax()]
    return (
        f"<p>{_abre(contexto)}, as barras contam {unidade}. "
        f"O maior grupo é {_esc(maior['Cluster'])}, com {int(maior[count_col])} "
        f"({fmt_number(maior['% do total'])}%). Um cluster muito maior que os outros "
        "concentra o “jogo típico”; os menores são os desvios.</p>"
    )


def leitura_k(contexto: str) -> str:
    return (
        f"<p>{_abre(contexto)}, os três painéis repetem a mesma PCA com K = 2, 3 e 4. "
        "Serve para ver se o terceiro e o quarto grupos cortam uma nuvem que já estava "
        "junta ou se separam um miolo de verdade.</p>"
    )


def texto_perguntas(
    df: pd.DataFrame,
    labels: np.ndarray,
    nomes: dict,
    dist_df: pd.DataFrame | None,
    highlight_df: pd.DataFrame,
    silhouette: float | None,
    contexto: str,
    foco_times: bool,
) -> str:
    """Respostas às seis perguntas do enunciado, com os números desta configuração."""
    corr = float(df[["PTS", "AST"]].corr().iloc[0, 1]) if len(df) > 2 else float("nan")
    unidade = "times" if foco_times else "jogos"
    sil_txt = fmt_number(silhouette) if silhouette is not None else "indisponível"

    X_scaled, _ = scale_features(df, FEATURES)
    z = pd.DataFrame(X_scaled, columns=FEATURES, index=df.index)
    mask_reb = (z["REB"] > 0.5) & (z["PTS"] <= 0)
    destaque_reb = ""
    if highlight_df is not None and not highlight_df.empty:
        linha = highlight_df.loc[highlight_df["Destaque"] == "Maior número de rebotes"]
        if not linha.empty:
            row = linha.iloc[0]
            destaque_reb = (
                f" O destaque de rebotes cai em {_esc(row['Cluster'])} "
                f"({fmt_number(row['Média no cluster'])} rebotes, "
                f"{fmt_number(row['Diferença (%)'])}% acima da média do conjunto)."
            )

    nomes_txt = []
    ofensivos = []
    for chave in sorted(k for k in nomes if k != -1):
        info = nomes[chave]
        nomes_txt.append(f"Cluster {chave}: {_esc(info['nome'])}")
        baixo = info["nome"].lower()
        if any(trecho in baixo for trecho in _OFENSIVO):
            ofensivos.append((chave, info["nome"]))
    if -1 in nomes:
        nomes_txt.append(f"Ruído: {_esc(nomes[-1]['nome'])}")

    tabela_dist = None
    if dist_df is not None and not dist_df.empty:
        tabela_dist = dist_df.copy()
        if "TEAM_NAME" in tabela_dist.columns:
            tabela_dist = tabela_dist.set_index("TEAM_NAME")

    def _times_do_cluster(chave: int) -> str:
        if "TEAM_NAME" not in df.columns:
            return ""
        arr = np.asarray(labels)
        times = sorted(df.loc[arr == chave, "TEAM_NAME"].astype(str).unique())
        if not times:
            return ""
        amostra = ", ".join(times[:12])
        sufixo = "" if len(times) <= 12 else f" e mais {len(times) - 12}"
        return f" {_esc(amostra)}{sufixo}."

    q1 = texto_distribuicao_times(dist_df, contexto)
    if tabela_dist is not None and len(tabela_dist) > 2:
        dominante = tabela_dist.idxmax(axis=1)
        pares = []
        for cluster, bloco in dominante.groupby(dominante):
            lista = [str(t) for t in bloco.index]
            if len(lista) < 2:
                continue
            pares.append(f"{_esc(cluster)}: {_esc(', '.join(lista[:8]))}")
        if pares:
            q1 += (
                "<p>Perfis no mesmo cluster dominante: " + "; ".join(pares[:4]) + ".</p>"
            )

    q2 = (
        f"<p>{_abre(contexto)}, grupos ofensivos são os que o nomeador marcou pela "
        "combinação de pontos com assistências ou cestas de 3.</p>"
    )
    if ofensivos:
        detalhes = []
        for chave, nome in ofensivos:
            detalhes.append(f"<p><strong>{_esc(nome)} (Cluster {chave}).</strong>{_times_do_cluster(chave)}</p>")
        q2 += "".join(detalhes)
    else:
        q2 += (
            "<p>Nenhum cluster desta configuração cruzou o limiar de produção ofensiva "
            "(z de pontos e de assistências ou de cestas de 3 em +0,5). O Cluster 1 ainda "
            "é o de maior pontuação média, por construção da renumeração.</p>"
        )

    if corr >= 0.5:
        forca = "positiva e pelo menos moderada-forte (a partir de 0,50)"
    elif corr >= 0.3:
        forca = "positiva e moderada (entre 0,30 e 0,50)"
    elif corr > 0:
        forca = "positiva, porém fraca (abaixo de 0,30)"
    else:
        forca = "nula ou negativa"
    q3 = (
        f"<p>{_abre(contexto)}, a correlação de Pearson entre pontos e assistências é "
        f"{fmt_number(corr)}, {forca}. Quem faz mais pontos neste conjunto tende a "
        "registrar mais assistências, mas a nuvem do gráfico de dispersão pontos × "
        "assistências continua larga: alto volume de assistências não garante, sozinho, "
        "o cluster ofensivo.</p>"
    )

    if foco_times and "TEAM_NAME" in df.columns:
        escolhidos = df.loc[mask_reb.values, ["TEAM_NAME", "REB", "PTS"]].copy()
        if escolhidos.empty:
            miolo_q4 = (
                "Nenhum time desta configuração tem z(rebotes) acima de +0,5 e "
                "z(pontos) menor ou igual a zero ao mesmo tempo."
            )
        else:
            nomes_reb = ", ".join(escolhidos["TEAM_NAME"].astype(str).tolist())
            miolo_q4 = (
                f"{len(escolhidos)} time(s) cumprem z(rebotes) &gt; +0,5 e "
                f"z(pontos) ≤ 0: {_esc(nomes_reb)}."
            )
    else:
        n_jogos = int(mask_reb.sum())
        miolo_q4 = (
            f"{n_jogos} {unidade} ficam com z(rebotes) acima de +0,5 e z(pontos) "
            "menor ou igual a zero. É o perfil “rebate sem acompanhar o placar”, "
            "no nível do jogo, não de um estilo permanente de franquia."
        )
    q4 = f"<p>{_abre(contexto)}, {miolo_q4}{destaque_reb}</p>"

    q5 = (
        f"<p>{_abre(contexto)}, os nomes automáticos desta rodada são: "
        + "; ".join(nomes_txt)
        + ". Ofensivo, defensivo, equilibrado e atípico saem de regras fixas de z-score, "
        "não de uma etiqueta manual. Atípico, no sentido do enunciado, é o ruído do "
        "DBSCAN (rótulo −1). Nos outros algoritmos todo ponto entra em algum cluster, "
        "então “atípico” só aparece quando esse algoritmo está selecionado.</p>"
    )

    q6 = (
        f"<p>{_abre(contexto)}, o Silhouette é {sil_txt}. "
        "Valor perto de zero significa que muitos jogos (ou times) estão tão perto de "
        "outro grupo quanto do seu. Os agrupamentos fazem sentido como retrato de "
        "volume — noite de muita bola compartilhada e cesta de 3 contra noite de rebote "
        "e pouco placar — e não como classificação tática fechada. Concordância alta "
        "entre K-Means, Ward e Spectral, vista na página de comparação, reforça o "
        "recorte; discordância ou ruído alto do DBSCAN mostra o limite dessa leitura.</p>"
    )

    blocos = [
        ("1. Quais equipes possuem perfis estatísticos semelhantes?", q1),
        ("2. Existem grupos de equipes ofensivamente semelhantes?", q2),
        ("3. Um time com muitos pontos também possui alto volume de assistências?", q3),
        ("4. Quais equipes se destacam em rebotes, mas não necessariamente em pontuação?", q4),
        ("5. É possível identificar grupos equilibrados, ofensivos, defensivos ou atípicos?", q5),
        ("6. Os agrupamentos fazem sentido no contexto do basquete?", q6),
    ]
    html_partes = []
    for titulo, corpo in blocos:
        html_partes.append(f"<h3 class=\"h6 mt-3\">{titulo}</h3>{corpo}")
    return "".join(html_partes)


def analise_fixa_kmeans_ambos() -> str:
    """Números de docs/resultados_motor.md — Ambos, K-Means, K = 3."""
    return (
        "<p><strong>Análise do grupo (configuração padrão).</strong> "
        "Ambos os times, K-Means, K = 3, 150 jogos. O Silhouette do K-Means é 0,19 em "
        "K = 2 (inércia 830,09), 0,16 em K = 3 (inércia 727,82) e 0,15 em K = 4 "
        "(inércia 661,40). O grupo fica com K = 3: a perda de 0,03 no Silhouette não "
        "apaga três leituras de basquete. O Cluster 1 tem 57 jogos, 125,04 pontos, "
        "28,98 assistências e 16,74 cestas de 3 (produção ofensiva). O Cluster 2 tem "
        "53 jogos, 21,57 faltas e 9,83 roubos, com só 10,57 cestas de 3. O Cluster 3 "
        "tem 40 jogos, 49,98 rebotes e 105,78 pontos (rebote com placar baixo).</p>"
        "<p>Boston concentra 43,24% dos jogos no Cluster 1 e 36,49% no Cluster 3. "
        "New Orleans concentra 50,00% no Cluster 2 e 32,89% no Cluster 1. Os dois "
        "passam pelo bloco ofensivo; o Pelicans aparece mais na noite de faltas e "
        "roubos, e o Celtics mais na noite de rebote com menos pontos. Entre os cinco "
        "algoritmos, ainda com K = 3, o K-Means tem o maior Silhouette (0,16) e o "
        "maior Calinski-Harabasz (32,54). O DBSCAN sugerido (eps 1,70, min_samples 3) "
        "deixa 44 jogos em ruído (29,33%) e um Silhouette de 0,15 só no restante. "
        "O GMM fica em 0,10. Silhouette nessa faixa é sobreposição, não descoberta de "
        "cinco estilos táticos. Agrupar jogos não entrega um estilo permanente de "
        "franquia, e a prorrogação continua dentro dos totais.</p>"
    )


def analise_fixa_algoritmo_ambos(algo: str) -> str:
    """Silhouette documentado de cada algoritmo em Ambos, K = 2, 3 e 4."""
    textos = {
        "hierarchical": (
            "<p><strong>Análise do grupo (configuração padrão).</strong> "
            "No conjunto Ambos, o Ward tem Silhouette 0,16 (K = 2), 0,14 (K = 3) e "
            "0,13 (K = 4). O índice pede K = 2. O grupo ainda lê a temporada em K = 3 "
            "quando compara com o K-Means, porque o terceiro grupo é o que isola o "
            "rebote sem pontuação. A queda de 0,16 para 0,14 é pequena diante da "
            "sobreposição geral.</p>"
        ),
        "gmm": (
            "<p><strong>Análise do grupo (configuração padrão).</strong> "
            "No conjunto Ambos, o GMM tem Silhouette 0,16 (K = 2), 0,10 (K = 3) e "
            "0,12 (K = 4). O BIC sobe de 3102,82 (K = 2) para 3201,00 (K = 3) e "
            "3319,60 (K = 4): pelo BIC, dois componentes bastam. O Silhouette de K = 3 "
            "é o pior entre os métodos com K fixo nessa configuração (0,10). O GMM "
            "serve aqui para mostrar a dúvida da atribuição, não para substituir o "
            "K-Means como partição de leitura.</p>"
        ),
        "spectral": (
            "<p><strong>Análise do grupo (configuração padrão).</strong> "
            "No conjunto Ambos, o Spectral tem Silhouette 0,18 (K = 2), 0,15 (K = 3) "
            "e 0,13 (K = 4), perto do K-Means (0,19 / 0,16 / 0,15). A vizinhança "
            "enxerga quase a mesma separação que os centroides. K = 3 continua sendo "
            "a leitura do grupo pela interpretabilidade, não pelo máximo do índice.</p>"
        ),
        "dbscan": (
            "<p><strong>Análise do grupo (configuração padrão).</strong> "
            "No conjunto Ambos, a sugestão automática foi eps 1,70 e min_samples 3: "
            "2 clusters, 44 jogos de ruído (29,33%) e Silhouette 0,15 sem o ruído. "
            "Quase um terço da amostra fica de fora. O DBSCAN, neste par de times, "
            "funciona como lista de noites atípicas, não como o mapa principal da "
            "temporada. O mapa principal segue sendo o K-Means com K = 3.</p>"
        ),
    }
    return textos.get(algo, "")


def analise_fixa_times() -> str:
    """Números de docs/resultados_motor.md — 30 times, K-Means, K = 3."""
    return (
        "<p><strong>Análise do grupo (configuração padrão).</strong> "
        "Visão por time, K-Means, K = 3, 30 perfis. Silhouette 0,17 em K = 2 "
        "(inércia 165,54), 0,17 em K = 3 (inércia 133,70) e 0,16 em K = 4 "
        "(inércia 115,58). K = 2 e K = 3 empatam no índice; o grupo fica com K = 3 "
        "porque os três grupos têm 10 times e uma leitura distinta. Cluster 1: "
        "117,59 pontos, 28,51 assistências e 14,43 cestas de 3 (criação ofensiva). "
        "Cluster 2: 45,38 rebotes e 5,56 tocos, com 25,66 assistências (rebote e "
        "proteção do aro, sem ser o maior placar). Cluster 3: 112,53 pontos e 41,66 "
        "rebotes (produção mais baixa). A distância de pontos entre o primeiro e o "
        "terceiro é de cerca de cinco pontos por jogo (117,59 contra 112,53; média "
        "da liga 115,45). O que separa a liga é a combinação, não um abismo de placar.</p>"
        "<p>Hierarchical chega a Silhouette 0,18, um pouco acima do K-Means (0,17). "
        "DBSCAN chega a 0,23, com 11 times em ruído (36,67%): alto demais para "
        "apresentar a liga. GMM fica em 0,14 e Spectral em 0,17. A ênfase da Parte 3 "
        "é o time, não o jogo. Um cluster de médias sazonais não diz que toda noite "
        "daquele time foi igual; a linha da temporada, calculada nos 2.238 jogos, "
        "existe para mostrar essa variação.</p>"
    )


def analise_fixa_comparacao() -> str:
    """Quadro de decisão com a tabela documentada de Ambos, K = 3."""
    return (
        "<p><strong>Análise do grupo (configuração padrão).</strong> "
        "Ambos os times, K = 3. K-Means: Silhouette 0,16, Davies-Bouldin 1,75, "
        "Calinski-Harabasz 32,54, maior cluster com 38,00% dos jogos. Ward: 0,14, "
        "1,90 e 28,15. Spectral: 0,15, 1,78 e 30,23. GMM: 0,10, 2,02 e 20,30. "
        "DBSCAN: 2 clusters, Silhouette 0,15, Davies-Bouldin 1,03, Calinski-Harabasz "
        "4,71 e 29,33% de ruído. O Davies-Bouldin menor do DBSCAN não o torna a "
        "melhor partição: a métrica foi calculada sem quase um terço dos jogos. "
        "Para decidir o relato do grupo, o K-Means é o algoritmo: melhor Silhouette "
        "entre quem classifica todos os jogos, melhor Calinski-Harabasz e três "
        "rótulos que cabem numa frase de basquete. Ward e Spectral servem de "
        "conferência. GMM documenta a incerteza. DBSCAN lista o que não entrou "
        "em densidade nenhuma.</p>"
    )
