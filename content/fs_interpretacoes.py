"""Projeto 3 — textos de interpretação (parte b do relatório).

Duas camadas:
1. funções de texto dinâmico: recebem os resultados reais e devolvem HTML curto, com os números
   formatados por `fmt_number`/`fmt_pvalue` e começando por "Na configuração selecionada (…)";
2. análise crítica fixa ("Análise do grupo"), escrita a partir da saída real de
   `python -m selection.evaluation` (`docs/resultados_selecao.md`).

Nenhum número é inventado: tudo vem do código rodando sobre o CSV.
"""

from __future__ import annotations

import html
from typing import Iterable

import numpy as np
import pandas as pd

from core.fs_data import var_label
from core.fs_formatting import fmt_number

# ---------------------------------------------------------------------------
# Constantes de apoio
# ---------------------------------------------------------------------------

MEDE: dict[str, str] = {
    "pearson": "Mede a força e a direção da relação linear entre cada candidata e o alvo.",
    "spearman": "Mede se a relação é monotônica (sobe junto ou desce junto), mesmo sem ser uma reta.",
    "pvalue": "Mede se a candidata ainda explica o alvo depois de descontar o efeito das outras (regressão múltipla).",
    "vif": "Mede o quanto cada candidata é redundante em relação às demais (multicolinearidade), não a sua relevância.",
    "mutual_info": "Mede quanta informação a candidata compartilha com o alvo, inclusive em relações não lineares.",
    "random_forest": "Mede o quanto cada candidata reduz o erro das árvores de uma floresta aleatória.",
    "permutation": "Mede o quanto o desempenho fora da amostra piora quando a candidata é embaralhada.",
    "lasso": "Mede quais candidatas sobrevivem a uma regressão que penaliza coeficientes pequenos até zerá-los.",
}

CRITICA: dict[str, str] = {
    "pearson": (
        "Pearson só enxerga retas e sofre com valores atípicos. Ele também não separa causa de composição: "
        "quando o alvo é construído com a candidata, a correlação alta é uma identidade, não um achado."
    ),
    "spearman": (
        "Spearman é mais robusto a valores atípicos do que Pearson, mas continua avaliando cada candidata "
        "isoladamente. Se ele e Pearson discordam muito, vale olhar o gráfico de dispersão."
    ),
    "pvalue": (
        "O p-valor depende do conjunto de candidatas que entra no modelo. Com variáveis correlacionadas, "
        "o efeito de uma pode ser dividido com outra e nenhuma das duas parecer significativa."
    ),
    "vif": (
        "O VIF não diz se a variável ajuda a prever o alvo; só diz se ela repete informação de outras. "
        "Um VIF alto é motivo para escolher uma entre as variáveis redundantes, não para descartar todas."
    ),
    "mutual_info": (
        "A informação mútua é estimada com poucos jogos, então tem ruído. Ela não informa a direção do efeito "
        "e trata cada candidata sozinha, sem descontar a redundância entre elas."
    ),
    "random_forest": (
        "A importância por impureza (MDI) é calculada no treino, favorece variáveis contínuas e divide o crédito "
        "entre variáveis correlacionadas. Por isso ela deve ser lida junto com a Permutation Importance."
    ),
    "permutation": (
        "Com cerca de 75 jogos, cada dobra de validação tem poucos jogos e a queda de R² varia bastante. "
        "Quando duas variáveis são parecidas, embaralhar só uma delas subestima a sua importância."
    ),
    "lasso": (
        "O LASSO só captura efeito linear e, entre duas variáveis muito correlacionadas, tende a manter uma "
        "e zerar a outra de forma quase arbitrária. Zerar não significa que a variável é inútil."
    ),
}

_NAO_LINEARES = {"mutual_info", "random_forest", "permutation"}
_CONDICIONAIS = {"pvalue", "lasso"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _e(texto: object) -> str:
    return html.escape(str(texto))


def _ctx(contexto: str) -> str:
    return f"Na configuração selecionada ({_e(contexto)})"


def _num(x: object, casas: int = 3) -> str:
    return fmt_number(x, casas)


def _short(key: str) -> str:
    from selection import get_module

    try:
        return str(get_module(key).SHORT)
    except Exception:
        return key


def _name(key: str) -> str:
    from selection import get_module

    try:
        return str(get_module(key).NAME)
    except Exception:
        return key


def _lista_vars(ranking: pd.DataFrame, k: int, com_valor: bool = True) -> str:
    itens = []
    for _, row in ranking.head(int(k)).iterrows():
        nome = f"<strong>{_e(row['Nome'])}</strong>"
        itens.append(f"{nome} ({_num(row['Valor'])})" if com_valor else nome)
    return ", ".join(itens) if itens else "nenhuma variável"


def _top_codes(ranking: pd.DataFrame, k: int) -> list[str]:
    return [str(v) for v in ranking.head(int(k))["Variável"].tolist()]


def _frase_nomes(codigos: Iterable[str]) -> str:
    nomes = [f"<strong>{_e(var_label(c))}</strong>" for c in codigos]
    if not nomes:
        return "nenhuma variável"
    if len(nomes) == 1:
        return nomes[0]
    return ", ".join(nomes[:-1]) + " e " + nomes[-1]


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Índice de Jaccard |A ∩ B| / |A ∪ B| (0 quando os dois conjuntos são vazios)."""
    sa, sb = set(a), set(b)
    uniao = sa | sb
    return len(sa & sb) / len(uniao) if uniao else 0.0


def _paragrafos(*blocos: str) -> str:
    return "".join(f"<p>{b}</p>" for b in blocos if b)


# ---------------------------------------------------------------------------
# 1. Seleção por técnica
# ---------------------------------------------------------------------------

def texto_metodo(key: str, result, k: int, contexto: str) -> str:
    """Interpretação dinâmica de uma técnica: números reais do ranking + análise crítica."""
    rk: pd.DataFrame = result.ranking
    if rk.empty:
        return _paragrafos(f"{_ctx(contexto)}, não há candidatas para ranquear.")

    k_eff = min(int(k), len(rk))
    abertura = (
        f"{_ctx(contexto)}, {_e(_name(key))} coloca no Top {k_eff}: {_lista_vars(rk, k_eff)}. "
        f"A coluna Valor traz {_e(result.value_label)}; o ranking ordena por {_e(result.score_label)}."
    )
    if k_eff < int(k):
        abertura += f" Só há {len(rk)} candidatas, então todas aparecem."

    especifico = ""
    extra = result.extra or {}
    classes = rk["Classificação"].astype(str)

    if key in {"pearson", "spearman"}:
        fortes = int(classes.str.contains("forte", case=False).sum())
        sem_rel = int(classes.str.contains("ausência|não calculável", case=False, regex=True).sum())
        topo = rk.iloc[0]
        sinal = "positiva" if float(topo["Valor"]) > 0 else "negativa"
        especifico = (
            f"A relação do Top 1 ({_e(topo['Nome'])}) é {sinal}, com valor {_num(topo['Valor'])}. "
            f"{fortes} das {len(rk)} candidatas têm relação forte e {sem_rel} ficam sem relação relevante."
        )
    elif key == "pvalue":
        sig = int((pd.to_numeric(rk["p-valor"], errors="coerce") < 0.05).sum()) if "p-valor" in rk else 0
        especifico = (
            f"{sig} candidata(s) têm p &lt; 0,05 depois de descontar as demais. "
            f"O modelo completo tem R² = {_num(extra.get('r2'))} e R² ajustado = {_num(extra.get('r2_adj'))}."
        )
    elif key == "vif":
        valores = pd.to_numeric(rk["Valor"], errors="coerce")
        altos = int(((valores > 10) | np.isinf(valores)).sum())
        medios = int(((valores > 5) & (valores <= 10)).sum())
        ordem = extra.get("eliminated_order") or []
        primeira = f" A primeira a ser eliminada na rodada foi {_e(var_label(ordem[0]))}." if ordem else ""
        especifico = (
            f"{altos} candidata(s) têm VIF acima de 10 (multicolinearidade forte) e {medios} ficam entre 5 e 10."
            f"{primeira}"
        )
    elif key == "mutual_info":
        flags = extra.get("nonlinear_candidates") or []
        if flags:
            especifico = (
                "Entram no Top 5 com |r| de Pearson abaixo de 0,30: "
                + _e(", ".join(flags))
                + ". É um indício de relação não linear que a correlação não captura."
            )
        else:
            especifico = "Nenhuma variável do Top 5 tem |r| de Pearson abaixo de 0,30: a MI concorda com a leitura linear."
    elif key == "random_forest":
        especifico = (
            f"A floresta chega a R² de treino = {_num(extra.get('train_r2'))}, R² OOB = {_num(extra.get('oob_r2'))} "
            f"e R² de validação cronológica = {_num(extra.get('cv_r2'))}. "
            "A distância entre treino e validação mostra o quanto a importância é inflada pelo ajuste ao treino."
        )
    elif key == "permutation":
        consistentes = int(classes.str.startswith("Importante").sum())
        irrelev = int(classes.str.startswith("Irrelevante").sum())
        especifico = (
            f"{consistentes} variável(is) têm queda consistente de R² (Valor − 2·DP &gt; 0) e {irrelev} são "
            "irrelevantes (embaralhar não piora o modelo)."
        )
    elif key == "lasso":
        n_sel = int(extra.get("n_selected", 0))
        especifico = (
            f"O LASSO manteve {n_sel} de {len(rk)} variáveis, com α = {_num(extra.get('alpha'), 4)} "
            f"e R² de validação cronológica = {_num(extra.get('cv_r2'))}."
        )

    notas = "".join(f'<p class="small text-muted mb-1">Aviso do método: {_e(n)}</p>' for n in result.notes)
    critica = f"<strong>Análise crítica.</strong> {_e(CRITICA.get(key, ''))}"
    return _paragrafos(abertura, especifico, critica) + notas


def texto_concordancia(results: dict, k: int = 5, contexto: str = "") -> str:
    """Quais variáveis aparecem no Top k de quase todas as técnicas e quais só em uma."""
    if not results:
        return _paragrafos("Não há resultados para comparar.")
    contagem: dict[str, list[str]] = {}
    for key, res in results.items():
        for cod in _top_codes(res.ranking, k):
            contagem.setdefault(cod, []).append(key)
    n = len(results)
    quase_todas = [c for c, ms in contagem.items() if len(ms) / n >= 0.75]
    so_uma = {c: ms[0] for c, ms in contagem.items() if len(ms) == 1}

    p1 = (
        f"{_ctx(contexto)}, {len(contagem)} variáveis diferentes aparecem no Top {int(k)} de pelo menos uma das "
        f"{n} técnicas. "
    )
    if quase_todas:
        p1 += (
            "Estão no Top " + str(int(k)) + " de pelo menos 75% das técnicas: "
            + _frase_nomes(sorted(quase_todas, key=lambda c: -len(contagem[c])))
            + ". Quando métodos de famílias diferentes apontam a mesma variável, a evidência é mais confiável."
        )
    else:
        p1 += "Nenhuma variável está no Top " + str(int(k)) + " de 75% ou mais das técnicas: há pouco consenso."

    if so_uma:
        partes = []
        for cod, metodo in sorted(so_uma.items()):
            if metodo in _NAO_LINEARES:
                motivo = "capta relação não linear ou interação"
            elif metodo in _CONDICIONAIS:
                motivo = "tem efeito condicional às demais variáveis"
            elif metodo == "vif":
                motivo = "aparece por ser redundante, não por ser relevante"
            else:
                motivo = "tem relação linear/monotônica isolada com o alvo"
            partes.append(f"<strong>{_e(var_label(cod))}</strong> só em {_e(_short(metodo))} ({motivo})")
        p2 = "Aparecem em uma única técnica: " + "; ".join(partes) + "."
    else:
        p2 = "Nenhuma variável aparece em uma única técnica."

    p3 = (
        "Discordâncias são esperadas: técnicas lineares (Pearson, Spearman, p-valor, LASSO) e não lineares "
        "(MI, Random Forest, Permutation) respondem a perguntas diferentes, e o VIF mede redundância, não relevância."
    )
    return _paragrafos(p1, p2, p3)


# ---------------------------------------------------------------------------
# 2. Híbrido
# ---------------------------------------------------------------------------

def texto_hibrido(hybrid: pd.DataFrame, methods: list[str], contexto: str) -> str:
    """Interpretação do ranking híbrido (Borda) com os números reais."""
    if hybrid is None or hybrid.empty:
        return _paragrafos("Não há ranking híbrido para esta configuração.")
    nomes_metodos = ", ".join(_short(m) for m in methods)
    topo = hybrid.head(5)
    itens = ", ".join(
        f"{i}º <strong>{_e(r['Nome'])}</strong> (posição média {_num(r['Posição média'])})"
        for i, (_, r) in enumerate(topo.iterrows(), start=1)
    )
    p1 = f"{_ctx(contexto)}, combinando {len(methods)} técnicas ({_e(nomes_metodos)}), o Top 5 híbrido é: {itens}."
    altas = hybrid[hybrid["Consistência"] == "Alta"]
    baixas_no_top = hybrid.head(5)[hybrid.head(5)["Consistência"] == "Baixa"]
    p2 = (
        f"{len(altas)} variável(is) têm consistência alta (Top 5 em pelo menos 75% das técnicas escolhidas)"
        + (": " + _frase_nomes(altas["Variável"].tolist()) if len(altas) else "")
        + "."
    )
    if len(baixas_no_top):
        p2 += (
            " Atenção: " + _frase_nomes(baixas_no_top["Variável"].tolist())
            + " está no Top 5 híbrido, mas com consistência baixa, ou seja, é puxada por poucas técnicas."
        )
    p3 = (
        "A média de posições (Borda) evita misturar escalas incompatíveis (r, p-valor, nats, MDI, queda de R², coeficiente), "
        "mas dá o mesmo peso a todas as técnicas escolhidas. Escolher várias técnicas parecidas entre si "
        "(por exemplo, duas de correlação) inflaciona o peso dessa família."
    )
    if "vif" in methods:
        p3 += " O VIF mede redundância e não relevância; incluí-lo no híbrido deve ser lido com cuidado."
    return _paragrafos(p1, p2, p3)


def texto_estabilidade(stab: pd.DataFrame, contexto: str, k: int) -> str:
    """Interpretação do bootstrap em blocos (instabilidade das variáveis)."""
    if stab is None or stab.empty:
        return _paragrafos("A estabilidade não pôde ser calculada nesta configuração.")
    colunas = [c for c in stab.columns if c not in {"Variável", "Nome", "Média"}]
    maximo = stab[colunas].max(axis=1)
    estaveis = stab.loc[maximo >= 80, "Variável"].tolist()
    instaveis = stab.loc[(maximo > 0) & (maximo < 60), "Variável"].tolist()
    p = (
        f"{_ctx(contexto)}, o bootstrap em blocos de 5 jogos consecutivos mostra, para cada técnica, "
        f"em que percentual das reamostragens a variável fica no Top {int(k)}. "
        f"{len(estaveis)} variável(is) ficam no Top {int(k)} em pelo menos 80% das reamostragens de alguma técnica"
        + (": " + _frase_nomes(estaveis) if estaveis else "")
        + f"; {len(instaveis)} aparecem e somem (menos de 60% no melhor caso)"
        + (": " + _frase_nomes(instaveis[:6]) if instaveis else "")
        + "."
    )
    p2 = (
        "Variáveis estáveis merecem confiança; as instáveis dependem de quais jogos entraram na amostra. "
        "Com cerca de 75 jogos, alguma instabilidade é inevitável."
    )
    return _paragrafos(p, p2)


def recomendar_conjunto(ev: pd.DataFrame) -> dict | None:
    """Escolhe entre Top 3, 5 e 10 o conjunto com maior R² de validação médio entre os dois modelos
    (desempate: menor diferença treino − validação, depois menos variáveis)."""
    if ev is None or ev.empty:
        return None
    sub = ev[ev["Conjunto"].isin(["Top 3", "Top 5", "Top 10"])]
    if sub.empty:
        return None
    agg = (
        sub.groupby("Conjunto", sort=False)
        .agg(
            r2_val=("R² validação", "mean"),
            gap=("Diferença treino − validação", "mean"),
            n=("Nº de variáveis", "first"),
        )
        .reset_index()
    )
    agg = agg.sort_values(["r2_val", "gap", "n"], ascending=[False, True, True], kind="mergesort")
    melhor = agg.iloc[0]
    todas = ev[ev["Conjunto"] == "Todas as candidatas"]
    r2_todas = float(todas["R² validação"].mean()) if len(todas) else float("nan")
    gap_todas = float(todas["Diferença treino − validação"].mean()) if len(todas) else float("nan")
    return {
        "conjunto": str(melhor["Conjunto"]),
        "n": int(melhor["n"]),
        "r2_val": float(melhor["r2_val"]),
        "gap": float(melhor["gap"]),
        "r2_val_todas": r2_todas,
        "gap_todas": gap_todas,
    }


def texto_avaliacao(ev: pd.DataFrame, contexto: str) -> str:
    """Interpretação da validação cronológica dos subconjuntos e recomendação da seleção definitiva."""
    rec = recomendar_conjunto(ev)
    if rec is None:
        return _paragrafos("A validação dos subconjuntos não pôde ser calculada nesta configuração.")
    p1 = (
        f"{_ctx(contexto)}, cada conjunto foi treinado em jogos passados e validado em jogos futuros "
        "(TimeSeriesSplit com 5 dobras, sem embaralhar). "
        f"O melhor entre Top 3, Top 5 e Top 10 é o <strong>{_e(rec['conjunto'])}</strong> "
        f"({rec['n']} variáveis), com R² de validação médio de {_num(rec['r2_val'])} "
        f"e diferença treino − validação de {_num(rec['gap'])}."
    )
    p2 = (
        f"Usar todas as candidatas dá R² de validação médio de {_num(rec['r2_val_todas'])} e diferença treino − "
        f"validação de {_num(rec['gap_todas'])}. "
    )
    if np.isfinite(rec["gap_todas"]) and rec["gap_todas"] > rec["gap"] + 0.05:
        p2 += "Mais variáveis aumentaram a distância entre treino e validação: sinal de overfitting."
    else:
        p2 += "Mais variáveis não aumentaram de forma clara a distância entre treino e validação."
    lr = ev[ev["Modelo"] == "Regressão Linear"]
    rf = ev[ev["Modelo"] == "Random Forest"]
    p3 = ""
    if len(lr) and len(rf):
        p3 = (
            f"Entre os modelos, a Regressão Linear tem R² de validação médio de {_num(lr['R² validação'].mean())} "
            f"e a Random Forest de {_num(rf['R² validação'].mean())}. "
            "R² de validação baixo ou negativo indica que o alvo é pouco previsível com o conjunto testado."
        )
    return _paragrafos(p1, p2, p3)


# ---------------------------------------------------------------------------
# 3. Qualidade dos dados
# ---------------------------------------------------------------------------

def texto_qualidade(diag, contexto: str) -> str:
    """Interpretação das variáveis removidas e do diagnóstico de qualidade."""
    p = diag.params
    removidas = diag.removed
    p1 = (
        f"{_ctx(contexto)}, havia {p['n_candidatas_antes']} candidatas e restaram {p['n_candidatas_depois']} "
        f"em {p['n_obs']} jogos."
    )
    if not p["treat"]:
        p1 += " O tratamento está desligado: nada foi removido e as armadilhas abaixo continuam nos rankings."
        return _paragrafos(p1)
    if removidas.empty:
        return _paragrafos(p1 + " Nenhuma candidata precisou ser removida.")
    por_problema = removidas.groupby("Problema")["Variável"].apply(list).to_dict()
    partes = [f"{_e(prob)}: {_frase_nomes(vs)}" for prob, vs in por_problema.items()]
    p2 = "Foram removidas — " + "; ".join(partes) + "."
    q = diag.quality.copy()
    assimetricas = q[q["Assimetria"].abs() > 1]["Variável"].tolist() if "Assimetria" in q else []
    outl = int(q["Outliers (IQR)"].sum()) if "Outliers (IQR)" in q else 0
    p3 = (
        f"Entre as candidatas avaliadas, {len(assimetricas)} têm assimetria forte (|g1| &gt; 1) "
        f"e há {outl} valores atípicos pela regra 1,5 × IQR no total. Eles são jogos reais, por isso foram mantidos; "
        "Spearman, MI e Random Forest não dependem de normalidade."
    )
    return _paragrafos(p1, p2, p3)


def texto_antes_depois(sem: pd.DataFrame, com: pd.DataFrame, rotulo: str, contexto: str) -> str:
    """Compara o Top 5 sem tratamento × com tratamento (efeito do vazamento)."""
    topo_sem = _top_codes(sem, 5)
    topo_com = _top_codes(com, 5)
    saiu = [c for c in topo_sem if c not in topo_com]
    entrou = [c for c in topo_com if c not in topo_sem]
    p = (
        f"{_ctx(contexto)}, o Top 5 de {_e(rotulo)} sem tratamento é {_frase_nomes(topo_sem)}; "
        f"com tratamento é {_frase_nomes(topo_com)}."
    )
    if saiu:
        p += (
            " Saíram do Top 5 ao tratar: " + _frase_nomes(saiu)
            + (" e entraram: " + _frase_nomes(entrou) if entrou else "")
            + ". Essas variáveis eram falsas descobertas: ou compõem o alvo por definição "
            "(por exemplo, PTS = 2·FGM + FG3M + FTM) ou repetem outra candidata."
        )
    else:
        p += " O Top 5 não mudou: nesta configuração o tratamento não alterou o topo do ranking."
    return _paragrafos(p)


def texto_doze_problemas(tabela: pd.DataFrame, contexto: str) -> str:
    return _paragrafos(
        f"{_ctx(contexto)}, os 12 problemas do enunciado foram verificados com números reais: nove vêm do "
        "diagnóstico dos dados, a multicolinearidade vem do VIF, o overfitting da validação cronológica dos "
        "subconjuntos e a instabilidade do bootstrap em blocos.",
        "A coluna Tratamento diz o que foi feito em cada caso. Nada é removido sem registro: "
        "o que saiu do conjunto de candidatas aparece em vermelho logo abaixo.",
    )


# ---------------------------------------------------------------------------
# 4. Comparação entre times
# ---------------------------------------------------------------------------

def _top_codes_h(hyb: pd.DataFrame, k: int) -> list[str]:
    if hyb is None or hyb.empty:
        return []
    return [str(v) for v in hyb.sort_values("Posição híbrida").head(int(k))["Variável"].tolist()]


def texto_comparacao_times(
    hyb_a: pd.DataFrame, hyb_b: pd.DataFrame, team_a: str, team_b: str, k: int, contexto: str
) -> str:
    """Interpretação da comparação entre dois times: Jaccard e variáveis exclusivas."""
    a = _top_codes_h(hyb_a, k)
    b = _top_codes_h(hyb_b, k)
    j = jaccard(a, b)
    comuns = [c for c in a if c in b]
    so_a = [c for c in a if c not in b]
    so_b = [c for c in b if c not in a]
    p1 = (
        f"{_ctx(contexto)}, o índice de Jaccard entre os Top {int(k)} híbridos de {_e(team_a)} e {_e(team_b)} é "
        f"<strong>{_num(j)}</strong> (0 = nenhuma variável em comum; 1 = conjuntos idênticos). "
        f"{len(comuns)} variável(is) são comuns" + (": " + _frase_nomes(comuns) if comuns else "") + "."
    )
    p2 = f"Só em {_e(team_a)}: {_frase_nomes(so_a)}. Só em {_e(team_b)}: {_frase_nomes(so_b)}."
    p3 = (
        "Times diferentes têm estilos de jogo e elencos diferentes, então a lista de variáveis que acompanha o alvo "
        "também muda (OBS-2 do enunciado). Quando o Jaccard é alto, o resultado é mais geral; quando é baixo, "
        "uma seleção feita para um time não deve ser copiada para o outro."
    )
    return _paragrafos(p1, p2, p3)


# ---------------------------------------------------------------------------
# 5. Relatório
# ---------------------------------------------------------------------------

def texto_resumo_relatorio(tabela: pd.DataFrame | None) -> str:
    if tabela is None or tabela.empty:
        return _paragrafos(
            "A tabela-resumo calcula o ranking híbrido para dois times e cinco alvos. "
            "Ela leva alguns segundos na primeira vez e fica em cache depois."
        )
    return _paragrafos(
        "A tabela mostra que o Top 5 híbrido muda com o alvo e com o time. Variáveis ligadas ao volume e à eficiência "
        "dos arremessos dominam alvos de pontuação; assistências, rebotes e erros dependem mais de outras estatísticas. "
        "Os números são gerados pelo código nesta página, não digitados."
    )


LIMITACOES: list[tuple[str, str]] = [
    (
        "Poucas observações por time",
        "Cada time tem cerca de 75 jogos. Com 14 a 20 candidatas, a razão jogos/variáveis é baixa, "
        "e correlações, p-valores e importâncias variam bastante de uma amostra para outra.",
    ),
    (
        "Dependência temporal entre jogos",
        "Jogos seguidos de um mesmo time não são independentes (descanso, lesões, fase da temporada). "
        "Por isso a validação é sempre cronológica (TimeSeriesSplit) e o bootstrap é em blocos de 5 jogos.",
    ),
    (
        "Viés de seleção",
        "Só há a temporada regular 2025-26. Playoffs, outras temporadas e outros times podem ter relações diferentes.",
    ),
    (
        "Métodos lineares e não lineares discordam",
        "Pearson, Spearman, p-valor e LASSO medem efeitos lineares ou monotônicos; MI, Random Forest e Permutation "
        "aceitam curvas e interações. A discordância é informação, não erro.",
    ),
    (
        "Instabilidade",
        "Variáveis de importância média entram e saem do Top 5 conforme os jogos reamostrados. "
        "A tabela de estabilidade mostra quais podem ser usadas com confiança.",
    ),
    (
        "Ausência de PLUS_MINUS",
        "O exemplo do enunciado usa PLUS_MINUS, que não existe no nosso CSV. Usamos as estatísticas disponíveis.",
    ),
    (
        "Modo preditivo com baixo poder explicativo",
        "Nos dados reais (janela = 5), todos os subconjuntos tiveram R² de validação negativo para PTS "
        "(melhor caso: −0,255 nos Celtics e −0,278 nos Pelicans na Random Forest), mostrando que médias recentes "
        "do próprio time, sem dados do adversário e escalação, não bastam para prever o placar seguinte.",
    ),
]


# ---------------------------------------------------------------------------
# 6. Análise crítica fixa ("Análise do grupo") — números de docs/resultados_selecao.md
# ---------------------------------------------------------------------------

def analise_fixa(time: str, alvo: str, modo: str) -> str:
    """Texto fixo para as configurações padrão, conferido na saída real de `selection.evaluation`."""
    return _ANALISES.get((time, alvo, modo), "")


_ANALISES: dict[tuple[str, str, str], str] = {
    ("Boston Celtics", "PTS", "mesmo_jogo"): _paragrafos(
        "<strong>Análise do grupo (Boston Celtics · Pontos · modo explicativo, n = 74 jogos, 14 candidatas).</strong> "
        "Depois de remover FGM, FG3M e FTM (que compõem PTS por definição), OREB/DREB (redundância exata de REB) "
        "e MIN (240 minutos em 98,6% dos jogos), o <strong>aproveitamento nos arremessos de quadra (FG_PCT)</strong> "
        "é unânime em 1º lugar nos 4 métodos do híbrido padrão (posição média 1,000: Pearson r = 0,856, RF MDI = 0,493, "
        "Permutation queda de 0,319 e LASSO β = 10,015).",
        "No Top 5 híbrido aparecem em seguida FG3_PCT (posição média 2,750; r = 0,709), AST (4,250; r = 0,652), "
        "FTA (5,250) e FG3A (5,500). No basquete, isso reflete o estilo dos Celtics: ataque apoiado em eficiência "
        "de arremesso, alto volume e aproveitamento nas bolas de 3 e boa circulação de bola.",
        "As discordâncias entre técnicas são instrutivas: LASSO e p-valor sobem FGA (2º no LASSO, β = 5,844) e "
        "FTA (3º no LASSO, β = 4,831) e derrubam AST para 9º, porque, condicionalmente à eficiência e ao volume "
        "de arremessos, as assistências acrescentam menos informação nova. Na validação cronológica, o Top 5 linear "
        "chega a R² = 0,814 (MAE = 4,216) e o Top 10 a R² = 0,981 (MAE = 1,279), enquanto usar todas as 14 candidatas "
        "derruba o R² de validação para 0,421 (diferença treino − validação de 0,575) — sinal claro de overfitting.",
        "Em comparação aos Pelicans, Boston depende muito mais do perímetro (FG3_PCT em 2º e FG3A em 5º, contra 3º e "
        "11º em New Orleans) e de assistências (3º contra 6º).",
    ),
    ("New Orleans Pelicans", "PTS", "mesmo_jogo"): _paragrafos(
        "<strong>Análise do grupo (New Orleans Pelicans · Pontos · modo explicativo, n = 76 jogos, 14 candidatas).</strong> "
        "Assim como nos Celtics, FG_PCT é 1º unânime no híbrido padrão (posição média 1,000: Pearson r = 0,766, "
        "RF MDI = 0,476, Permutation queda de 0,618 e LASSO β = 8,611).",
        "O restante do Top 5 híbrido muda de perfil: entram FGA em 2º (posição média 2,750; LASSO β = 6,075), "
        "FG3_PCT em 3º (4,500), FTA em 4º (4,500; LASSO β = 5,690) e FT_PCT em 5º (5,500). Em quadra, a pontuação "
        "dos Pelicans depende proporcionalmente mais do volume de arremessos de quadra e das idas à linha de lance "
        "livre do que do volume de bolas de 3 (FG3A fica apenas em 11º).",
        "Assistências (AST) ilustram bem a diferença entre métodos: ficam em 2º em Pearson (0,563) e RF (0,098), "
        "mas caem para 8º na Permutation e 12º no LASSO (6º no híbrido), pois seu efeito sobre os pontos é absorvido "
        "por FG_PCT e FGA. Na validação cronológica, o Top 5 linear já atinge R² = 0,947 (MAE = 1,974; diferença "
        "treino − validação de apenas 0,031), mostrando um conjunto compacto e bem comportado.",
    ),
    ("Boston Celtics", "AST", "mesmo_jogo"): _paragrafos(
        "<strong>Análise do grupo (Boston Celtics · Assistências · modo explicativo, n = 74 jogos, 16 candidatas).</strong> "
        "O Top 4 híbrido tem consistência alta: FGM em 1º (posição média 1,500; r = 0,684; LASSO β = 1,716), "
        "FG3_PCT em 2º (3,000; r = 0,617), FG3M em 3º (3,250; r = 0,637) e PTS em 4º (5,000; 1º na Permutation com "
        "queda de 0,179, mas 15º no LASSO porque PTS é combinação linear de FGM e FG3M).",
        "No basquete a leitura é direta: assistência depende de cesta convertida (FGM), e nos Celtics boa parte "
        "das assistências nasce de passes para arremessos de 3 convertidos (FG3M e FG3_PCT). Na validação cronológica, "
        "o Top 3 linear obtém R² = 0,429 (MAE = 3,025), enquanto usar todas as 16 candidatas derruba o R² de validação "
        "para −0,226 (diferença treino − validação de 1,034), reforçando o valor da seleção enxuta.",
    ),
    ("New Orleans Pelicans", "AST", "mesmo_jogo"): _paragrafos(
        "<strong>Análise do grupo (New Orleans Pelicans · Assistências · modo explicativo, n = 76 jogos, 16 candidatas).</strong> "
        "No híbrido padrão lideram FG_PCT (posição média 1,750; RF = 0,194; Permutation = 0,085), FG3A (3,750; 2º em "
        "Permutation e LASSO), FGM (4,000; 1º em Pearson com 0,634 e no LASSO com 1,700, mas 12º na Permutation por "
        "dividir sinal com FG_PCT e PTS), FG3M (4,750) e FTA (5,500; efeito negativo no LASSO, β = −0,221, porque "
        "posses encerradas em falta/lance livre não geram assistência).",
        "Em relação aos Celtics, o núcleo de cestas convertidas e bolas de 3 se mantém, mas o poder explicativo "
        "fora da amostra é menor: R² de validação de 0,268 no Top 3 linear (contra 0,429 em Boston), caindo para "
        "−3,224 quando entram todas as 16 candidatas.",
    ),
    ("Boston Celtics", "PTS", "proximo_jogo"): _paragrafos(
        "<strong>Análise do grupo (Boston Celtics · Pontos · modo preditivo, janela = 5, n = 69 jogos, 17 candidatas).</strong> "
        "Ao usar apenas médias dos 5 jogos anteriores (sem vazamento temporal), o sinal cai drasticamente: a maior "
        "correlação de Pearson em módulo é AST_M5 (r = −0,214), seguida por FTA_M5 (0,212), e o LASSO zerou todas "
        "as 17 candidatas (todos os coeficientes = 0,000).",
        "No híbrido lideram AST_M5 (posição média 4,750), FTA_M5 (5,250) e FGA_M5 (5,500), mas com forte desacordo "
        "entre métodos (AST_M5 é 1º em Pearson/LASSO e 15º na Permutation). Na validação cronológica, todos os "
        "conjuntos têm R² de validação negativo (melhor caso: Top 5 na Random Forest com −0,255; com todas as 17 "
        "candidatas a Regressão Linear cai para −58,431). Conclusão: médias recentes do próprio time, sem dados do "
        "adversário nem escalação, não bastam para prever a pontuação do jogo seguinte.",
    ),
    ("New Orleans Pelicans", "PTS", "proximo_jogo"): _paragrafos(
        "<strong>Análise do grupo (New Orleans Pelicans · Pontos · modo preditivo, janela = 5, n = 71 jogos, 18 candidatas).</strong> "
        "O modo preditivo também apresenta sinal fraco, embora com mais convergência no topo: FG3A_M5 é 1º no híbrido "
        "(posição média 1,500: Pearson −0,277, RF 0,101, Permutation 0,008 e LASSO −0,809), seguido por FG3M_M5 "
        "(5,000) e HOME (6,250; Pearson +0,234 e LASSO +0,634, indicando leve vantagem jogando em casa).",
        "Ainda assim, a validação cronológica confirma o baixo poder preditivo: todos os subconjuntos têm R² de "
        "validação negativo (melhor caso: Top 5 na Random Forest com −0,278 e MAE = 9,783; com todas as 18 candidatas, "
        "a Regressão Linear cai para −18,311). Comparado aos Celtics, apenas o fator casa (HOME) e o volume recente "
        "de arremessos de 3 aparecem com alguma consistência nos Pelicans, mas sem força suficiente para previsão precisa.",
    ),
}
