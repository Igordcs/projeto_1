"""Gráficos do Projeto 3. Recebem DataFrames do contrato e devolvem HTML do Plotly.

Não chamam os módulos de técnica. O visual segue o Projeto 2: template branco, separador
decimal brasileiro, título centralizado e legenda com título.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import skew
from sklearn.linear_model import LinearRegression

from core.fs_data import VAR_UNITS, base_code, var_label

METHOD_COLORS: dict[str, str] = {
    "pearson": "#0072B2",
    "spearman": "#56B4E9",
    "pvalue": "#009E73",
    "vif": "#999999",
    "mutual_info": "#E69F00",
    "random_forest": "#D55E00",
    "permutation": "#CC79A7",
    "lasso": "#000000",
    "hybrid": "#7B3294",
}
TEAM_COLORS: dict[str, str] = {
    "Boston Celtics": "#007A33",
    "New Orleans Pelicans": "#0C2340",
}
_CLASS_POSITIVE = "#1A9850"
_CLASS_MODERATE = "#91CF60"
_CLASS_WEAK = "#FEE08B"
_CLASS_ABSENT = "#BDBDBD"
_CLASS_NEGATIVE = "#D73027"

_PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}
_FONT = "Segoe UI, Roboto, 'Helvetica Neue', Arial, sans-serif"
_HYBRID_FIXAS = {
    "Posição híbrida", "Variável", "Nome", "Posição média",
    "Vezes no Top 3", "Vezes no Top 5", "Vezes no Top 10", "Consistência",
}
_STAB_FIXAS = {"Variável", "Nome"}


def _fmt(valor, casas: int = 3) -> str:
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(numero):
        return "∞" if numero > 0 else "—"
    return f"{numero:.{casas}f}".replace(".", ",")


def _rotulo(codigo: str) -> str:
    return var_label(str(codigo))


def _eixo(codigo: str) -> str:
    return var_label(str(codigo), with_unit=True)


def _titulo(base: str, contexto: str = "") -> str:
    contexto = (contexto or "").strip()
    return f"{base} — {contexto}" if contexto else base


def _finalize(fig: go.Figure, title: str, x_title: str, y_title: str, legend_title: str, height: int = 480) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        separators=",.",
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
        font=dict(family=_FONT, size=13, color="#222222"),
        height=height,
        margin=dict(l=80, r=30, t=90, b=70),
        legend=dict(title=dict(text=legend_title or ""), bgcolor="rgba(255,255,255,0.9)"),
        hoverlabel=dict(font=dict(size=12, family=_FONT)),
    )
    fig.update_xaxes(title=dict(text=x_title or "—"))
    fig.update_yaxes(title=dict(text=y_title or "—"))
    return fig


def _to_html(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config=_PLOTLY_CONFIG)


def _aviso(titulo: str, mensagem: str, x_title: str, y_title: str, legenda: str = "Legenda") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=mensagem, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=14))
    return _finalize(fig, titulo, x_title, y_title, legenda, height=320)


def _cor_classe(texto: str) -> str:
    t = str(texto).lower()
    if "negativa forte" in t or "efeito negativo" in t:
        return _CLASS_NEGATIVE
    if "não calculável" in t or "ausência" in t or "eliminad" in t or "irrelevante" in t or "nenhuma" in t or "perfeita" in t or "não significativa" in t:
        return _CLASS_ABSENT
    if "alta" in t and "multicolinearidade" in t:
        return _CLASS_NEGATIVE
    if "positiva forte" in t or "altamente" in t or "dependência alta" in t or "efeito positivo" in t or "baixa multicolinearidade" in t:
        return _CLASS_POSITIVE
    if "moderada" in t or "muito significativa" in t:
        return _CLASS_MODERATE
    if "fraca" in t or "marginal" in t:
        return _CLASS_WEAK
    if "significativa" in t or "importante" in t:
        return _CLASS_POSITIVE
    return METHOD_COLORS["pearson"]


def _top(ranking: pd.DataFrame, k: int) -> pd.DataFrame:
    if ranking is None or ranking.empty:
        return pd.DataFrame()
    n = max(int(k), 0)
    return ranking.head(n if n else 0).copy()


def _build_ranking_bar(ranking: pd.DataFrame, k: int, method_name: str, value_label: str, context: str = "") -> go.Figure:
    titulo = _titulo(f"Top {k} — {method_name}", context)
    eixo = value_label or "Valor"
    if ranking is None or ranking.empty or "Valor" not in ranking.columns:
        return _aviso(titulo, "Não há ranking para exibir.", eixo, "Variável", "Classificação")
    tabela = _top(ranking, k)
    if tabela.empty:
        return _aviso(titulo, "O Top pedido não tem linhas.", eixo, "Variável", "Classificação")
    tabela = tabela.iloc[::-1]
    nomes = tabela["Nome"].astype(str) if "Nome" in tabela.columns else tabela["Variável"].map(_rotulo)
    valores = pd.to_numeric(tabela["Valor"], errors="coerce")
    classes = tabela["Classificação"].astype(str) if "Classificação" in tabela.columns else pd.Series(["—"] * len(tabela))
    fig = go.Figure()
    for classe in list(dict.fromkeys(classes)):
        mask = classes == classe
        fig.add_trace(go.Bar(
            y=nomes[mask],
            x=valores[mask],
            orientation="h",
            name=classe,
            marker_color=_cor_classe(classe),
            text=[_fmt(v) for v in valores[mask]],
            textposition="outside",
            hovertemplate="%{y}<br>" + eixo + ": %{x:.3f}<extra>" + classe + "</extra>",
        ))
    altura = max(420, 36 * len(tabela) + 140)
    _finalize(fig, titulo, eixo, "Variável", "Classificação", height=altura)
    if valores.notna().any() and float(np.nanmin(valores)) < 0 < float(np.nanmax(valores)):
        fig.add_vline(x=0, line_color="#333333", line_width=1)
    return fig


def ranking_bar(ranking: pd.DataFrame, k: int, method_name: str, value_label: str, context: str = "") -> str:
    return _to_html(_build_ranking_bar(ranking, k, method_name, value_label, context))


def _build_correlation_heatmap(X: pd.DataFrame, y: pd.Series, method: str = "pearson", context: str = "") -> go.Figure:
    nome = "Spearman" if method == "spearman" else "Pearson"
    titulo = _titulo(f"Matriz de correlação de {nome}", context)
    if X is None or X.empty:
        return _aviso(titulo, "Não há candidatas para a matriz.", "Variável", "Variável", "Correlação")
    alvo = str(y.name or "alvo")
    dados = X.copy()
    dados.insert(0, alvo, y.to_numpy())
    matriz = dados.corr(method="spearman" if method == "spearman" else "pearson")
    rotulos = [_rotulo(c) for c in matriz.columns]
    texto = [[_fmt(v) for v in linha] for linha in matriz.to_numpy()]
    fig = go.Figure(data=go.Heatmap(
        z=matriz.to_numpy(),
        x=rotulos,
        y=rotulos,
        zmin=-1,
        zmax=1,
        colorscale="RdBu",
        reversescale=True,
        text=texto,
        texttemplate="%{text}",
        colorbar=dict(title=dict(text=f"ρ" if method == "spearman" else "r")),
        hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>",
    ))
    altura = max(480, 28 * len(rotulos) + 160)
    _finalize(fig, titulo, "Variável", "Variável", "Correlação", height=altura)
    return fig


def correlation_heatmap(X: pd.DataFrame, y: pd.Series, method: str = "pearson", context: str = "") -> str:
    return _to_html(_build_correlation_heatmap(X, y, method, context))


def _build_scatter_target(X: pd.DataFrame, y: pd.Series, var: str, meta: pd.DataFrame | None = None) -> go.Figure:
    alvo = str(y.name or "alvo")
    titulo_base = f"{_rotulo(alvo)} × {_rotulo(var)}"
    if X is None or var not in X.columns:
        return _aviso(titulo_base, "A variável escolhida não está entre as candidatas.", _eixo(var), _eixo(alvo), "Tendência")
    x = X[var].to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    mascara = np.isfinite(x) & np.isfinite(y_arr)
    x, y_arr = x[mascara], y_arr[mascara]
    if len(x) < 2 or np.nanstd(x) == 0:
        return _aviso(titulo_base, "Não há variação suficiente para a dispersão.", _eixo(var), _eixo(alvo), "Tendência")
    r = float(np.corrcoef(x, y_arr)[0, 1])
    modelo = LinearRegression().fit(x.reshape(-1, 1), y_arr)
    grade = np.linspace(float(x.min()), float(x.max()), 40)
    reta = modelo.predict(grade.reshape(-1, 1))
    hover = "x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>"
    texto = None
    if meta is not None and len(meta) == len(mascara):
        meta_f = meta.iloc[np.flatnonzero(mascara)].reset_index(drop=True)
        datas = pd.to_datetime(meta_f["GAME_DATE"], errors="coerce").dt.strftime("%d/%m/%Y") if "GAME_DATE" in meta_f.columns else pd.Series([""] * len(x))
        adversario = meta_f["OPPONENT"].astype(str) if "OPPONENT" in meta_f.columns else pd.Series([""] * len(x))
        texto = [f"{d}<br>vs {a}" for d, a in zip(datas.fillna(""), adversario)]
        hover = "%{text}<br>x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y_arr, mode="markers", name="Jogos", text=texto,
        marker=dict(color=METHOD_COLORS["pearson"], size=8, opacity=0.85),
        hovertemplate=hover,
    ))
    fig.add_trace(go.Scatter(
        x=grade, y=reta, mode="lines", name="Reta OLS",
        line=dict(color=_CLASS_NEGATIVE, width=2),
        hovertemplate="reta: %{y:.3f}<extra></extra>",
    ))
    _finalize(
        fig,
        f"{titulo_base} (r = {_fmt(r)})",
        _eixo(var),
        _eixo(alvo),
        "Série",
    )
    return fig


def scatter_target(X: pd.DataFrame, y: pd.Series, var: str, meta: pd.DataFrame | None = None) -> str:
    return _to_html(_build_scatter_target(X, y, var, meta))


def _build_pvalue_chart(ranking: pd.DataFrame, k: int) -> go.Figure:
    titulo = f"Top {k} — −log10(p) na regressão múltipla"
    if ranking is None or ranking.empty or "p-valor" not in ranking.columns:
        return _aviso(titulo, "O ranking não traz p-valor.", "−log10(p-valor)", "Variável", "Evidência")
    tabela = _top(ranking, k).iloc[::-1]
    if tabela.empty:
        return _aviso(titulo, "O Top pedido não tem linhas.", "−log10(p-valor)", "Variável", "Evidência")
    p = pd.to_numeric(tabela["p-valor"], errors="coerce").to_numpy(dtype=float)
    with np.errstate(divide="ignore"):
        altura_p = np.where(np.isfinite(p) & (p > 0), -np.log10(p), np.where(p == 0, 300.0, np.nan))
    nomes = tabela["Nome"].astype(str) if "Nome" in tabela.columns else tabela["Variável"].map(_rotulo)
    fig = go.Figure(go.Bar(
        y=nomes, x=altura_p, orientation="h", name="−log10(p)",
        marker_color=METHOD_COLORS["pvalue"],
        hovertemplate="%{y}<br>−log10(p): %{x:.3f}<extra></extra>",
    ))
    fig.add_vline(x=-np.log10(0.05), line_dash="dash", line_color="#333333", annotation_text="p = 0,05", annotation_position="top")
    fig.add_vline(x=-np.log10(0.01), line_dash="dot", line_color="#D73027", annotation_text="p = 0,01", annotation_position="top")
    _finalize(fig, titulo, "−log10(p-valor)", "Variável", "Evidência", height=max(420, 36 * len(tabela) + 140))
    return fig


def pvalue_chart(ranking: pd.DataFrame, k: int) -> str:
    return _to_html(_build_pvalue_chart(ranking, k))


def _build_vif_chart(ranking: pd.DataFrame) -> go.Figure:
    titulo = "VIF inicial das candidatas"
    if ranking is None or ranking.empty or "Valor" not in ranking.columns:
        return _aviso(titulo, "Não há VIF para exibir.", "VIF (adimensional)", "Variável", "Situação")
    tabela = ranking.copy()
    nomes = tabela["Nome"].astype(str) if "Nome" in tabela.columns else tabela["Variável"].map(_rotulo)
    bruto = pd.to_numeric(tabela["Valor"], errors="coerce").to_numpy(dtype=float)
    finitos = bruto[np.isfinite(bruto)]
    teto = float(max(100.0, np.nanmax(finitos) * 1.15)) if len(finitos) else 100.0
    exibir = np.where(np.isfinite(bruto), bruto, teto)
    eliminada = tabela["Eliminada na rodada"].notna() if "Eliminada na rodada" in tabela.columns else pd.Series(False, index=tabela.index)
    cores = np.where(eliminada.to_numpy() | ~np.isfinite(bruto), _CLASS_ABSENT, METHOD_COLORS["vif"])
    textos = ["∞" if not np.isfinite(v) else _fmt(v, 2) for v in bruto]
    fig = go.Figure(go.Bar(
        y=nomes, x=exibir, orientation="h", name="VIF inicial",
        marker_color=cores, text=textos, textposition="outside",
        hovertemplate="%{y}<br>VIF: %{text}<extra></extra>",
    ))
    fig.add_vline(x=5, line_dash="dash", line_color="#91CF60", annotation_text="VIF = 5")
    fig.add_vline(x=10, line_dash="dash", line_color="#D73027", annotation_text="VIF = 10")
    _finalize(fig, titulo, "VIF (adimensional)", "Variável", "Situação", height=max(460, 28 * len(tabela) + 150))
    if np.nanmax(exibir) > 100:
        fig.update_xaxes(type="log")
    return fig


def vif_chart(ranking: pd.DataFrame) -> str:
    return _to_html(_build_vif_chart(ranking))


def _build_lasso_path_chart(path: pd.DataFrame, alpha: float) -> go.Figure:
    titulo = "Caminho de regularização do LASSO"
    if path is None or path.empty or "alpha" not in path.columns:
        return _aviso(titulo, "O caminho do LASSO não foi informado.", "log10(α)", "Coeficiente padronizado", "Variável")
    alphas = pd.to_numeric(path["alpha"], errors="coerce")
    log_a = np.log10(alphas.to_numpy(dtype=float))
    fig = go.Figure()
    for coluna in [c for c in path.columns if c != "alpha"]:
        coef = pd.to_numeric(path[coluna], errors="coerce")
        fig.add_trace(go.Scatter(
            x=log_a, y=coef, mode="lines", name=_rotulo(coluna),
            hovertemplate=_rotulo(coluna) + "<br>log10(α): %{x:.3f}<br>coef.: %{y:.3f}<extra></extra>",
        ))
    if np.isfinite(alpha) and alpha > 0:
        fig.add_vline(x=float(np.log10(alpha)), line_dash="dash", line_color="#000000", annotation_text="α escolhido")
    _finalize(fig, titulo, "log10(α)", "Coeficiente padronizado", "Variável", height=520)
    return fig


def lasso_path_chart(path: pd.DataFrame, alpha: float) -> str:
    return _to_html(_build_lasso_path_chart(path, alpha))


def _build_importance_chart(ranking: pd.DataFrame, k: int, method_name: str, error_col: str | None = None) -> go.Figure:
    titulo = f"Top {k} — {method_name}"
    if ranking is None or ranking.empty or "Valor" not in ranking.columns:
        return _aviso(titulo, "Não há importância para exibir.", "Importância (soma = 1)", "Variável", "Método")
    tabela = _top(ranking, k).iloc[::-1]
    if tabela.empty:
        return _aviso(titulo, "O Top pedido não tem linhas.", "Importância (soma = 1)", "Variável", "Método")
    nomes = tabela["Nome"].astype(str) if "Nome" in tabela.columns else tabela["Variável"].map(_rotulo)
    valores = pd.to_numeric(tabela["Valor"], errors="coerce")
    erro = None
    if error_col and error_col in tabela.columns:
        erro = pd.to_numeric(tabela[error_col], errors="coerce").fillna(0).to_numpy()
    fig = go.Figure(go.Bar(
        y=nomes, x=valores, orientation="h", name=method_name,
        marker_color=METHOD_COLORS.get("random_forest", "#D55E00"),
        error_x=dict(type="data", array=erro, visible=erro is not None),
        hovertemplate="%{y}<br>importância: %{x:.3f}<extra></extra>",
    ))
    _finalize(fig, titulo, "Importância (soma = 1)", "Variável", "Método", height=max(420, 36 * len(tabela) + 140))
    return fig


def importance_chart(ranking: pd.DataFrame, k: int, method_name: str, error_col: str | None = None) -> str:
    return _to_html(_build_importance_chart(ranking, k, method_name, error_col))


def _colunas_metodo(hybrid: pd.DataFrame) -> list[str]:
    return [c for c in hybrid.columns if c not in _HYBRID_FIXAS]


def _build_hybrid_heatmap(hybrid: pd.DataFrame, k: int) -> go.Figure:
    titulo = f"Posições no Top {k} híbrido"
    if hybrid is None or hybrid.empty:
        return _aviso(titulo, "Não há ranking híbrido.", "Método", "Variável", "Posição")
    metodos = _colunas_metodo(hybrid)
    if not metodos:
        return _aviso(titulo, "O híbrido não tem colunas de método.", "Método", "Variável", "Posição")
    tabela = hybrid.sort_values("Posição híbrida").head(max(int(k), 1)) if "Posição híbrida" in hybrid.columns else hybrid.head(max(int(k), 1))
    z = tabela[metodos].apply(pd.to_numeric, errors="coerce")
    nomes = tabela["Nome"].astype(str) if "Nome" in tabela.columns else tabela.get("Variável", pd.Series(range(len(tabela)))).map(_rotulo)
    texto = [[_fmt(v, 0) if np.isfinite(v) else "—" for v in linha] for linha in z.to_numpy(dtype=float)]
    fig = go.Figure(data=go.Heatmap(
        z=z.to_numpy(dtype=float),
        x=metodos,
        y=nomes,
        colorscale="Purples",
        reversescale=True,
        text=texto,
        texttemplate="%{text}",
        colorbar=dict(title=dict(text="Posição")),
        hovertemplate="%{y} · %{x}: posição %{z:.0f}<extra></extra>",
    ))
    _finalize(fig, titulo, "Método", "Variável", "Posição (1 = melhor)", height=max(420, 32 * len(tabela) + 160))
    return fig


def hybrid_heatmap(hybrid: pd.DataFrame, k: int) -> str:
    return _to_html(_build_hybrid_heatmap(hybrid, k))


def _build_hybrid_bar(hybrid: pd.DataFrame, k: int) -> go.Figure:
    titulo = f"Top {k} do ranking híbrido"
    if hybrid is None or hybrid.empty or "Posição média" not in hybrid.columns:
        return _aviso(titulo, "Não há posição média.", "Posição média (menor é melhor)", "Variável", "Consistência")
    tabela = hybrid.sort_values("Posição média").head(max(int(k), 1)).iloc[::-1]
    nomes = tabela["Nome"].astype(str) if "Nome" in tabela.columns else tabela["Variável"].map(_rotulo)
    fig = go.Figure(go.Bar(
        y=nomes,
        x=pd.to_numeric(tabela["Posição média"], errors="coerce"),
        orientation="h",
        name="Posição média",
        marker_color=METHOD_COLORS["hybrid"],
        hovertemplate="%{y}<br>posição média: %{x:.3f}<extra></extra>",
    ))
    _finalize(fig, titulo, "Posição média (menor é melhor)", "Variável", "Consistência", height=max(420, 36 * len(tabela) + 140))
    return fig


def hybrid_bar(hybrid: pd.DataFrame, k: int) -> str:
    return _to_html(_build_hybrid_bar(hybrid, k))


def _build_stability_heatmap(stab: pd.DataFrame) -> go.Figure:
    titulo = "Estabilidade no bootstrap em blocos"
    if stab is None or stab.empty:
        return _aviso(titulo, "Não há estabilidade para exibir.", "Método", "Variável", "% no Top k")
    colunas = [c for c in stab.columns if c not in _STAB_FIXAS]
    if not colunas:
        return _aviso(titulo, "A tabela de estabilidade não tem percentuais.", "Método", "Variável", "% no Top k")
    z = stab[colunas].apply(pd.to_numeric, errors="coerce")
    nomes = stab["Nome"].astype(str) if "Nome" in stab.columns else stab.get("Variável", pd.Series(range(len(stab)))).astype(str)
    fig = go.Figure(data=go.Heatmap(
        z=z.to_numpy(dtype=float),
        x=colunas,
        y=nomes,
        zmin=0,
        zmax=100,
        colorscale="YlGn",
        colorbar=dict(title=dict(text="%"), ticksuffix="%"),
        hovertemplate="%{y} · %{x}: %{z:.3f}%<extra></extra>",
    ))
    _finalize(fig, titulo, "Método", "Variável", "% das reamostragens no Top k", height=max(460, 26 * len(stab) + 160))
    return fig


def stability_heatmap(stab: pd.DataFrame) -> str:
    return _to_html(_build_stability_heatmap(stab))


def _build_evaluation_chart(ev: pd.DataFrame) -> go.Figure:
    titulo = "R² de treino e de validação por conjunto"
    precisas = {"Conjunto", "Modelo", "R² treino", "R² validação"}
    if ev is None or ev.empty or not precisas.issubset(ev.columns):
        return _aviso(titulo, "A tabela de avaliação está incompleta.", "Conjunto de variáveis", "R²", "Modelo")
    fig = go.Figure()
    cores = {"Regressão Linear": METHOD_COLORS["pearson"], "Random Forest": METHOD_COLORS["random_forest"]}
    for modelo, bloco in ev.groupby("Modelo", sort=False):
        fig.add_trace(go.Bar(
            name=f"{modelo} — treino",
            x=bloco["Conjunto"],
            y=pd.to_numeric(bloco["R² treino"], errors="coerce"),
            marker_color=cores.get(str(modelo), METHOD_COLORS["lasso"]),
            hovertemplate="%{x}<br>R² treino: %{y:.3f}<extra>" + str(modelo) + "</extra>",
        ))
        fig.add_trace(go.Bar(
            name=f"{modelo} — validação",
            x=bloco["Conjunto"],
            y=pd.to_numeric(bloco["R² validação"], errors="coerce"),
            marker_color=cores.get(str(modelo), METHOD_COLORS["lasso"]),
            marker_pattern_shape="/",
            hovertemplate="%{x}<br>R² validação: %{y:.3f}<extra>" + str(modelo) + "</extra>",
        ))
    fig.update_layout(barmode="group")
    _finalize(fig, titulo, "Conjunto de variáveis", "R²", "Modelo", height=480)
    return fig


def evaluation_chart(ev: pd.DataFrame) -> str:
    return _to_html(_build_evaluation_chart(ev))


def _build_distribution_chart(X: pd.DataFrame, var: str) -> go.Figure:
    titulo = f"Distribuição de {_rotulo(var)}"
    if X is None or var not in getattr(X, "columns", []):
        return _aviso(titulo, "A variável não está na matriz.", _eixo(var), "Frequência (jogos)", "Referência")
    serie = pd.to_numeric(X[var], errors="coerce").dropna()
    if serie.empty:
        return _aviso(titulo, "A variável não tem valores.", _eixo(var), "Frequência (jogos)", "Referência")
    media = float(serie.mean())
    mediana = float(serie.median())
    g1 = float(skew(serie.to_numpy(dtype=float), bias=False)) if len(serie) > 2 else float("nan")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.28, 0.72], vertical_spacing=0.04)
    fig.add_trace(go.Box(x=serie, name="Boxplot", marker_color=METHOD_COLORS["spearman"], boxmean=True), row=1, col=1)
    fig.add_trace(go.Histogram(x=serie, name="Histograma", marker_color=METHOD_COLORS["pearson"], nbinsx=15), row=2, col=1)
    fig.add_vline(x=media, line_color=_CLASS_NEGATIVE, annotation_text="média")
    fig.add_vline(x=mediana, line_dash="dash", line_color=_CLASS_POSITIVE, annotation_text="mediana")
    unidade = VAR_UNITS.get(base_code(var), "por jogo")
    _finalize(fig, f"{titulo} (assimetria g1 = {_fmt(g1)})", f"{_rotulo(var)} ({unidade})", "Boxplot", "Referência", height=520)
    fig.update_yaxes(title_text="Frequência (jogos)", row=2, col=1)
    return fig


def distribution_chart(X: pd.DataFrame, var: str) -> str:
    return _to_html(_build_distribution_chart(X, var))


def _posicao(tabela: pd.DataFrame, codigo: str) -> float:
    if tabela is None or tabela.empty or "Variável" not in tabela.columns:
        return float("nan")
    linhas = tabela.loc[tabela["Variável"].astype(str) == str(codigo)]
    if linhas.empty or "Posição híbrida" not in linhas.columns:
        return float("nan")
    return float(linhas.iloc[0]["Posição híbrida"])


def _build_team_comparison_chart(hybrid_a: pd.DataFrame, hybrid_b: pd.DataFrame, team_a: str, team_b: str, k: int) -> go.Figure:
    titulo = f"Top {k} híbrido — {team_a} × {team_b}"
    eixo = "Posição no ranking híbrido (1 = melhor)"
    if hybrid_a is None or hybrid_b is None or hybrid_a.empty or hybrid_b.empty:
        return _aviso(titulo, "Falta o híbrido de um dos times.", eixo, "Variável", "Time")
    corte = max(int(k), 1)

    def _chaves(tabela: pd.DataFrame) -> list[str]:
        if "Posição híbrida" not in tabela.columns:
            return []
        return tabela.sort_values("Posição híbrida").head(corte)["Variável"].astype(str).tolist()

    chaves = list(dict.fromkeys(_chaves(hybrid_a) + _chaves(hybrid_b)))
    if not chaves:
        return _aviso(titulo, "Nenhuma variável entrou no Top pedido.", eixo, "Variável", "Time")
    ya, yb = [], []
    for chave in chaves:
        ya.append(_posicao(hybrid_a, chave))
        yb.append(_posicao(hybrid_b, chave))
    rotulos = [_rotulo(c) for c in chaves]
    fig = go.Figure()
    for i, rotulo in enumerate(rotulos):
        fig.add_trace(go.Scatter(
            x=[ya[i], yb[i]], y=[rotulo, rotulo], mode="lines",
            line=dict(color="#BDBDBD", width=2), showlegend=False, hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter(
        x=ya, y=rotulos, mode="markers", name=team_a,
        marker=dict(color=TEAM_COLORS.get(team_a, METHOD_COLORS["pearson"]), size=11),
        hovertemplate=team_a + "<br>%{y}: posição %{x:.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=yb, y=rotulos, mode="markers", name=team_b,
        marker=dict(color=TEAM_COLORS.get(team_b, METHOD_COLORS["lasso"]), size=11, symbol="diamond"),
        hovertemplate=team_b + "<br>%{y}: posição %{x:.0f}<extra></extra>",
    ))
    _finalize(fig, titulo, eixo, "Variável", "Time", height=max(420, 32 * len(chaves) + 150))
    fig.update_xaxes(autorange="reversed")
    return fig


def team_comparison_chart(hybrid_a: pd.DataFrame, hybrid_b: pd.DataFrame, team_a: str, team_b: str, k: int) -> str:
    return _to_html(_build_team_comparison_chart(hybrid_a, hybrid_b, team_a, team_b, k))
