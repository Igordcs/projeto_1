# Projeto 1 — Laboratório de Ciência de Dados (UFAPE)
**Análise Estatística e Qualidade de Dados da NBA (Temporada Regular 2025–2026): Boston Celtics vs. New Orleans Pelicans**

Sistema web interativo desenvolvido em **Flask + Pandas + SciPy + Statsmodels + Plotly** como substituto do relatório estático tradicional.

---

## Execução Rápida (Comando Único)

Para instalar as dependências e iniciar o servidor local em um único comando no terminal:

```bash
pip install -r requirements.txt && python main.py
```

*(Caso as dependências já estejam instaladas, basta executar `python main.py` e acessar `http://127.0.0.1:5000` no navegador).*

---

## Estrutura do Projeto

```text
projeto1/
├── app/
│   ├── __init__.py                 # Application Factory do Flask e filtros Jinja2
│   ├── data_loader.py              # Pipeline de limpeza e função única load_clean(team=None)
│   ├── routes.py                   # Blueprints por parte do projeto
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── preparacao.py           # Parte 1: Dicionário, Tratamentos, Especiais e Simulação MCAR/MAR
│   │   ├── outliers.py             # Parte 2: Z-score, IQR, Grubbs, ECOD, k-NN, DBSCAN e LOF
│   │   ├── descritiva.py           # Parte 3: Estatística descritiva, Boxplot anotado e Barras (Z-score da liga)
│   │   └── dispersao.py            # Parte 4: Assimetria (g1), CV, IQR e Síntese geral
│   ├── static/
│   │   ├── css/style.css           # Identidade visual responsiva
│   │   └── js/main.js              # Renderização Plotly e seletores dinâmicos
│   └── templates/
│       ├── base.html               # Layout base com menu lateral por seções
│       ├── index.html              # Painel executivo (Visão Geral)
│       ├── parte1/
│       │   ├── dicionario.html     # 1.1 Dicionário de Dados (Apêndice)
│       │   ├── tipos_tamanho.html  # 1.2 Tipos, Tamanho (2238×28 -> 150×34) e Sazonalidade
│       │   ├── tratamentos.html    # 1.3 Datas, Categóricas e Exclusão para ML/DL (Data Leakage)
│       │   ├── valores_especiais.html # 1.4 Zeros, Duplicados e Prorrogações (MIN != 240)
│       │   └── ausentes.html       # 1.5 Teoria MCAR/MAR/MNAR e Simulação (Little e Fairclough)
│       ├── parte2/
│       │   └── outliers.html       # 2. Outliers univariados e jogos de prorrogação
│       ├── parte3/
│       │   └── descritiva.html     # 3. Estatística descritiva, Boxplot anotado e Barras comparativas
│       └── parte4/
│           ├── assimetria.html     # 4.1 Assimetria (Fisher-Pearson ajustado), histograma+KDE e log1p
│           ├── cv.html             # 4.2 Coeficiente de variação, referência de Poisson e CV robusto
│           ├── iqr.html            # 4.3 Q1, Q3, IQR e limites de Tukey conferidos com o boxplot
│           └── sintese.html        # 4.4 Síntese e interpretação geral
├── data/
│   ├── raw/
│   │   └── stats_times_regular_final.csv  # Base bruta oficial (2238 linhas × 28 colunas, 30 times)
│   └── processed/
│       └── jogos_limpo.csv                # Recorte tratado (150 jogos × 34 colunas)
├── requirements.txt
├── main.py
└── README.md
```

---

## Convenções Metodológicas Fixas

- **Desvio padrão e variância amostrais:** Calculados com correção de Bessel (`ddof=1`).
- **Quartis ($Q_1, Q_3$) e IQR:** Interpolação linear padrão (`pandas`/`numpy`), utilizada de modo idêntico nas tabelas e nos boxplots. Os boxplots da Parte 4 recebem Q1, mediana, Q3 e bigodes já calculados, porque o `quartilemethod="linear"` do plotly.js interpola em p·n − 0,5 (Hazen), e não em (n − 1)·p.
- **Assimetria:** Fisher-Pearson ajustado (`scipy.stats.skew(..., bias=False)`); |g1| < 0,5 é aproximadamente simétrica, 0,5–1 moderada e ≥ 1 forte.
- **Critério de Outliers (Tukey):** Limites definidos por $Q_1 - 1{,}5 \times \text{IQR}$ e $Q_3 + 1{,}5 \times \text{IQR}$.
- **Coeficiente de Variação (CV):** Expresso em percentual com `ddof=1`.
- **Fonte única de dados limpos:** Todas as análises consomem `load_clean(team=None)` em `app/data_loader.py` a partir de `data/processed/jogos_limpo.csv`.

---

# Projeto 2 — Clustering (UFAPE 2026.2)

O mesmo sistema é o relatório de clustering de **Boston Celtics** e **New Orleans Pelicans**, e da liga inteira na Parte 3. Não há PDF separado: cada seção mostra a tabela ou o gráfico e a interpretação.

Flask foi mantido porque o enunciado pede um sistema navegável em Python, com o cálculo no servidor e o gráfico Plotly no navegador. O relatório inteiro cabe em rotas, templates e funções, sem um segundo framework.

## Quem fez o quê

| Pessoa | Entrega |
|---|---|
| Pessoa 1 | Dados, formatação, esqueleto das rotas e da teoria |
| Pessoa 2 | Cinco algoritmos, métricas, perfis dos clusters e justificativas |
| Pessoa 3 | Gráficos interativos em `core/charts.py` |
| Pessoa 4 | Páginas `/parte1`, `/parte2`, `/comparacao` e `/parte3`, textos, testes de rota, este README e o `Procfile` |

## Execução local (comando único)

Windows (cmd):

```bat
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt && python main.py
```

Windows (PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; python main.py
```

Linux e macOS:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python main.py
```

Abra `http://127.0.0.1:5000`. O clustering está em `/parte1`, `/parte2`, `/comparacao` e `/parte3`.

Testes:

```bash
python -m pytest
```

## Publicação

O `Procfile` sobe o app com `gunicorn main:app --timeout 120`. O objeto Flask está em `main.py`.

No [Render](https://render.com): **New → Web Service**, repositório desta pasta, branch `main`, ambiente Python, build `pip install -r requirements.txt`, start `gunicorn main:app --timeout 120`, instância Free. O plano gratuito adormece após 15 minutos sem acesso e leva cerca de um minuto para acordar: abra o link alguns minutos antes da avaliação.

Link público: ainda depende da conta do grupo no Render. Quando o serviço existir, cole a URL `onrender.com` aqui e no Classroom.

---

# Projeto 3 — Seleção de Variáveis (UFAPE 2026.2)

O módulo de **Seleção de Variáveis Independentes (Feature Selection)** foi acrescentado ao mesmo sistema Flask, preservando integralmente os Projetos 1 e 2. O usuário escolhe o **time** (com foco em **Boston Celtics** e **New Orleans Pelicans**, além dos demais 28 times da NBA), a **variável alvo**, o **modo** (explicativo do mesmo jogo ou preditivo com média móvel dos jogos anteriores), o **tratamento prévio** e as **técnicas**, visualizando tabelas padronizadas (3 casas decimais), gráficos Plotly interativos e interpretação crítica.

## Quem fez o quê

| Pessoa | Entrega |
|---|---|
| Pessoa 1 | Base do Projeto 3 (`core/fs_data.py`, `core/fs_preprocess.py`, `core/fs_formatting.py`, `selection/base.py`, `selection/__init__.py`, `routes/fs_main.py`, `static/css/fs.css`, páginas `/projeto3/` e `/projeto3/metodologia`, registro em `app/__init__.py` e menu em `app/templates/base.html`) |
| Pessoa 2 | Técnicas estatísticas (`selection/pearson.py`, `selection/spearman.py`, `selection/pvalue.py`, `selection/vif.py`), gráficos interativos (`core/fs_charts.py`) e galeria (`scripts/galeria_fs.py`) |
| Pessoa 3 | Técnicas de Machine Learning (`selection/mutual_info.py`, `selection/random_forest.py`, `selection/permutation.py`, `selection/lasso.py`), ranking híbrido (`selection/hybrid.py`), avaliação cronológica e estabilidade (`selection/evaluation.py`) e relatório oficial (`docs/resultados_selecao.md`) |
| Pessoa 4 | Páginas `/projeto3/selecao`, `/projeto3/hibrido`, `/projeto3/qualidade`, `/projeto3/comparacao-times` e `/projeto3/relatorio` (`routes/fs_analysis.py`, `templates/projeto3/*.html` e `partials/`), interpretações (`content/fs_interpretacoes.py`), testes de rota (`tests/test_fs_routes.py`) e esta seção do README |

## Execução local

Usa o mesmo comando único do repositório (sem dependências novas):

```powershell
pip install -r requirements.txt; python main.py
```

Abra `http://127.0.0.1:5000/projeto3/` (ou navegue pelo grupo **(vii) Seleção de Variáveis** na barra lateral).

### Executar cada técnica como módulo independente

```bash
python -m selection.pearson --time "Boston Celtics" --alvo PTS
python -m selection.spearman --time "Boston Celtics" --alvo PTS
python -m selection.pvalue --time "Boston Celtics" --alvo PTS
python -m selection.vif --time "Boston Celtics" --alvo PTS
python -m selection.mutual_info --time "New Orleans Pelicans" --alvo AST
python -m selection.random_forest --time "Boston Celtics" --alvo PTS
python -m selection.permutation --time "Boston Celtics" --alvo PTS
python -m selection.lasso --time "New Orleans Pelicans" --alvo AST
python -m selection.evaluation --out docs/resultados_selecao.md
```

### Testes

```bash
python -m pytest
```

## Publicação

Usa o mesmo serviço e o mesmo `Procfile` (`web: gunicorn main:app --timeout 120`). Após o deploy no Render, acesse `<link público>/projeto3/` (lembrando que o plano gratuito adormece após 15 minutos sem uso).

