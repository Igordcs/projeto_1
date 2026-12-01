"""Justificativas dos hiperparâmetros dos 5 algoritmos e do pré-processamento (Pessoa 2)."""

from __future__ import annotations

HYPERPARAMS: dict[str, list[dict[str, str]]] = {
    "kmeans": [
        {
            "Parâmetro": "n_clusters",
            "Valor": "Escolhido pelo usuário (2 a 6; padrão = 3)",
            "Justificativa": (
                "Permite explorar diferentes granularidades de agrupamento (com comparação "
                "obrigatória de K = 2, 3 e 4). A escolha recomendada é fundamentada em "
                "conjunto pelo método do cotovelo (inércia) e pelo índice Silhouette."
            ),
        },
        {
            "Parâmetro": "init",
            "Valor": '"k-means++"',
            "Justificativa": (
                "Seleciona os centroides iniciais com probabilidade proporcional ao quadrado "
                "da distância até os centroides já escolhidos, espalhando-os pelo espaço "
                "padronizado e acelerando a convergência com soluções mais estáveis."
            ),
        },
        {
            "Parâmetro": "n_init",
            "Valor": "10 (explícito)",
            "Justificativa": (
                "O K-Means converge para mínimos locais sensíveis à inicialização; no "
                "scikit-learn atual o padrão 'auto' executa apenas 1 inicialização com "
                "k-means++. Fixar 10 execuções e reter a de menor inércia reduz o risco "
                "de um agrupamento subótimo."
            ),
        },
        {
            "Parâmetro": "max_iter",
            "Valor": "300",
            "Justificativa": (
                "Define um teto folgado de iterações por inicialização para garantir "
                "convergência plena mesmo nos 2.238 jogos da liga completa, sem impacto "
                "relevante no tempo de resposta."
            ),
        },
        {
            "Parâmetro": "random_state",
            "Valor": "42",
            "Justificativa": (
                "Fixa a semente pseudoaleatória da inicialização k-means++, assegurando "
                "reprodutibilidade exata dos rótulos, centroides e métricas em todas as "
                "execuções e páginas do sistema."
            ),
        },
    ],
    "hierarchical": [
        {
            "Parâmetro": "n_clusters",
            "Valor": "Escolhido pelo usuário (2 a 6; padrão = 3)",
            "Justificativa": (
                "Define a altura de corte do dendrograma para formar exatamente K grupos, "
                "viabilizando a comparação direta com K-Means, GMM e Spectral Clustering "
                "nos mesmos valores de K (especialmente K = 2, 3 e 4)."
            ),
        },
        {
            "Parâmetro": "linkage",
            "Valor": '"ward"',
            "Justificativa": (
                "A ligação de Ward une a cada passo o par de clusters que minimiza o "
                "aumento da soma dos quadrados intracluster (variância interna). Isso gera "
                "grupos compactos e diretamente comparáveis ao critério objetivo do K-Means."
            ),
        },
        {
            "Parâmetro": "metric",
            "Valor": '"euclidean"',
            "Justificativa": (
                "O método de Ward é definido exclusivamente sobre a distância Euclidiana "
                "no espaço padronizado (z-score), coerente com a métrica adotada nas "
                "demais técnicas e no cálculo de Silhouette."
            ),
        },
    ],
    "dbscan": [
        {
            "Parâmetro": "eps",
            "Valor": "Sugerido automaticamente (ou 0,3 a 4,0 pelo usuário, passo 0,1)",
            "Justificativa": (
                "Controla o raio de vizinhança no espaço z-score. Na sugestão automática, "
                "varre-se a faixa da curva k-distância (passo 0,1 + ponto de joelho) "
                "priorizando o maior Silhouette entre soluções com ≥ 2 clusters e ≤ 30% "
                "de ruído (com fallback para o menor ruído com ≥ 2 clusters ou o joelho)."
            ),
        },
        {
            "Parâmetro": "min_samples",
            "Valor": "Sugerido automaticamente (ou 2 a 20 pelo usuário)",
            "Justificativa": (
                "Define o mínimo de observações dentro do raio eps (incluindo o próprio "
                "ponto) para formar um ponto central. A busca automática avalia valores de "
                "3 a 15 ajustados ao tamanho da amostra, equilibrando sensibilidade a "
                "anomalias e formação de clusters densos."
            ),
        },
        {
            "Parâmetro": "metric",
            "Valor": '"euclidean"',
            "Justificativa": (
                "Mantém a mesma noção geométrica de distância no espaço padronizado "
                "utilizada no K-Means, Ward e na curva k-distância, garantindo "
                "comparabilidade entre algoritmos."
            ),
        },
    ],
    "gmm": [
        {
            "Parâmetro": "n_components",
            "Valor": "Escolhido pelo usuário (2 a 6; padrão = 3)",
            "Justificativa": (
                "Define o número de distribuições gaussianas da mistura (K). Cada jogo ou "
                "time é atribuído ao componente de maior probabilidade posterior, sendo a "
                "adequação de K avaliada conjuntamente por Silhouette e pelo critério BIC."
            ),
        },
        {
            "Parâmetro": "covariance_type",
            "Valor": '"full" se n/K ≥ 30; senão "diag"',
            "Justificativa": (
                "Com 7 variáveis, uma matriz de covariância completa por componente exige "
                "28 parâmetros livres (7×8/2), levando a sobreajuste em amostras pequenas "
                "(como os 30 times da Parte 3). A regra condicional usa 'full' quando há "
                "observações suficientes por componente (ex.: 2.238 jogos ou K ≤ 5 em 150 "
                "jogos) e 'diag' caso contrário."
            ),
        },
        {
            "Parâmetro": "n_init",
            "Valor": "5",
            "Justificativa": (
                "O algoritmo EM (Expectation-Maximization) também pode estacionar em "
                "máximos locais da verossimilhança. Executar 5 inicializações independentes "
                "e manter a de maior log-verossimilhança melhora a estabilidade dos ajustes."
            ),
        },
        {
            "Parâmetro": "random_state",
            "Valor": "42",
            "Justificativa": (
                "Garante inicializações determinísticas do EM e reprodutibilidade integral "
                "das probabilidades posteriores, rótulos, AIC, BIC e Silhouette."
            ),
        },
    ],
    "spectral": [
        {
            "Parâmetro": "n_clusters",
            "Valor": "Escolhido pelo usuário (2 a 6; padrão = 3)",
            "Justificativa": (
                "Determina o número de autovetores do Laplaciano normalizado e de "
                "clusters finais extraídos no espaço espectral, mantendo comparação direta "
                "com os demais métodos particionais."
            ),
        },
        {
            "Parâmetro": "affinity",
            "Valor": '"nearest_neighbors"',
            "Justificativa": (
                "Constrói o grafo de similaridade por vizinhos mais próximos, mais "
                "robusto a diferenças locais de densidade em 7 dimensões do que um núcleo "
                "RBF global com largura fixa."
            ),
        },
        {
            "Parâmetro": "n_neighbors",
            "Valor": "min(10, n − 1) (aumentado automaticamente se desconexo)",
            "Justificativa": (
                "Dez vizinhos formam um grafo esparso que preserva a estrutura local sem "
                "diluir fronteiras. Caso o grafo resultante apresente mais de um "
                "componente conexo, n_neighbors é incrementado automaticamente até "
                "garantir conectividade completa e evitar alertas de degeneração espectral."
            ),
        },
        {
            "Parâmetro": "assign_labels",
            "Valor": '"kmeans"',
            "Justificativa": (
                "Aplica o K-Means sobre o embedding espectral de baixa dimensão para "
                "obter a partição final de forma estável e coerente com a literatura padrão."
            ),
        },
        {
            "Parâmetro": "random_state",
            "Valor": "42",
            "Justificativa": (
                "Fixa a aleatoriedade interna da decomposição espectral e da etapa final "
                "de atribuição de rótulos, assegurando reprodutibilidade determinística."
            ),
        },
    ],
}

PREPROCESSING_TEXT: str = (
    "<p>O agrupamento utiliza as <strong>7 estatísticas coletivas definidas no estudo</strong> "
    "(Pontos, Rebotes, Assistências, Roubos de bola, Tocos, Faltas pessoais e Cestas de 3 pontos "
    "convertidas, todas por jogo), que resumem simultaneamente volume ofensivo, criação de jogadas, "
    "controle de tabela, pressão defensiva e disciplina de faltas sem introduzir vazamento de "
    "resultado (como vitórias acumuladas ou placar do adversário).</p>"
    "<p>Antes de qualquer algoritmo, as 7 variáveis passam por <strong>padronização z-score "
    "(<code>StandardScaler</code>)</strong>, transformando cada coluna para média 0 e desvio-padrão 1. "
    "Essa etapa é indispensável porque as escalas originais são fortemente heterogêneas — na temporada "
    "regular 2025–26, Pontos apresenta média de 115,45 e desvio-padrão de 12,77 por jogo, enquanto "
    "Tocos tem média de 4,85 e desvio-padrão de 2,47. Sem padronização, variáveis de maior magnitude "
    "dominariam a <strong>distância Euclidiana</strong> e anulariam a contribuição das estatísticas "
    "defensivas de baixa contagem.</p>"
    "<p>Os valores são mantidos em <strong>totais brutos por jogo</strong> (sem normalização por 48 "
    "minutos), preservando os jogos com prorrogação (<code>MIN &gt; 240</code>, presentes em 102 das "
    "2.238 partidas da liga) — decisão assumida explicitamente e considerada como limitação nas "
    "interpretações dos clusters de maior pontuação e volume. Após a execução de cada técnica, os "
    "clusters válidos são renumerados de 1 a K em ordem decrescente da média de Pontos para facilitar "
    "a leitura comparativa entre algoritmos.</p>"
)
