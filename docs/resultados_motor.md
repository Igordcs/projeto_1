# Resultados do Motor de Clustering (Pessoa 2)

Saída oficial gerada diretamente pelo motor `core/models.py` e `core/profiling.py` sobre `data/stats_times_regular_final.csv` (`random_state = 42`, padronização `StandardScaler` nas 7 variáveis do estudo, renumeração de `1..K` em ordem decrescente de média de `PTS`).

> **Nota de alinhamento para P3 e P4:** As colunas percentuais (`% do total`, `Diferença (%)`, `% ruído`, `Maior cluster (% dos jogos)` e os valores de `team_distribution`) estão na escala **0–100** (soma `100,00`). Na 6ª linha de `highlight_clusters` (`Características equilibradas`), `Média no cluster` representa a norma Euclidiana do vetor médio em z-score.

---
## 1. Ambos os Times (Boston Celtics + New Orleans Pelicans — 150 jogos) (`n = 150`)

### Comparação por K (`K = 2, 3, 4`)

**K-Means**

| K | Silhouette | Inércia |
| --- | --- | --- |
| 2 | 0,19 | 830,09 |
| 3 | 0,16 | 727,82 |
| 4 | 0,15 | 661,40 |

**Hierarchical Clustering (Ward)**

| K | Silhouette |
| --- | --- |
| 2 | 0,16 |
| 3 | 0,14 |
| 4 | 0,13 |

**Gaussian Mixture Model (GMM)**

| K | Silhouette | BIC |
| --- | --- | --- |
| 2 | 0,16 | 3102,82 |
| 3 | 0,10 | 3201,00 |
| 4 | 0,12 | 3319,60 |

**Spectral Clustering**

| K | Silhouette |
| --- | --- |
| 2 | 0,18 |
| 3 | 0,15 |
| 4 | 0,13 |

### Comparação entre os 5 Algoritmos (`K = 3`)

| Algoritmo | Clusters encontrados | Silhouette | Davies-Bouldin | Calinski-Harabasz | % ruído | Maior cluster (% dos jogos) |
| --- | --- | --- | --- | --- | --- | --- |
| K-Means | 3 | 0,16 | 1,75 | 32,54 | 0,00 | 38,00 |
| Hierarchical Clustering (Ward) | 3 | 0,14 | 1,90 | 28,15 | 0,00 | 36,00 |
| DBSCAN | 2 | 0,15 | 1,03 | 4,71 | 29,33 | 68,67 |
| Gaussian Mixture Model (GMM) | 3 | 0,10 | 2,02 | 20,30 | 0,00 | 49,33 |
| Spectral Clustering | 3 | 0,15 | 1,78 | 30,23 | 0,00 | 40,00 |

### DBSCAN — Parâmetros Sugeridos Automaticamente

- **eps:** `1,70` | **min_samples:** `3` | **Clusters encontrados:** `2` | **Ruído:** `44` (`29,33%`) | **Silhouette (sem ruído):** `0,1532`

### K-Means (`K = 3`) — Perfil Médio dos Clusters (`cluster_profile`)

| Cluster | Jogos | % do total | PTS | REB | AST | STL | BLK | PF | FG3M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cluster 1 | 57 | 38,00 | 125,04 | 45,53 | 28,98 | 7,84 | 6,18 | 18,79 | 16,74 |
| Cluster 2 | 53 | 35,33 | 110,06 | 40,94 | 22,94 | 9,83 | 4,47 | 21,57 | 10,57 |
| Cluster 3 | 40 | 26,67 | 105,78 | 49,98 | 21,40 | 5,70 | 4,47 | 17,65 | 11,65 |

### K-Means (`K = 3`) — 6 Clusters em Destaque (`highlight_clusters`)

| Destaque | Cluster | Variável | Média no cluster | Média geral | Diferença (%) |
| --- | --- | --- | --- | --- | --- |
| Maior pontuação | Cluster 1 | Pontos | 125,04 | 114,61 | 9,10 |
| Maior número de assistências | Cluster 1 | Assistências | 28,98 | 24,83 | 16,74 |
| Maior número de rebotes | Cluster 3 | Rebotes | 49,98 | 45,09 | 10,83 |
| Maior número de cestas de 3 pontos | Cluster 1 | Cestas de 3 pontos convertidas | 16,74 | 13,20 | 26,79 |
| Maior número de faltas | Cluster 2 | Faltas pessoais | 21,57 | 19,47 | 10,78 |
| Características equilibradas | Cluster 2 | Todas | 1,33 | 0,00 | — |

### K-Means (`K = 3`) — Nomeação Automática dos Clusters (`name_clusters`)

- **Cluster 1** (`#0072B2`) — **Jogos com maior produção ofensiva:** Média de 16,74 cestas de 3 pontos convertidas, 28,98 assistências e 125,04 pontos por jogo acima da média geral.
- **Cluster 2** (`#E69F00`) — **Jogos de perfil defensivo:** Média de 9,83 roubos de bola por jogo acima da média geral; 10,57 cestas de 3 pontos convertidas e 40,94 rebotes por jogo abaixo da média geral.
- **Cluster 3** (`#009E73`) — **Jogos de baixa produção ofensiva:** Média de 49,98 rebotes por jogo acima da média geral; 5,70 roubos de bola e 21,40 assistências por jogo abaixo da média geral.

### K-Means (`K = 3`) — Distribuição dos Jogos por Time (`team_distribution`, %)

| TEAM_NAME | Cluster 1 | Cluster 2 | Cluster 3 |
| --- | --- | --- | --- |
| Boston Celtics | 43,24 | 20,27 | 36,49 |
| New Orleans Pelicans | 32,89 | 50,00 | 17,11 |

---
## 2. Boston Celtics (74 jogos) (`n = 74`)

### Comparação por K (`K = 2, 3, 4`)

**K-Means**

| K | Silhouette | Inércia |
| --- | --- | --- |
| 2 | 0,21 | 387,42 |
| 3 | 0,18 | 327,94 |
| 4 | 0,17 | 292,12 |

**Hierarchical Clustering (Ward)**

| K | Silhouette |
| --- | --- |
| 2 | 0,21 |
| 3 | 0,15 |
| 4 | 0,15 |

**Gaussian Mixture Model (GMM)**

| K | Silhouette | BIC |
| --- | --- | --- |
| 2 | 0,18 | 1593,41 |
| 3 | 0,13 | 1525,58 |
| 4 | 0,16 | 1550,38 |

**Spectral Clustering**

| K | Silhouette |
| --- | --- |
| 2 | 0,20 |
| 3 | 0,16 |
| 4 | 0,15 |

### Comparação entre os 5 Algoritmos (`K = 3`)

| Algoritmo | Clusters encontrados | Silhouette | Davies-Bouldin | Calinski-Harabasz | % ruído | Maior cluster (% dos jogos) |
| --- | --- | --- | --- | --- | --- | --- |
| K-Means | 3 | 0,18 | 1,51 | 20,57 | 0,00 | 40,54 |
| Hierarchical Clustering (Ward) | 3 | 0,15 | 1,67 | 17,14 | 0,00 | 54,05 |
| DBSCAN | 2 | 0,15 | 1,27 | 5,34 | 32,43 | 62,16 |
| Gaussian Mixture Model (GMM) | 3 | 0,13 | 1,96 | 16,50 | 0,00 | 47,30 |
| Spectral Clustering | 3 | 0,16 | 1,53 | 19,49 | 0,00 | 43,24 |

### DBSCAN — Parâmetros Sugeridos Automaticamente

- **eps:** `1,90` | **min_samples:** `5` | **Clusters encontrados:** `2` | **Ruído:** `24` (`32,43%`) | **Silhouette (sem ruído):** `0,1485`

### K-Means (`K = 3`) — Perfil Médio dos Clusters (`cluster_profile`)

| Cluster | Jogos | % do total | PTS | REB | AST | STL | BLK | PF | FG3M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cluster 1 | 30 | 40,54 | 125,33 | 45,80 | 28,70 | 7,50 | 6,10 | 18,57 | 18,73 |
| Cluster 2 | 20 | 27,03 | 108,65 | 41,15 | 20,55 | 8,95 | 4,20 | 22,25 | 13,20 |
| Cluster 3 | 24 | 32,43 | 104,67 | 51,67 | 22,29 | 5,17 | 4,46 | 17,29 | 12,54 |

### K-Means (`K = 3`) — 6 Clusters em Destaque (`highlight_clusters`)

| Destaque | Cluster | Variável | Média no cluster | Média geral | Diferença (%) |
| --- | --- | --- | --- | --- | --- |
| Maior pontuação | Cluster 1 | Pontos | 125,33 | 114,12 | 9,82 |
| Maior número de assistências | Cluster 1 | Assistências | 28,70 | 24,42 | 17,53 |
| Maior número de rebotes | Cluster 3 | Rebotes | 51,67 | 46,45 | 11,24 |
| Maior número de cestas de 3 pontos | Cluster 1 | Cestas de 3 pontos convertidas | 18,73 | 15,23 | 23,01 |
| Maior número de faltas | Cluster 2 | Faltas pessoais | 22,25 | 19,15 | 16,20 |
| Características equilibradas | Cluster 1 | Todas | 1,58 | 0,00 | — |

### K-Means (`K = 3`) — Nomeação Automática dos Clusters (`name_clusters`)

- **Cluster 1** (`#0072B2`) — **Jogos com maior produção ofensiva:** Média de 18,73 cestas de 3 pontos convertidas, 125,33 pontos e 28,70 assistências por jogo acima da média geral.
- **Cluster 2** (`#E69F00`) — **Jogos de perfil defensivo:** Média de 8,95 roubos de bola por jogo acima da média geral; 41,15 rebotes e 20,55 assistências por jogo abaixo da média geral.
- **Cluster 3** (`#009E73`) — **Jogos de baixa produção ofensiva:** Média de 51,67 rebotes por jogo acima da média geral; 5,17 roubos de bola e 104,67 pontos por jogo abaixo da média geral.

---
## 3. New Orleans Pelicans (76 jogos) (`n = 76`)

### Comparação por K (`K = 2, 3, 4`)

**K-Means**

| K | Silhouette | Inércia |
| --- | --- | --- |
| 2 | 0,18 | 424,98 |
| 3 | 0,17 | 375,47 |
| 4 | 0,15 | 334,62 |

**Hierarchical Clustering (Ward)**

| K | Silhouette |
| --- | --- |
| 2 | 0,18 |
| 3 | 0,17 |
| 4 | 0,13 |

**Gaussian Mixture Model (GMM)**

| K | Silhouette | BIC |
| --- | --- | --- |
| 2 | 0,19 | 1680,05 |
| 3 | 0,10 | 1609,27 |
| 4 | 0,08 | 1651,97 |

**Spectral Clustering**

| K | Silhouette |
| --- | --- |
| 2 | 0,17 |
| 3 | 0,15 |
| 4 | 0,14 |

### Comparação entre os 5 Algoritmos (`K = 3`)

| Algoritmo | Clusters encontrados | Silhouette | Davies-Bouldin | Calinski-Harabasz | % ruído | Maior cluster (% dos jogos) |
| --- | --- | --- | --- | --- | --- | --- |
| K-Means | 3 | 0,17 | 1,77 | 15,22 | 0,00 | 51,32 |
| Hierarchical Clustering (Ward) | 3 | 0,17 | 1,79 | 13,63 | 0,00 | 60,53 |
| DBSCAN | 2 | 0,17 | 1,03 | 4,72 | 27,63 | 68,42 |
| Gaussian Mixture Model (GMM) | 3 | 0,10 | 2,08 | 13,16 | 0,00 | 38,16 |
| Spectral Clustering | 3 | 0,15 | 1,91 | 13,21 | 0,00 | 43,42 |

### DBSCAN — Parâmetros Sugeridos Automaticamente

- **eps:** `1,90` | **min_samples:** `3` | **Clusters encontrados:** `2` | **Ruído:** `21` (`27,63%`) | **Silhouette (sem ruído):** `0,1665`

### K-Means (`K = 3`) — Perfil Médio dos Clusters (`cluster_profile`)

| Cluster | Jogos | % do total | PTS | REB | AST | STL | BLK | PF | FG3M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cluster 1 | 18 | 23,68 | 125,83 | 48,00 | 29,28 | 9,67 | 7,56 | 18,06 | 13,06 |
| Cluster 2 | 19 | 25,00 | 121,37 | 39,95 | 27,21 | 6,32 | 4,00 | 21,16 | 14,16 |
| Cluster 3 | 39 | 51,32 | 107,05 | 43,69 | 22,38 | 9,59 | 4,67 | 19,90 | 8,95 |

### K-Means (`K = 3`) — 6 Clusters em Destaque (`highlight_clusters`)

| Destaque | Cluster | Variável | Média no cluster | Média geral | Diferença (%) |
| --- | --- | --- | --- | --- | --- |
| Maior pontuação | Cluster 1 | Pontos | 125,83 | 115,08 | 9,35 |
| Maior número de assistências | Cluster 1 | Assistências | 29,28 | 25,22 | 16,07 |
| Maior número de rebotes | Cluster 1 | Rebotes | 48,00 | 43,78 | 9,65 |
| Maior número de cestas de 3 pontos | Cluster 2 | Cestas de 3 pontos convertidas | 14,16 | 11,22 | 26,14 |
| Maior número de faltas | Cluster 2 | Faltas pessoais | 21,16 | 19,78 | 6,99 |
| Características equilibradas | Cluster 3 | Todas | 1,15 | 0,00 | — |

### K-Means (`K = 3`) — Nomeação Automática dos Clusters (`name_clusters`)

- **Cluster 1** (`#0072B2`) — **Jogos com maior produção ofensiva:** Média de 125,83 pontos, 29,28 assistências e 7,56 tocos (bloqueios) por jogo acima da média geral.
- **Cluster 2** (`#E69F00`) — **Jogos com maior produção ofensiva:** Média de 14,16 cestas de 3 pontos convertidas por jogo acima da média geral; 6,32 roubos de bola e 39,95 rebotes por jogo abaixo da média geral.
- **Cluster 3** (`#009E73`) — **Jogos de baixa produção ofensiva:** Média de 107,05 pontos, 8,95 cestas de 3 pontos convertidas e 22,38 assistências por jogo abaixo da média geral.

---
## 4. 30 Times da NBA — Visão por Time (30 perfis médios) (`n = 30`)

### Comparação por K (`K = 2, 3, 4`)

**K-Means**

| K | Silhouette | Inércia |
| --- | --- | --- |
| 2 | 0,17 | 165,54 |
| 3 | 0,17 | 133,70 |
| 4 | 0,16 | 115,58 |

**Hierarchical Clustering (Ward)**

| K | Silhouette |
| --- | --- |
| 2 | 0,16 |
| 3 | 0,18 |
| 4 | 0,16 |

**Gaussian Mixture Model (GMM)**

| K | Silhouette | BIC |
| --- | --- | --- |
| 2 | 0,16 | 664,60 |
| 3 | 0,14 | 684,00 |
| 4 | 0,13 | 689,42 |

**Spectral Clustering**

| K | Silhouette |
| --- | --- |
| 2 | 0,17 |
| 3 | 0,17 |
| 4 | 0,17 |

### Comparação entre os 5 Algoritmos (`K = 3`)

| Algoritmo | Clusters encontrados | Silhouette | Davies-Bouldin | Calinski-Harabasz | % ruído | Maior cluster (% dos jogos) |
| --- | --- | --- | --- | --- | --- | --- |
| K-Means | 3 | 0,17 | 1,54 | 7,70 | 0,00 | 33,33 |
| Hierarchical Clustering (Ward) | 3 | 0,18 | 1,59 | 6,83 | 0,00 | 43,33 |
| DBSCAN | 2 | 0,23 | 1,43 | 7,79 | 36,67 | 33,33 |
| Gaussian Mixture Model (GMM) | 3 | 0,14 | 1,69 | 6,23 | 0,00 | 50,00 |
| Spectral Clustering | 3 | 0,17 | 1,56 | 7,61 | 0,00 | 36,67 |

### DBSCAN — Parâmetros Sugeridos Automaticamente

- **eps:** `2,40` | **min_samples:** `8` | **Clusters encontrados:** `2` | **Ruído:** `11` (`36,67%`) | **Silhouette (sem ruído):** `0,2295`

### K-Means (`K = 3`) — Perfil Médio dos Clusters (`cluster_profile`)

| Cluster | Times | % do total | PTS | REB | AST | STL | BLK | PF | FG3M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cluster 1 | 10 | 33,33 | 117,59 | 44,41 | 28,51 | 8,37 | 4,43 | 19,74 | 14,43 |
| Cluster 2 | 10 | 33,33 | 116,24 | 45,38 | 25,66 | 8,58 | 5,56 | 19,74 | 12,70 |
| Cluster 3 | 10 | 33,33 | 112,53 | 41,66 | 25,84 | 8,29 | 4,58 | 20,37 | 12,72 |

### K-Means (`K = 3`) — 6 Clusters em Destaque (`highlight_clusters`)

| Destaque | Cluster | Variável | Média no cluster | Média geral | Diferença (%) |
| --- | --- | --- | --- | --- | --- |
| Maior pontuação | Cluster 1 | Pontos | 117,59 | 115,45 | 1,85 |
| Maior número de assistências | Cluster 1 | Assistências | 28,51 | 26,67 | 6,90 |
| Maior número de rebotes | Cluster 2 | Rebotes | 45,38 | 43,82 | 3,58 |
| Maior número de cestas de 3 pontos | Cluster 1 | Cestas de 3 pontos convertidas | 14,43 | 13,28 | 8,62 |
| Maior número de faltas | Cluster 3 | Faltas pessoais | 20,37 | 19,95 | 2,10 |
| Características equilibradas | Cluster 2 | Todas | 1,52 | 0,00 | — |

### K-Means (`K = 3`) — Nomeação Automática dos Clusters (`name_clusters`)

- **Cluster 1** (`#0072B2`) — **Times com maior produção ofensiva:** Média de 28,51 assistências, 14,43 cestas de 3 pontos convertidas e 117,59 pontos por jogo acima da média geral.
- **Cluster 2** (`#E69F00`) — **Times dominantes nos rebotes:** Média de 5,56 tocos (bloqueios) e 45,38 rebotes por jogo acima da média geral; 25,66 assistências por jogo abaixo da média geral.
- **Cluster 3** (`#009E73`) — **Times de baixa produção ofensiva:** Média de 41,66 rebotes, 112,53 pontos e 25,84 assistências por jogo abaixo da média geral.

---
## 5. Todos os Jogos da NBA — Visão por Jogo (2.238 jogos) (`n = 2238`)

### Comparação por K (`K = 2, 3, 4`)

**K-Means**

| K | Silhouette | Inércia |
| --- | --- | --- |
| 2 | 0,18 | 12640,23 |
| 3 | 0,13 | 11486,18 |
| 4 | 0,12 | 10650,70 |

**Hierarchical Clustering (Ward)**

| K | Silhouette |
| --- | --- |
| 2 | 0,12 |
| 3 | 0,09 |
| 4 | 0,06 |

**Gaussian Mixture Model (GMM)**

| K | Silhouette | BIC |
| --- | --- | --- |
| 2 | 0,17 | 42586,83 |
| 3 | 0,11 | 42720,89 |
| 4 | 0,11 | 42945,60 |

**Spectral Clustering**

| K | Silhouette |
| --- | --- |
| 2 | 0,17 |
| 3 | 0,13 |
| 4 | 0,11 |

### Comparação entre os 5 Algoritmos (`K = 3`)

| Algoritmo | Clusters encontrados | Silhouette | Davies-Bouldin | Calinski-Harabasz | % ruído | Maior cluster (% dos jogos) |
| --- | --- | --- | --- | --- | --- | --- |
| K-Means | 3 | 0,13 | 2,07 | 406,67 | 0,00 | 35,12 |
| Hierarchical Clustering (Ward) | 3 | 0,09 | 2,48 | 286,86 | 0,00 | 34,99 |
| DBSCAN | 2 | 0,21 | 0,92 | 10,63 | 12,82 | 86,95 |
| Gaussian Mixture Model (GMM) | 3 | 0,11 | 2,25 | 345,66 | 0,00 | 39,86 |
| Spectral Clustering | 3 | 0,13 | 2,07 | 388,07 | 0,00 | 36,68 |

### DBSCAN — Parâmetros Sugeridos Automaticamente

- **eps:** `1,40` | **min_samples:** `6` | **Clusters encontrados:** `2` | **Ruído:** `287` (`12,82%`) | **Silhouette (sem ruído):** `0,2068`

### K-Means (`K = 3`) — Perfil Médio dos Clusters (`cluster_profile`)

| Cluster | Jogos | % do total | PTS | REB | AST | STL | BLK | PF | FG3M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cluster 1 | 786 | 35,12 | 127,20 | 44,05 | 31,44 | 9,27 | 4,77 | 20,36 | 16,26 |
| Cluster 2 | 679 | 30,34 | 111,62 | 48,31 | 24,26 | 7,59 | 6,68 | 19,85 | 11,42 |
| Cluster 3 | 773 | 34,54 | 106,88 | 39,63 | 23,93 | 8,26 | 3,34 | 19,61 | 11,90 |

### K-Means (`K = 3`) — 6 Clusters em Destaque (`highlight_clusters`)

| Destaque | Cluster | Variável | Média no cluster | Média geral | Diferença (%) |
| --- | --- | --- | --- | --- | --- |
| Maior pontuação | Cluster 1 | Pontos | 127,20 | 115,45 | 10,17 |
| Maior número de assistências | Cluster 1 | Assistências | 31,44 | 26,67 | 17,90 |
| Maior número de rebotes | Cluster 2 | Rebotes | 48,31 | 43,81 | 10,26 |
| Maior número de cestas de 3 pontos | Cluster 1 | Cestas de 3 pontos convertidas | 16,26 | 13,28 | 22,39 |
| Maior número de faltas | Cluster 1 | Faltas pessoais | 20,36 | 19,95 | 2,07 |
| Características equilibradas | Cluster 2 | Todas | 1,26 | 0,00 | — |

### K-Means (`K = 3`) — Nomeação Automática dos Clusters (`name_clusters`)

- **Cluster 1** (`#0072B2`) — **Jogos com maior produção ofensiva:** Média de 127,20 pontos, 31,44 assistências e 16,26 cestas de 3 pontos convertidas por jogo acima da média geral.
- **Cluster 2** (`#E69F00`) — **Jogos dominantes nos rebotes:** Média de 6,68 tocos (bloqueios) e 48,31 rebotes por jogo acima da média geral; 11,42 cestas de 3 pontos convertidas por jogo abaixo da média geral.
- **Cluster 3** (`#009E73`) — **Jogos de baixa produção ofensiva:** Média de 106,88 pontos, 39,63 rebotes e 3,34 tocos (bloqueios) por jogo abaixo da média geral.

