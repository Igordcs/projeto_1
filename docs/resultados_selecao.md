# Resultados da Seleção de Variáveis (Pessoa 3)

Saída oficial gerada diretamente por `python -m selection.evaluation` sobre `data/stats_times_regular_final.csv` (`random_state = 42`, validação estritamente cronológica com `TimeSeriesSplit(n_splits=5)`, tratamento ativado, janela = 5 no modo preditivo).

> **Métodos no ranking híbrido padrão (`DEFAULT_HYBRID`):** `pearson, random_forest, permutation, lasso`.

---
## 1. Boston Celtics — Alvo `PTS` (Pontos) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `74` | **Candidatas:** `20` → `14` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| FGM | Vazamento de dados (data leakage) | PTS = 2·FGM + FG3M + FTM (FGM é parcela da pontuação) | \|r\| com o alvo = 0,868 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| FG3M | Vazamento de dados (data leakage) | PTS = 2·FGM + FG3M + FTM (FG3M é parcela da pontuação) | \|r\| com o alvo = 0,693 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| FTM | Vazamento de dados (data leakage) | PTS = 2·FGM + FG3M + FTM (FTM é parcela da pontuação) | \|r\| com o alvo = 0,258 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 98,6% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FG_PCT` (0,856) · 2. `FG3_PCT` (0,709) · 3. `AST` (0,652) · 4. `BLK` (0,291) · 5. `TOV` (-0,278) |
| Spearman | ρ de Spearman | 1. `FG_PCT` (0,811) · 2. `FG3_PCT` (0,677) · 3. `AST` (0,629) · 4. `BLK` (0,295) · 5. `TOV` (-0,241) |
| p-valor | β padronizado | 1. `FG_PCT` (10,125) · 2. `FTA` (4,932) · 3. `FGA` (6,094) · 4. `FG3A` (2,322) · 5. `FG3_PCT` (2,803) |
| VIF | VIF inicial | 1. `FG_PCT` (2,825) · 2. `FG3_PCT` (2,620) · 3. `AST` (2,786) · 4. `BLK` (1,284) · 5. `TOV` (2,236) |
| MI | Informação Mútua (nats) | 1. `FG_PCT` (0,620) · 2. `FG3_PCT` (0,333) · 3. `AST` (0,208) · 4. `BLK` (0,197) · 5. `FT_PCT` (0,117) |
| RF | Importância (MDI) | 1. `FG_PCT` (0,493) · 2. `FG3_PCT` (0,186) · 3. `AST` (0,134) · 4. `FG3A` (0,033) · 5. `FTA` (0,030) |
| Permutation | Queda média no R² | 1. `FG_PCT` (0,319) · 2. `AST` (0,152) · 3. `FG3_PCT` (0,112) · 4. `FT_PCT` (0,025) · 5. `FG3A` (0,014) |
| LASSO | Coeficiente padronizado | 1. `FG_PCT` (10,015) · 2. `FGA` (5,844) · 3. `FTA` (4,831) · 4. `FG3_PCT` (2,769) · 5. `FG3A` (2,288) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG_PCT | Aproveitamento nos arremessos de quadra | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | FG3_PCT | Aproveitamento nos arremessos de 3 | 2 | 2 | 3 | 4 | 2,750 | 3 | 4 | 4 | Alta |
| 3 | AST | Assistências | 3 | 3 | 2 | 9 | 4,250 | 3 | 3 | 4 | Alta |
| 4 | FTA | Lances livres tentados | 6 | 5 | 7 | 3 | 5,250 | 1 | 2 | 4 | Média |
| 5 | FG3A | Arremessos de 3 tentados | 8 | 4 | 5 | 5 | 5,500 | 0 | 3 | 4 | Alta |
| 6 | FGA | Arremessos de quadra tentados | 10 | 9 | 6 | 2 | 6,750 | 1 | 1 | 4 | Baixa |
| 7 | FT_PCT | Aproveitamento nos lances livres | 13 | 6 | 4 | 6 | 7,250 | 0 | 1 | 3 | Baixa |
| 8 | BLK | Tocos | 4 | 7 | 10 | 12 | 8,250 | 0 | 1 | 3 | Baixa |
| 9 | TOV | Erros (turnovers) | 5 | 10 | 8 | 14 | 9,250 | 0 | 1 | 3 | Baixa |
| 10 | PF | Faltas pessoais | 11 | 11 | 9 | 8 | 9,750 | 0 | 0 | 2 | Baixa |
| 11 | STL | Roubos de bola | 7 | 8 | 14 | 13 | 10,500 | 0 | 0 | 2 | Baixa |
| 12 | REB | Rebotes | 12 | 12 | 11 | 7 | 10,500 | 0 | 0 | 1 | Baixa |
| 13 | REST_DAYS | Dias de descanso | 9 | 14 | 12 | 11 | 11,500 | 0 | 0 | 1 | Baixa |
| 14 | HOME | Jogo em casa | 14 | 13 | 13 | 10 | 12,500 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,771 | 0,651 | 5,988 | 0,120 |
| Top 3 | 3 | Random Forest | 0,793 | 0,545 | 6,945 | 0,248 |
| Top 5 | 5 | Regressão Linear | 0,875 | 0,814 | 4,216 | 0,060 |
| Top 5 | 5 | Random Forest | 0,829 | 0,574 | 6,748 | 0,255 |
| Top 10 | 10 | Regressão Linear | 0,995 | 0,981 | 1,279 | 0,014 |
| Top 10 | 10 | Random Forest | 0,859 | 0,571 | 6,799 | 0,288 |
| Todas as candidatas | 14 | Regressão Linear | 0,996 | 0,421 | 4,606 | 0,575 |
| Todas as candidatas | 14 | Random Forest | 0,859 | 0,543 | 6,958 | 0,316 |

---
## 2. Boston Celtics — Alvo `PTS` (Pontos) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `69` | **Candidatas:** `21` → `17` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| MIN_M5 | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN_M5 = 240 em 92,8% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,962 | Removida; mantida FTA_M5, que tem maior \|r\| com o alvo (0,212 contra 0,168). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `AST_M5` (-0,214) · 2. `FTA_M5` (0,212) · 3. `FG3A_M5` (-0,170) · 4. `FGA_M5` (-0,168) · 5. `REST_DAYS` (0,166) |
| Spearman | ρ de Spearman | 1. `FTA_M5` (0,228) · 2. `FG3A_M5` (-0,209) · 3. `FGA_M5` (-0,186) · 4. `REST_DAYS` (0,169) · 5. `AST_M5` (-0,168) |
| p-valor | β padronizado | 1. `FG3M_M5` (-46,595) · 2. `REST_DAYS` (3,049) · 3. `AST_M5` (-3,419) · 4. `FG3_PCT_M5` (34,982) · 5. `FG3A_M5` (27,740) |
| VIF | VIF inicial | 1. `AST_M5` (1,879) · 2. `FTA_M5` (164,904) · 3. `FG3A_M5` (147,012) · 4. `FGA_M5` (240,563) · 5. `REST_DAYS` (1,323) |
| MI | Informação Mútua (nats) | 1. `FG_PCT_M5` (0,081) · 2. `FG3_PCT_M5` (0,063) · 3. `FG3A_M5` (0,053) · 4. `STL_M5` (0,053) · 5. `FTA_M5` (0,042) |
| RF | Importância (MDI) | 1. `FTA_M5` (0,114) · 2. `AST_M5` (0,098) · 3. `FG3A_M5` (0,089) · 4. `PTS_M5` (0,077) · 5. `FG_PCT_M5` (0,069) |
| Permutation | Queda média no R² | 1. `FGA_M5` (0,024) · 2. `PTS_M5` (0,011) · 3. `FG3_PCT_M5` (0,011) · 4. `REB_M5` (0,001) · 5. `REST_DAYS` (-0,001) |
| LASSO | Coeficiente padronizado | 1. `AST_M5` (0,000) · 2. `FTA_M5` (0,000) · 3. `REST_DAYS` (0,000) · 4. `FG3A_M5` (0,000) · 5. `FG_PCT_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 1 | 2 | 15 | 1 | 4,750 | 3 | 3 | 3 | Alta |
| 2 | FTA_M5 | Lances livres tentados (média dos 5 jogos anteriores) | 2 | 1 | 16 | 2 | 5,250 | 3 | 3 | 3 | Alta |
| 3 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 4 | 8 | 1 | 9 | 5,500 | 1 | 2 | 4 | Média |
| 4 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 8 | 5 | 6 | 5 | 6,000 | 0 | 2 | 4 | Média |
| 5 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 9 | 6 | 4 | 7 | 6,500 | 0 | 1 | 4 | Baixa |
| 6 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 3 | 3 | 17 | 4 | 6,750 | 2 | 3 | 3 | Alta |
| 7 | REST_DAYS | Dias de descanso | 5 | 16 | 5 | 3 | 7,250 | 1 | 3 | 3 | Alta |
| 8 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 12 | 4 | 2 | 15 | 8,250 | 1 | 2 | 2 | Média |
| 9 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 7 | 12 | 13 | 6 | 9,500 | 0 | 0 | 2 | Baixa |
| 10 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 11 | 7 | 8 | 12 | 9,500 | 0 | 0 | 2 | Baixa |
| 11 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 14 | 9 | 3 | 16 | 10,500 | 1 | 1 | 2 | Baixa |
| 12 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 17 | 10 | 7 | 10 | 11,000 | 0 | 0 | 3 | Baixa |
| 13 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 6 | 13 | 14 | 13 | 11,500 | 0 | 0 | 1 | Baixa |
| 14 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 10 | 11 | 12 | 14 | 11,750 | 0 | 0 | 1 | Baixa |
| 15 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 16 | 14 | 11 | 8 | 12,250 | 0 | 0 | 1 | Baixa |
| 16 | HOME | Jogo em casa | 15 | 17 | 9 | 11 | 13,000 | 0 | 0 | 1 | Baixa |
| 17 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 13 | 15 | 10 | 17 | 13,750 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,111 | -0,381 | 11,645 | 0,492 |
| Top 3 | 3 | Random Forest | 0,326 | -0,272 | 10,825 | 0,599 |
| Top 5 | 5 | Regressão Linear | 0,147 | -0,688 | 12,531 | 0,834 |
| Top 5 | 5 | Random Forest | 0,391 | -0,255 | 10,943 | 0,646 |
| Top 10 | 10 | Regressão Linear | 0,398 | -2,522 | 16,329 | 2,920 |
| Top 10 | 10 | Random Forest | 0,550 | -0,450 | 11,541 | 1,001 |
| Todas as candidatas | 17 | Regressão Linear | 0,551 | -58,431 | 62,179 | 58,981 |
| Todas as candidatas | 17 | Random Forest | 0,589 | -0,465 | 11,597 | 1,053 |

---
## 3. Boston Celtics — Alvo `AST` (Assistências) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `74` | **Candidatas:** `20` → `16` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 98,6% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,957 | Removida; mantida FTA, que tem maior \|r\| com o alvo (0,206 contra 0,184). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FGM` (0,684) · 2. `PTS` (0,652) · 3. `FG3M` (0,637) · 4. `FG3_PCT` (0,617) · 5. `FG_PCT` (0,579) |
| Spearman | ρ de Spearman | 1. `FG3M` (0,652) · 2. `FGM` (0,637) · 3. `PTS` (0,629) · 4. `FG3_PCT` (0,620) · 5. `FG_PCT` (0,547) |
| p-valor | β padronizado | 1. `FG3_PCT` (6,768) · 2. `FG3A` (3,811) · 3. `FG3M` (-7,589) · 4. `FTA` (-4,225) · 5. `REB` (0,525) |
| VIF | VIF inicial | 1. `FG3_PCT` (71,328) · 2. `FG_PCT` (228,708) · 3. `TOV` (2,382) · 4. `FGA` (84,895) · 5. `BLK` (1,342) |
| MI | Informação Mútua (nats) | 1. `FGM` (0,297) · 2. `FG3_PCT` (0,232) · 3. `FG3M` (0,206) · 4. `PTS` (0,195) · 5. `FG_PCT` (0,062) |
| RF | Importância (MDI) | 1. `FGM` (0,185) · 2. `PTS` (0,183) · 3. `FG3_PCT` (0,167) · 4. `FG3M` (0,137) · 5. `FG_PCT` (0,085) |
| Permutation | Queda média no R² | 1. `PTS` (0,179) · 2. `FG3_PCT` (0,115) · 3. `FGM` (0,090) · 4. `FG3M` (0,040) · 5. `FGA` (0,028) |
| LASSO | Coeficiente padronizado | 1. `FGM` (1,716) · 2. `FG3M` (1,005) · 3. `FG3_PCT` (0,372) · 4. `FTA` (0,000) · 5. `PF` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FGM | Arremessos de quadra convertidos | 1 | 1 | 3 | 1 | 1,500 | 4 | 4 | 4 | Alta |
| 2 | FG3_PCT | Aproveitamento nos arremessos de 3 | 4 | 3 | 2 | 3 | 3,000 | 3 | 4 | 4 | Alta |
| 3 | FG3M | Cestas de 3 convertidas | 3 | 4 | 4 | 2 | 3,250 | 2 | 4 | 4 | Alta |
| 4 | PTS | Pontos | 2 | 2 | 1 | 15 | 5,000 | 3 | 3 | 3 | Alta |
| 5 | TOV | Erros (turnovers) | 6 | 8 | 6 | 7 | 6,750 | 0 | 0 | 4 | Baixa |
| 6 | FTA | Lances livres tentados | 10 | 6 | 8 | 4 | 7,000 | 0 | 1 | 4 | Baixa |
| 7 | FG_PCT | Aproveitamento nos arremessos de quadra | 5 | 5 | 7 | 12 | 7,250 | 0 | 2 | 3 | Média |
| 8 | FGA | Arremessos de quadra tentados | 7 | 7 | 5 | 16 | 8,750 | 0 | 1 | 3 | Baixa |
| 9 | FG3A | Arremessos de 3 tentados | 9 | 9 | 9 | 10 | 9,250 | 0 | 0 | 4 | Baixa |
| 10 | FT_PCT | Aproveitamento nos lances livres | 15 | 10 | 10 | 8 | 10,750 | 0 | 0 | 3 | Baixa |
| 11 | PF | Faltas pessoais | 11 | 12 | 16 | 5 | 11,000 | 0 | 1 | 1 | Baixa |
| 12 | REB | Rebotes | 13 | 11 | 15 | 6 | 11,250 | 0 | 0 | 1 | Baixa |
| 13 | BLK | Tocos | 8 | 14 | 13 | 11 | 11,500 | 0 | 0 | 1 | Baixa |
| 14 | STL | Roubos de bola | 12 | 13 | 11 | 14 | 12,500 | 0 | 0 | 0 | Baixa |
| 15 | REST_DAYS | Dias de descanso | 14 | 16 | 12 | 9 | 12,750 | 0 | 0 | 1 | Baixa |
| 16 | HOME | Jogo em casa | 16 | 15 | 14 | 13 | 14,500 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,653 | 0,429 | 3,025 | 0,224 |
| Top 3 | 3 | Random Forest | 0,693 | 0,389 | 3,133 | 0,304 |
| Top 5 | 5 | Regressão Linear | 0,690 | 0,395 | 2,991 | 0,295 |
| Top 5 | 5 | Random Forest | 0,766 | 0,409 | 3,076 | 0,357 |
| Top 10 | 10 | Regressão Linear | 0,723 | 0,378 | 2,991 | 0,344 |
| Top 10 | 10 | Random Forest | 0,808 | 0,385 | 3,212 | 0,423 |
| Todas as candidatas | 16 | Regressão Linear | 0,809 | -0,226 | 4,165 | 1,034 |
| Todas as candidatas | 16 | Random Forest | 0,818 | 0,347 | 3,323 | 0,470 |

---
## 4. Boston Celtics — Alvo `AST` (Assistências) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `69` | **Candidatas:** `21` → `17` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| MIN_M5 | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN_M5 = 240 em 92,8% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,962 | Removida; mantida FTA_M5, que tem maior \|r\| com o alvo (0,029 contra 0,003). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FG3M_M5` (-0,250) · 2. `FG3_PCT_M5` (-0,214) · 3. `PTS_M5` (-0,202) · 4. `REB_M5` (0,178) · 5. `FG_PCT_M5` (-0,177) |
| Spearman | ρ de Spearman | 1. `FG3M_M5` (-0,218) · 2. `REB_M5` (0,205) · 3. `PTS_M5` (-0,201) · 4. `FG3_PCT_M5` (-0,195) · 5. `FGM_M5` (-0,193) |
| p-valor | β padronizado | 1. `FG_PCT_M5` (-28,442) · 2. `FGA_M5` (-18,417) · 3. `FG3M_M5` (-14,304) · 4. `FGM_M5` (28,487) · 5. `FG3_PCT_M5` (11,291) |
| VIF | VIF inicial | 1. `FG3_PCT_M5` (219,225) · 2. `REB_M5` (6,596) · 3. `FG_PCT_M5` (550,097) · 4. `BLK_M5` (4,846) · 5. `FT_PCT_M5` (16,797) |
| MI | Informação Mútua (nats) | 1. `FG3M_M5` (0,174) · 2. `FGA_M5` (0,090) · 3. `FTA_M5` (0,048) · 4. `FT_PCT_M5` (0,040) · 5. `FGM_M5` (0,027) |
| RF | Importância (MDI) | 1. `PTS_M5` (0,124) · 2. `FT_PCT_M5` (0,118) · 3. `FG3_PCT_M5` (0,073) · 4. `PF_M5` (0,070) · 5. `BLK_M5` (0,069) |
| Permutation | Queda média no R² | 1. `PTS_M5` (0,023) · 2. `BLK_M5` (0,007) · 3. `FT_PCT_M5` (0,003) · 4. `PF_M5` (0,002) · 5. `AST_M5` (0,001) |
| LASSO | Coeficiente padronizado | 1. `FG3M_M5` (-0,403) · 2. `BLK_M5` (0,056) · 3. `FG3_PCT_M5` (0,000) · 4. `REB_M5` (0,000) · 5. `FGM_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 2 | 3 | 8 | 3 | 4,000 | 3 | 3 | 4 | Alta |
| 2 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 7 | 5 | 2 | 2 | 4,000 | 2 | 3 | 4 | Alta |
| 3 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 3 | 1 | 1 | 15 | 5,000 | 3 | 3 | 3 | Alta |
| 4 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 8 | 2 | 3 | 8 | 5,250 | 2 | 2 | 4 | Média |
| 5 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 1 | 9 | 16 | 1 | 6,750 | 2 | 2 | 3 | Média |
| 6 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 4 | 12 | 9 | 4 | 7,250 | 0 | 2 | 3 | Média |
| 7 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 5 | 6 | 13 | 6 | 7,500 | 0 | 1 | 3 | Baixa |
| 8 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 6 | 7 | 12 | 5 | 7,500 | 0 | 1 | 3 | Baixa |
| 9 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 17 | 4 | 4 | 12 | 9,250 | 0 | 2 | 2 | Média |
| 10 | FTA_M5 | Lances livres tentados (média dos 5 jogos anteriores) | 12 | 10 | 10 | 7 | 9,750 | 0 | 0 | 3 | Baixa |
| 11 | HOME | Jogo em casa | 13 | 17 | 6 | 11 | 11,750 | 0 | 0 | 1 | Baixa |
| 12 | REST_DAYS | Dias de descanso | 14 | 16 | 7 | 10 | 11,750 | 0 | 0 | 2 | Baixa |
| 13 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 9 | 13 | 17 | 9 | 12,000 | 0 | 0 | 2 | Baixa |
| 14 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 10 | 8 | 15 | 16 | 12,250 | 0 | 0 | 2 | Baixa |
| 15 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 11 | 15 | 11 | 13 | 12,500 | 0 | 0 | 0 | Baixa |
| 16 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 16 | 14 | 5 | 17 | 13,000 | 0 | 1 | 1 | Baixa |
| 17 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 15 | 11 | 14 | 14 | 13,500 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,087 | -0,038 | 4,233 | 0,125 |
| Top 3 | 3 | Random Forest | 0,336 | -0,144 | 4,269 | 0,481 |
| Top 5 | 5 | Regressão Linear | 0,164 | -0,085 | 4,342 | 0,249 |
| Top 5 | 5 | Random Forest | 0,455 | -0,109 | 4,203 | 0,564 |
| Top 10 | 10 | Regressão Linear | 0,360 | -0,916 | 5,269 | 1,277 |
| Top 10 | 10 | Random Forest | 0,560 | -0,162 | 4,374 | 0,722 |
| Todas as candidatas | 17 | Regressão Linear | 0,512 | -15,445 | 14,107 | 15,957 |
| Todas as candidatas | 17 | Random Forest | 0,572 | -0,236 | 4,551 | 0,808 |

---
## 5. Boston Celtics — Alvo `REB` (Rebotes) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `74` | **Candidatas:** `20` → `16` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB | Vazamento de dados (data leakage) | REB = OREB + DREB (OREB é parcela do alvo) | \|r\| com o alvo = 0,686 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| DREB | Vazamento de dados (data leakage) | REB = OREB + DREB (DREB é parcela do alvo) | \|r\| com o alvo = 0,792 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 98,6% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,957 | Removida; mantida FTA, que tem maior \|r\| com o alvo (0,156 contra 0,093). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `STL` (-0,393) · 2. `PF` (-0,315) · 3. `FGA` (0,241) · 4. `FG_PCT` (-0,222) · 5. `FG3A` (0,167) |
| Spearman | ρ de Spearman | 1. `STL` (-0,400) · 2. `PF` (-0,352) · 3. `FGA` (0,295) · 4. `BLK` (0,164) · 5. `REST_DAYS` (-0,148) |
| p-valor | β padronizado | 1. `STL` (-3,260) · 2. `TOV` (3,060) · 3. `PF` (-2,284) · 4. `PTS` (26,800) · 5. `FT_PCT` (-3,295) |
| VIF | VIF inicial | 1. `STL` (1,402) · 2. `PF` (1,291) · 3. `FGA` (83,620) · 4. `FG_PCT` (229,508) · 5. `FG3A` (34,773) |
| MI | Informação Mútua (nats) | 1. `STL` (0,203) · 2. `FG3A` (0,122) · 3. `FGA` (0,093) · 4. `FG3_PCT` (0,074) · 5. `BLK` (0,073) |
| RF | Importância (MDI) | 1. `STL` (0,161) · 2. `PF` (0,148) · 3. `FGA` (0,143) · 4. `FG3A` (0,091) · 5. `FG_PCT` (0,076) |
| Permutation | Queda média no R² | 1. `STL` (0,091) · 2. `FGA` (0,043) · 3. `BLK` (0,011) · 4. `FG_PCT` (0,006) · 5. `TOV` (0,004) |
| LASSO | Coeficiente padronizado | 1. `FGA` (4,166) · 2. `STL` (-3,375) · 3. `TOV` (3,103) · 4. `PF` (-2,076) · 5. `FTA` (1,887) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | STL | Roubos de bola | 1 | 1 | 1 | 2 | 1,250 | 4 | 4 | 4 | Alta |
| 2 | FGA | Arremessos de quadra tentados | 3 | 3 | 2 | 1 | 2,250 | 4 | 4 | 4 | Alta |
| 3 | FG_PCT | Aproveitamento nos arremessos de quadra | 4 | 5 | 4 | 9 | 5,500 | 0 | 3 | 4 | Alta |
| 4 | PF | Faltas pessoais | 2 | 2 | 15 | 4 | 5,750 | 2 | 3 | 3 | Alta |
| 5 | BLK | Tocos | 6 | 7 | 3 | 8 | 6,000 | 1 | 1 | 4 | Baixa |
| 6 | TOV | Erros (turnovers) | 10 | 8 | 5 | 3 | 6,500 | 1 | 2 | 4 | Média |
| 7 | FG3A | Arremessos de 3 tentados | 5 | 4 | 11 | 10 | 7,500 | 0 | 2 | 3 | Média |
| 8 | FTA | Lances livres tentados | 7 | 10 | 9 | 5 | 7,750 | 0 | 1 | 4 | Baixa |
| 9 | FT_PCT | Aproveitamento nos lances livres | 12 | 6 | 7 | 12 | 9,250 | 0 | 0 | 2 | Baixa |
| 10 | REST_DAYS | Dias de descanso | 8 | 16 | 10 | 6 | 10,000 | 0 | 0 | 3 | Baixa |
| 11 | FG3_PCT | Aproveitamento nos arremessos de 3 | 9 | 9 | 12 | 11 | 10,250 | 0 | 0 | 2 | Baixa |
| 12 | PTS | Pontos | 11 | 11 | 14 | 14 | 12,500 | 0 | 0 | 0 | Baixa |
| 13 | AST | Assistências | 13 | 14 | 16 | 7 | 12,500 | 0 | 0 | 1 | Baixa |
| 14 | FG3M | Cestas de 3 convertidas | 16 | 13 | 6 | 15 | 12,500 | 0 | 0 | 1 | Baixa |
| 15 | HOME | Jogo em casa | 15 | 15 | 8 | 13 | 12,750 | 0 | 0 | 1 | Baixa |
| 16 | FGM | Arremessos de quadra convertidos | 14 | 12 | 13 | 16 | 13,750 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,347 | -0,830 | 5,442 | 1,177 |
| Top 3 | 3 | Random Forest | 0,556 | -0,255 | 5,206 | 0,811 |
| Top 5 | 5 | Regressão Linear | 0,422 | -1,571 | 5,745 | 1,994 |
| Top 5 | 5 | Random Forest | 0,654 | -0,351 | 5,222 | 1,004 |
| Top 10 | 10 | Regressão Linear | 0,633 | -1,859 | 5,888 | 2,492 |
| Top 10 | 10 | Random Forest | 0,711 | -0,415 | 5,390 | 1,126 |
| Todas as candidatas | 16 | Regressão Linear | 0,770 | -1,133 | 5,531 | 1,903 |
| Todas as candidatas | 16 | Random Forest | 0,734 | -0,498 | 5,552 | 1,232 |

---
## 6. Boston Celtics — Alvo `REB` (Rebotes) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `69` | **Candidatas:** `21` → `17` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| MIN_M5 | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN_M5 = 240 em 92,8% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,962 | Removida; mantida FTA_M5, que tem maior \|r\| com o alvo (0,149 contra 0,108). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `PF_M5` (-0,300) · 2. `PTS_M5` (-0,294) · 3. `FG3A_M5` (-0,272) · 4. `FG3M_M5` (-0,255) · 5. `FGM_M5` (-0,222) |
| Spearman | ρ de Spearman | 1. `PF_M5` (-0,319) · 2. `PTS_M5` (-0,301) · 3. `FG3M_M5` (-0,266) · 4. `FGM_M5` (-0,228) · 5. `FG3A_M5` (-0,212) |
| p-valor | β padronizado | 1. `REB_M5` (-4,835) · 2. `PF_M5` (-2,201) · 3. `FG3M_M5` (-14,951) · 4. `HOME` (0,701) · 5. `AST_M5` (0,861) |
| VIF | VIF inicial | 1. `PF_M5` (3,277) · 2. `FG3A_M5` (147,012) · 3. `FGA_M5` (240,563) · 4. `STL_M5` (11,139) · 5. `FTA_M5` (164,904) |
| MI | Informação Mútua (nats) | 1. `FG3M_M5` (0,107) · 2. `FGA_M5` (0,081) · 3. `REST_DAYS` (0,029) · 4. `FTA_M5` (0,008) · 5. `FG3A_M5` (0,005) |
| RF | Importância (MDI) | 1. `FG3A_M5` (0,111) · 2. `PF_M5` (0,099) · 3. `PTS_M5` (0,081) · 4. `FG3M_M5` (0,080) · 5. `FGA_M5` (0,080) |
| Permutation | Queda média no R² | 1. `REB_M5` (0,018) · 2. `FTA_M5` (0,007) · 3. `BLK_M5` (0,006) · 4. `REST_DAYS` (0,005) · 5. `TOV_M5` (0,004) |
| LASSO | Coeficiente padronizado | 1. `PF_M5` (-0,479) · 2. `PTS_M5` (-0,433) · 3. `FG3A_M5` (-0,355) · 4. `FGA_M5` (0,000) · 5. `AST_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 1 | 2 | 6 | 1 | 2,500 | 3 | 3 | 4 | Alta |
| 2 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 3 | 1 | 15 | 3 | 5,500 | 3 | 3 | 3 | Alta |
| 3 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 2 | 3 | 17 | 2 | 6,000 | 3 | 3 | 3 | Alta |
| 4 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 6 | 5 | 11 | 4 | 6,500 | 0 | 2 | 3 | Média |
| 5 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 15 | 7 | 1 | 6 | 7,250 | 1 | 1 | 3 | Baixa |
| 6 | FTA_M5 | Lances livres tentados (média dos 5 jogos anteriores) | 8 | 9 | 2 | 16 | 8,750 | 1 | 1 | 3 | Baixa |
| 7 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 12 | 8 | 3 | 12 | 8,750 | 1 | 1 | 2 | Baixa |
| 8 | REST_DAYS | Dias de descanso | 9 | 16 | 4 | 7 | 9,000 | 0 | 1 | 3 | Baixa |
| 9 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 4 | 4 | 16 | 13 | 9,250 | 0 | 2 | 2 | Média |
| 10 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 5 | 10 | 14 | 8 | 9,250 | 0 | 1 | 3 | Baixa |
| 11 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 10 | 14 | 10 | 5 | 9,750 | 0 | 1 | 3 | Baixa |
| 12 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 7 | 11 | 7 | 14 | 9,750 | 0 | 0 | 2 | Baixa |
| 13 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 11 | 6 | 9 | 17 | 10,750 | 0 | 0 | 2 | Baixa |
| 14 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 13 | 13 | 5 | 15 | 11,500 | 0 | 1 | 1 | Baixa |
| 15 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 14 | 15 | 8 | 11 | 12,000 | 0 | 0 | 1 | Baixa |
| 16 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 16 | 12 | 13 | 9 | 12,500 | 0 | 0 | 1 | Baixa |
| 17 | HOME | Jogo em casa | 17 | 17 | 12 | 10 | 14,000 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,267 | -0,653 | 6,172 | 0,920 |
| Top 3 | 3 | Random Forest | 0,479 | -0,136 | 5,565 | 0,615 |
| Top 5 | 5 | Regressão Linear | 0,360 | -0,387 | 5,656 | 0,747 |
| Top 5 | 5 | Random Forest | 0,556 | -0,216 | 5,706 | 0,771 |
| Top 10 | 10 | Regressão Linear | 0,509 | -3,040 | 8,771 | 3,550 |
| Top 10 | 10 | Random Forest | 0,655 | -0,248 | 5,698 | 0,903 |
| Todas as candidatas | 17 | Regressão Linear | 0,695 | -8,070 | 12,549 | 8,765 |
| Todas as candidatas | 17 | Random Forest | 0,671 | -0,244 | 5,756 | 0,915 |

---
## 7. Boston Celtics — Alvo `FG3M` (Cestas de 3 convertidas) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `74` | **Candidatas:** `20` → `15` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| FG3_PCT | Vazamento de dados (data leakage) | FG3M = FG3_PCT × FG3A (com FG3A, FG3_PCT reconstrói o alvo) | \|r\| com o alvo = 0,792 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 98,6% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTA | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,957 | Removida; mantida FTM, que tem maior \|r\| com o alvo (0,030 contra 0,004). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `PTS` (0,693) · 2. `AST` (0,637) · 3. `FG3A` (0,548) · 4. `FGM` (0,524) · 5. `FG_PCT` (0,487) |
| Spearman | ρ de Spearman | 1. `PTS` (0,671) · 2. `AST` (0,652) · 3. `FG3A` (0,539) · 4. `FGM` (0,496) · 5. `FG_PCT` (0,431) |
| p-valor | β padronizado | 1. `FGM` (-10,674) · 2. `FTM` (-5,617) · 3. `PTS` (13,365) · 4. `BLK` (-0,000) · 5. `TOV` (-0,000) |
| VIF | VIF inicial | 1. `AST` (2,672) · 2. `FG3A` (2,805) · 3. `FG_PCT` (178,870) · 4. `BLK` (1,299) · 5. `TOV` (2,255) |
| MI | Informação Mútua (nats) | 1. `PTS` (0,447) · 2. `AST` (0,215) · 3. `FG3A` (0,164) · 4. `FG_PCT` (0,124) · 5. `FT_PCT` (0,078) |
| RF | Importância (MDI) | 1. `PTS` (0,310) · 2. `AST` (0,227) · 3. `FG3A` (0,167) · 4. `FG_PCT` (0,060) · 5. `FGM` (0,049) |
| Permutation | Queda média no R² | 1. `PTS` (0,195) · 2. `AST` (0,143) · 3. `FG3A` (0,123) · 4. `FGA` (0,010) · 5. `FGM` (0,009) |
| LASSO | Coeficiente padronizado | 1. `PTS` (13,149) · 2. `FGM` (-10,475) · 3. `FTM` (-5,518) · 4. `FG3A` (0,032) · 5. `AST` (0,016) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PTS | Pontos | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | AST | Assistências | 2 | 2 | 2 | 5 | 2,750 | 3 | 4 | 4 | Alta |
| 3 | FG3A | Arremessos de 3 tentados | 3 | 3 | 3 | 4 | 3,250 | 3 | 4 | 4 | Alta |
| 4 | FGM | Arremessos de quadra convertidos | 4 | 5 | 5 | 2 | 4,000 | 1 | 4 | 4 | Alta |
| 5 | FGA | Arremessos de quadra tentados | 9 | 7 | 4 | 6 | 6,500 | 0 | 1 | 4 | Baixa |
| 6 | FG_PCT | Aproveitamento nos arremessos de quadra | 5 | 4 | 9 | 10 | 7,000 | 0 | 2 | 4 | Média |
| 7 | FTM | Lances livres convertidos | 14 | 8 | 6 | 3 | 7,750 | 1 | 1 | 3 | Baixa |
| 8 | TOV | Erros (turnovers) | 7 | 9 | 11 | 8 | 8,750 | 0 | 0 | 3 | Baixa |
| 9 | BLK | Tocos | 6 | 11 | 10 | 9 | 9,000 | 0 | 0 | 3 | Baixa |
| 10 | FT_PCT | Aproveitamento nos lances livres | 11 | 6 | 12 | 7 | 9,000 | 0 | 0 | 2 | Baixa |
| 11 | HOME | Jogo em casa | 10 | 14 | 7 | 11 | 10,500 | 0 | 0 | 2 | Baixa |
| 12 | STL | Roubos de bola | 8 | 12 | 13 | 15 | 12,000 | 0 | 0 | 1 | Baixa |
| 13 | PF | Faltas pessoais | 12 | 10 | 14 | 12 | 12,000 | 0 | 0 | 1 | Baixa |
| 14 | REST_DAYS | Dias de descanso | 13 | 15 | 8 | 14 | 12,500 | 0 | 0 | 1 | Baixa |
| 15 | REB | Rebotes | 15 | 13 | 15 | 13 | 14,000 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,668 | 0,612 | 1,786 | 0,056 |
| Top 3 | 3 | Random Forest | 0,708 | 0,483 | 2,211 | 0,225 |
| Top 5 | 5 | Regressão Linear | 0,733 | 0,635 | 1,635 | 0,098 |
| Top 5 | 5 | Random Forest | 0,742 | 0,475 | 2,224 | 0,266 |
| Top 10 | 10 | Regressão Linear | 1,000 | 1,000 | 0,000 | 0,000 |
| Top 10 | 10 | Random Forest | 0,771 | 0,456 | 2,331 | 0,315 |
| Todas as candidatas | 15 | Regressão Linear | 1,000 | 0,989 | 0,149 | 0,011 |
| Todas as candidatas | 15 | Random Forest | 0,775 | 0,416 | 2,414 | 0,359 |

---
## 8. Boston Celtics — Alvo `FG3M` (Cestas de 3 convertidas) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `69` | **Candidatas:** `21` → `17` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| MIN_M5 | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN_M5 = 240 em 92,8% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,962 | Removida; mantida FTA_M5, que tem maior \|r\| com o alvo (0,146 contra 0,105). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FG_PCT_M5` (0,252) · 2. `FG3A_M5` (-0,220) · 3. `BLK_M5` (0,197) · 4. `FGM_M5` (0,169) · 5. `PTS_M5` (0,155) |
| Spearman | ρ de Spearman | 1. `BLK_M5` (0,227) · 2. `FG3A_M5` (-0,211) · 3. `FG_PCT_M5` (0,207) · 4. `FGM_M5` (0,155) · 5. `FTA_M5` (0,149) |
| p-valor | β padronizado | 1. `FG3M_M5` (-15,129) · 2. `FGA_M5` (-11,593) · 3. `FG_PCT_M5` (-17,469) · 4. `FG3_PCT_M5` (9,576) · 5. `FG3A_M5` (7,762) |
| VIF | VIF inicial | 1. `FG_PCT_M5` (550,097) · 2. `FG3A_M5` (147,012) · 3. `BLK_M5` (4,846) · 4. `FTA_M5` (164,904) · 5. `FGA_M5` (240,563) |
| MI | Informação Mútua (nats) | 1. `FG_PCT_M5` (0,137) · 2. `FG3_PCT_M5` (0,105) · 3. `HOME` (0,044) · 4. `BLK_M5` (0,040) · 5. `FGA_M5` (0,039) |
| RF | Importância (MDI) | 1. `PTS_M5` (0,118) · 2. `FG3A_M5` (0,101) · 3. `FG_PCT_M5` (0,097) · 4. `FG3M_M5` (0,077) · 5. `FTA_M5` (0,070) |
| Permutation | Queda média no R² | 1. `PTS_M5` (0,043) · 2. `BLK_M5` (0,016) · 3. `AST_M5` (0,011) · 4. `PF_M5` (0,009) · 5. `HOME` (0,003) |
| LASSO | Coeficiente padronizado | 1. `FG_PCT_M5` (0,731) · 2. `FG3M_M5` (-0,676) · 3. `BLK_M5` (0,507) · 4. `FTA_M5` (0,127) · 5. `FG3A_M5` (-0,124) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 1 | 3 | 8 | 1 | 3,250 | 3 | 3 | 4 | Alta |
| 2 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 3 | 6 | 2 | 3 | 3,500 | 3 | 3 | 4 | Alta |
| 3 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 5 | 1 | 1 | 7 | 3,500 | 2 | 3 | 4 | Alta |
| 4 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 4 | 7 | 6 | 6 | 5,750 | 0 | 1 | 4 | Baixa |
| 5 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 2 | 2 | 17 | 5 | 6,500 | 2 | 3 | 3 | Alta |
| 6 | FTA_M5 | Lances livres tentados (média dos 5 jogos anteriores) | 6 | 5 | 15 | 4 | 7,500 | 0 | 2 | 3 | Média |
| 7 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 9 | 4 | 16 | 2 | 7,750 | 1 | 2 | 3 | Média |
| 8 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 16 | 8 | 4 | 8 | 9,000 | 0 | 1 | 3 | Baixa |
| 9 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 17 | 9 | 3 | 11 | 10,000 | 1 | 1 | 2 | Baixa |
| 10 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 7 | 14 | 9 | 13 | 10,750 | 0 | 0 | 2 | Baixa |
| 11 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 11 | 11 | 12 | 9 | 10,750 | 0 | 0 | 1 | Baixa |
| 12 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 8 | 15 | 13 | 10 | 11,500 | 0 | 0 | 2 | Baixa |
| 13 | HOME | Jogo em casa | 10 | 17 | 5 | 17 | 12,250 | 0 | 1 | 2 | Baixa |
| 14 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 12 | 12 | 10 | 15 | 12,250 | 0 | 0 | 1 | Baixa |
| 15 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 14 | 13 | 11 | 12 | 12,500 | 0 | 0 | 0 | Baixa |
| 16 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 13 | 10 | 14 | 14 | 12,750 | 0 | 0 | 1 | Baixa |
| 17 | REST_DAYS | Dias de descanso | 15 | 16 | 7 | 16 | 13,500 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,127 | -0,043 | 3,406 | 0,170 |
| Top 3 | 3 | Random Forest | 0,394 | -0,107 | 3,446 | 0,500 |
| Top 5 | 5 | Regressão Linear | 0,166 | 0,011 | 3,305 | 0,155 |
| Top 5 | 5 | Random Forest | 0,531 | -0,086 | 3,519 | 0,617 |
| Top 10 | 10 | Regressão Linear | 0,515 | -3,272 | 6,858 | 3,787 |
| Top 10 | 10 | Random Forest | 0,620 | -0,123 | 3,450 | 0,743 |
| Todas as candidatas | 17 | Regressão Linear | 0,643 | -18,972 | 13,004 | 19,615 |
| Todas as candidatas | 17 | Random Forest | 0,636 | -0,174 | 3,551 | 0,810 |

---
## 9. Boston Celtics — Alvo `TOV` (Erros (turnovers)) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `74` | **Candidatas:** `20` → `16` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 98,6% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,957 | Removida; mantida FTA, que tem maior \|r\| com o alvo (0,273 contra 0,262). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FGA` (-0,505) · 2. `FGM` (-0,428) · 3. `AST` (-0,316) · 4. `PTS` (-0,278) · 5. `FTA` (0,273) |
| Spearman | ρ de Spearman | 1. `FGA` (-0,518) · 2. `FGM` (-0,398) · 3. `AST` (-0,314) · 4. `FTA` (0,291) · 5. `FG3A` (-0,261) |
| p-valor | β padronizado | 1. `STL` (1,437) · 2. `REB` (1,466) · 3. `PF` (0,749) · 4. `FG3A` (-3,122) · 5. `FG3_PCT` (-4,206) |
| VIF | VIF inicial | 1. `FGA` (84,753) · 2. `AST` (2,925) · 3. `FTA` (95,754) · 4. `FG3A` (32,608) · 5. `FG_PCT` (229,127) |
| MI | Informação Mútua (nats) | 1. `FGA` (0,275) · 2. `PTS` (0,111) · 3. `REST_DAYS` (0,090) · 4. `FT_PCT` (0,089) · 5. `FG3_PCT` (0,070) |
| RF | Importância (MDI) | 1. `FGA` (0,254) · 2. `FGM` (0,127) · 3. `FG_PCT` (0,076) · 4. `FTA` (0,067) · 5. `FG3A` (0,064) |
| Permutation | Queda média no R² | 1. `FGA` (0,106) · 2. `STL` (0,018) · 3. `FTA` (0,017) · 4. `REB` (0,016) · 5. `FG3A` (0,008) |
| LASSO | Coeficiente padronizado | 1. `FGA` (-1,474) · 2. `STL` (0,785) · 3. `REB` (0,783) · 4. `FGM` (-0,578) · 5. `PF` (0,244) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FGA | Arremessos de quadra tentados | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | FGM | Arremessos de quadra convertidos | 2 | 2 | 6 | 4 | 3,500 | 2 | 3 | 4 | Alta |
| 3 | FTA | Lances livres tentados | 5 | 4 | 3 | 10 | 5,500 | 1 | 3 | 4 | Alta |
| 4 | STL | Roubos de bola | 11 | 7 | 2 | 2 | 5,500 | 2 | 2 | 3 | Média |
| 5 | AST | Assistências | 3 | 6 | 8 | 7 | 6,000 | 1 | 1 | 4 | Baixa |
| 6 | REB | Rebotes | 10 | 8 | 4 | 3 | 6,250 | 1 | 2 | 4 | Média |
| 7 | FG3A | Arremessos de 3 tentados | 6 | 5 | 5 | 11 | 6,750 | 0 | 2 | 3 | Média |
| 8 | PTS | Pontos | 4 | 10 | 14 | 6 | 8,500 | 0 | 1 | 3 | Baixa |
| 9 | FG_PCT | Aproveitamento nos arremessos de quadra | 8 | 3 | 9 | 16 | 9,000 | 1 | 1 | 3 | Baixa |
| 10 | PF | Faltas pessoais | 9 | 12 | 11 | 5 | 9,250 | 0 | 1 | 2 | Baixa |
| 11 | FG3M | Cestas de 3 convertidas | 7 | 14 | 13 | 12 | 11,500 | 0 | 0 | 1 | Baixa |
| 12 | BLK | Tocos | 14 | 13 | 10 | 9 | 11,500 | 0 | 0 | 2 | Baixa |
| 13 | REST_DAYS | Dias de descanso | 12 | 15 | 12 | 8 | 11,750 | 0 | 0 | 1 | Baixa |
| 14 | FG3_PCT | Aproveitamento nos arremessos de 3 | 13 | 11 | 15 | 14 | 13,250 | 0 | 0 | 0 | Baixa |
| 15 | FT_PCT | Aproveitamento nos lances livres | 15 | 9 | 16 | 13 | 13,250 | 0 | 0 | 1 | Baixa |
| 16 | HOME | Jogo em casa | 16 | 16 | 7 | 15 | 13,500 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,521 | 0,001 | 2,314 | 0,520 |
| Top 3 | 3 | Random Forest | 0,596 | 0,035 | 2,271 | 0,561 |
| Top 5 | 5 | Regressão Linear | 0,559 | 0,065 | 2,367 | 0,493 |
| Top 5 | 5 | Random Forest | 0,631 | -0,008 | 2,301 | 0,639 |
| Top 10 | 10 | Regressão Linear | 0,718 | -1,198 | 3,275 | 1,916 |
| Top 10 | 10 | Random Forest | 0,703 | -0,037 | 2,325 | 0,740 |
| Todas as candidatas | 16 | Regressão Linear | 0,792 | -0,769 | 3,203 | 1,561 |
| Todas as candidatas | 16 | Random Forest | 0,733 | -0,084 | 2,399 | 0,817 |

---
## 10. Boston Celtics — Alvo `TOV` (Erros (turnovers)) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `69` | **Candidatas:** `21` → `17` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| MIN_M5 | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN_M5 = 240 em 92,8% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,962 | Removida; mantida FTA_M5, que tem maior \|r\| com o alvo (0,114 contra 0,079). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `PTS_M5` (-0,128) · 2. `FTA_M5` (-0,114) · 3. `BLK_M5` (-0,099) · 4. `TOV_M5` (-0,095) · 5. `REST_DAYS` (0,088) |
| Spearman | ρ de Spearman | 1. `PTS_M5` (-0,137) · 2. `BLK_M5` (-0,133) · 3. `FTA_M5` (-0,129) · 4. `REST_DAYS` (0,111) · 5. `FG3M_M5` (-0,108) |
| p-valor | β padronizado | 1. `TOV_M5` (-3,253) · 2. `STL_M5` (3,160) · 3. `FG3A_M5` (-11,463) · 4. `FG3_PCT_M5` (-12,146) · 5. `FG3M_M5` (12,363) |
| VIF | VIF inicial | 1. `FTA_M5` (164,904) · 2. `BLK_M5` (4,846) · 3. `TOV_M5` (7,510) · 4. `REST_DAYS` (1,323) · 5. `FG3A_M5` (147,012) |
| MI | Informação Mútua (nats) | 1. `BLK_M5` (0,121) · 2. `REST_DAYS` (0,109) · 3. `PF_M5` (0,098) · 4. `FG3_PCT_M5` (0,096) · 5. `FTA_M5` (0,081) |
| RF | Importância (MDI) | 1. `TOV_M5` (0,095) · 2. `FG3_PCT_M5` (0,094) · 3. `FTA_M5` (0,085) · 4. `FGA_M5` (0,080) · 5. `PF_M5` (0,076) |
| Permutation | Queda média no R² | 1. `TOV_M5` (0,034) · 2. `AST_M5` (0,012) · 3. `FG3M_M5` (0,010) · 4. `FTA_M5` (0,002) · 5. `FT_PCT_M5` (0,002) |
| LASSO | Coeficiente padronizado | 1. `PTS_M5` (0,000) · 2. `FTA_M5` (0,000) · 3. `BLK_M5` (0,000) · 4. `REST_DAYS` (0,000) · 5. `TOV_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FTA_M5 | Lances livres tentados (média dos 5 jogos anteriores) | 2 | 3 | 4 | 2 | 2,750 | 3 | 4 | 4 | Alta |
| 2 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 4 | 1 | 1 | 5 | 2,750 | 2 | 4 | 4 | Alta |
| 3 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 10 | 4 | 7 | 7 | 7,000 | 0 | 1 | 4 | Baixa |
| 4 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 1 | 15 | 13 | 1 | 7,500 | 2 | 2 | 2 | Média |
| 5 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 9 | 7 | 3 | 14 | 8,250 | 1 | 1 | 3 | Baixa |
| 6 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 3 | 13 | 15 | 3 | 8,500 | 2 | 2 | 2 | Média |
| 7 | REST_DAYS | Dias de descanso | 5 | 17 | 8 | 4 | 8,500 | 0 | 2 | 3 | Média |
| 8 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 8 | 5 | 9 | 13 | 8,750 | 0 | 1 | 3 | Baixa |
| 9 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 13 | 9 | 5 | 8 | 8,750 | 0 | 1 | 3 | Baixa |
| 10 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 6 | 11 | 6 | 12 | 8,750 | 0 | 0 | 2 | Baixa |
| 11 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 7 | 6 | 17 | 6 | 9,000 | 0 | 0 | 3 | Baixa |
| 12 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 16 | 8 | 2 | 11 | 9,250 | 1 | 1 | 2 | Baixa |
| 13 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 14 | 2 | 10 | 17 | 10,750 | 1 | 1 | 2 | Baixa |
| 14 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 12 | 12 | 12 | 9 | 11,250 | 0 | 0 | 1 | Baixa |
| 15 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 11 | 10 | 11 | 16 | 12,000 | 0 | 0 | 1 | Baixa |
| 16 | HOME | Jogo em casa | 15 | 16 | 16 | 10 | 14,250 | 0 | 0 | 1 | Baixa |
| 17 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 17 | 14 | 14 | 15 | 15,000 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,051 | -0,608 | 2,947 | 0,659 |
| Top 3 | 3 | Random Forest | 0,324 | -0,246 | 2,849 | 0,570 |
| Top 5 | 5 | Regressão Linear | 0,085 | -0,898 | 3,140 | 0,983 |
| Top 5 | 5 | Random Forest | 0,434 | -0,151 | 2,770 | 0,584 |
| Top 10 | 10 | Regressão Linear | 0,196 | -3,132 | 4,082 | 3,328 |
| Top 10 | 10 | Random Forest | 0,506 | -0,144 | 2,768 | 0,650 |
| Todas as candidatas | 17 | Regressão Linear | 0,436 | -289,469 | 18,337 | 289,906 |
| Todas as candidatas | 17 | Random Forest | 0,561 | -0,176 | 2,794 | 0,737 |

---
## 11. New Orleans Pelicans — Alvo `PTS` (Pontos) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `76` | **Candidatas:** `20` → `14` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| FGM | Vazamento de dados (data leakage) | PTS = 2·FGM + FG3M + FTM (FGM é parcela da pontuação) | \|r\| com o alvo = 0,874 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| FG3M | Vazamento de dados (data leakage) | PTS = 2·FGM + FG3M + FTM (FG3M é parcela da pontuação) | \|r\| com o alvo = 0,370 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| FTM | Vazamento de dados (data leakage) | PTS = 2·FGM + FG3M + FTM (FTM é parcela da pontuação) | \|r\| com o alvo = 0,345 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 93,4% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FG_PCT` (0,766) · 2. `AST` (0,563) · 3. `FG3_PCT` (0,460) · 4. `FGA` (0,399) · 5. `TOV` (-0,262) |
| Spearman | ρ de Spearman | 1. `FG_PCT` (0,793) · 2. `AST` (0,535) · 3. `FG3_PCT` (0,476) · 4. `FGA` (0,326) · 5. `FT_PCT` (0,272) |
| p-valor | β padronizado | 1. `FG_PCT` (8,657) · 2. `FTA` (5,767) · 3. `FGA` (6,192) · 4. `FT_PCT` (2,276) · 5. `FG3_PCT` (2,784) |
| VIF | VIF inicial | 1. `FG_PCT` (2,931) · 2. `AST` (2,581) · 3. `FG3_PCT` (1,923) · 4. `FGA` (2,735) · 5. `TOV` (1,710) |
| MI | Informação Mútua (nats) | 1. `FG_PCT` (0,402) · 2. `FG3_PCT` (0,191) · 3. `AST` (0,111) · 4. `FG3A` (0,085) · 5. `BLK` (0,041) |
| RF | Importância (MDI) | 1. `FG_PCT` (0,476) · 2. `AST` (0,098) · 3. `FGA` (0,088) · 4. `FG3_PCT` (0,080) · 5. `FTA` (0,079) |
| Permutation | Queda média no R² | 1. `FG_PCT` (0,618) · 2. `FGA` (0,079) · 3. `FTA` (0,048) · 4. `TOV` (0,043) · 5. `FT_PCT` (0,020) |
| LASSO | Coeficiente padronizado | 1. `FG_PCT` (8,611) · 2. `FGA` (6,075) · 3. `FTA` (5,690) · 4. `FG3_PCT` (2,762) · 5. `FT_PCT` (2,243) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG_PCT | Aproveitamento nos arremessos de quadra | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | FGA | Arremessos de quadra tentados | 4 | 3 | 2 | 2 | 2,750 | 3 | 4 | 4 | Alta |
| 3 | FG3_PCT | Aproveitamento nos arremessos de 3 | 3 | 4 | 7 | 4 | 4,500 | 1 | 3 | 4 | Alta |
| 4 | FTA | Lances livres tentados | 7 | 5 | 3 | 3 | 4,500 | 2 | 3 | 4 | Alta |
| 5 | FT_PCT | Aproveitamento nos lances livres | 6 | 6 | 5 | 5 | 5,500 | 0 | 2 | 4 | Média |
| 6 | AST | Assistências | 2 | 2 | 8 | 12 | 6,000 | 2 | 2 | 3 | Média |
| 7 | TOV | Erros (turnovers) | 5 | 7 | 4 | 10 | 6,500 | 0 | 2 | 4 | Média |
| 8 | REB | Rebotes | 9 | 8 | 6 | 11 | 8,500 | 0 | 0 | 3 | Baixa |
| 9 | BLK | Tocos | 11 | 12 | 9 | 8 | 10,000 | 0 | 0 | 2 | Baixa |
| 10 | STL | Roubos de bola | 13 | 9 | 11 | 9 | 10,500 | 0 | 0 | 2 | Baixa |
| 11 | FG3A | Arremessos de 3 tentados | 14 | 10 | 12 | 6 | 10,500 | 0 | 0 | 2 | Baixa |
| 12 | PF | Faltas pessoais | 12 | 11 | 14 | 7 | 11,000 | 0 | 0 | 1 | Baixa |
| 13 | HOME | Jogo em casa | 8 | 13 | 10 | 14 | 11,250 | 0 | 0 | 2 | Baixa |
| 14 | REST_DAYS | Dias de descanso | 10 | 14 | 13 | 13 | 12,500 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,854 | 0,653 | 5,009 | 0,201 |
| Top 3 | 3 | Random Forest | 0,792 | 0,358 | 7,409 | 0,434 |
| Top 5 | 5 | Regressão Linear | 0,978 | 0,947 | 1,974 | 0,031 |
| Top 5 | 5 | Random Forest | 0,827 | 0,472 | 6,667 | 0,355 |
| Top 10 | 10 | Regressão Linear | 0,986 | 0,946 | 1,987 | 0,040 |
| Top 10 | 10 | Random Forest | 0,871 | 0,439 | 6,964 | 0,432 |
| Todas as candidatas | 14 | Regressão Linear | 0,998 | 0,983 | 1,089 | 0,015 |
| Todas as candidatas | 14 | Random Forest | 0,869 | 0,423 | 7,072 | 0,447 |

---
## 12. New Orleans Pelicans — Alvo `PTS` (Pontos) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `71` | **Candidatas:** `21` → `18` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| FTA_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,955 | Removida; mantida FTM_M5, que tem maior \|r\| com o alvo (0,141 contra 0,116). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FG3A_M5` (-0,277) · 2. `FG3M_M5` (-0,258) · 3. `HOME` (0,234) · 4. `REST_DAYS` (0,185) · 5. `PF_M5` (0,179) |
| Spearman | ρ de Spearman | 1. `FG3M_M5` (-0,230) · 2. `FG3A_M5` (-0,226) · 3. `HOME` (0,208) · 4. `REST_DAYS` (0,175) · 5. `MIN_M5` (0,148) |
| p-valor | β padronizado | 1. `REB_M5` (7,570) · 2. `FTM_M5` (-16,130) · 3. `MIN_M5` (5,108) · 4. `FGA_M5` (-34,689) · 5. `STL_M5` (-3,700) |
| VIF | VIF inicial | 1. `FG3A_M5` (104,961) · 2. `HOME` (1,389) · 3. `REST_DAYS` (1,262) · 4. `PF_M5` (1,955) · 5. `FTM_M5` (∞) |
| MI | Informação Mútua (nats) | 1. `FG3A_M5` (0,114) · 2. `FTM_M5` (0,055) · 3. `FT_PCT_M5` (0,046) · 4. `PTS_M5` (0,043) · 5. `HOME` (0,040) |
| RF | Importância (MDI) | 1. `FT_PCT_M5` (0,121) · 2. `FG3A_M5` (0,101) · 3. `FG3_PCT_M5` (0,084) · 4. `FG3M_M5` (0,074) · 5. `PTS_M5` (0,068) |
| Permutation | Queda média no R² | 1. `BLK_M5` (0,021) · 2. `FG3A_M5` (0,008) · 3. `MIN_M5` (0,002) · 4. `HOME` (0,002) · 5. `FG3_PCT_M5` (0,000) |
| LASSO | Coeficiente padronizado | 1. `FG3A_M5` (-0,809) · 2. `HOME` (0,634) · 3. `FG3M_M5` (-0,562) · 4. `REST_DAYS` (0,060) · 5. `PF_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 1 | 2 | 2 | 1 | 1,500 | 4 | 4 | 4 | Alta |
| 2 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 2 | 4 | 11 | 3 | 5,000 | 2 | 3 | 3 | Alta |
| 3 | HOME | Jogo em casa | 3 | 16 | 4 | 2 | 6,250 | 2 | 3 | 3 | Alta |
| 4 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 10 | 3 | 5 | 10 | 7,000 | 1 | 2 | 4 | Média |
| 5 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 5 | 7 | 14 | 5 | 7,750 | 0 | 2 | 3 | Média |
| 6 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 9 | 1 | 8 | 13 | 7,750 | 1 | 1 | 3 | Baixa |
| 7 | REST_DAYS | Dias de descanso | 4 | 18 | 6 | 4 | 8,000 | 0 | 2 | 3 | Média |
| 8 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 11 | 5 | 9 | 14 | 9,750 | 0 | 1 | 2 | Baixa |
| 9 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 18 | 6 | 7 | 8 | 9,750 | 0 | 0 | 3 | Baixa |
| 10 | MIN_M5 | Minutos jogados pelo time (média dos 5 jogos anteriores) | 12 | 17 | 3 | 9 | 10,250 | 1 | 1 | 2 | Baixa |
| 11 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 16 | 15 | 1 | 11 | 10,750 | 1 | 1 | 1 | Baixa |
| 12 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 7 | 10 | 10 | 18 | 11,250 | 0 | 0 | 3 | Baixa |
| 13 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 14 | 9 | 15 | 7 | 11,250 | 0 | 0 | 2 | Baixa |
| 14 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 13 | 12 | 16 | 6 | 11,750 | 0 | 0 | 1 | Baixa |
| 15 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 15 | 8 | 12 | 12 | 11,750 | 0 | 0 | 1 | Baixa |
| 16 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 8 | 11 | 13 | 17 | 12,250 | 0 | 0 | 1 | Baixa |
| 17 | FTM_M5 | Lances livres convertidos (média dos 5 jogos anteriores) | 6 | 13 | 18 | 16 | 13,250 | 0 | 0 | 1 | Baixa |
| 18 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 17 | 14 | 17 | 15 | 15,750 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,256 | -0,463 | 10,498 | 0,719 |
| Top 3 | 3 | Random Forest | 0,392 | -0,337 | 9,963 | 0,729 |
| Top 5 | 5 | Regressão Linear | 0,322 | -3,221 | 17,459 | 3,543 |
| Top 5 | 5 | Random Forest | 0,447 | -0,278 | 9,783 | 0,724 |
| Top 10 | 10 | Regressão Linear | 0,394 | -1,626 | 13,549 | 2,021 |
| Top 10 | 10 | Random Forest | 0,534 | -0,288 | 9,865 | 0,822 |
| Todas as candidatas | 18 | Regressão Linear | 0,705 | -18,311 | 29,362 | 19,015 |
| Todas as candidatas | 18 | Random Forest | 0,588 | -0,352 | 10,167 | 0,941 |

---
## 13. New Orleans Pelicans — Alvo `AST` (Assistências) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `76` | **Candidatas:** `20` → `16` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 93,4% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,910 | Removida; mantida FTA, que tem maior \|r\| com o alvo (0,281 contra 0,212). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FGM` (0,634) · 2. `FG_PCT` (0,578) · 3. `PTS` (0,563) · 4. `FG3M` (0,449) · 5. `FG3_PCT` (0,334) |
| Spearman | ρ de Spearman | 1. `FGM` (0,583) · 2. `FG_PCT` (0,573) · 3. `PTS` (0,535) · 4. `FG3M` (0,448) · 5. `FG3_PCT` (0,359) |
| p-valor | β padronizado | 1. `FT_PCT` (2,452) · 2. `PTS` (-10,213) · 3. `FGM` (10,868) · 4. `HOME` (-0,486) · 5. `STL` (0,520) |
| VIF | VIF inicial | 1. `FG_PCT` (212,842) · 2. `FG3_PCT` (32,093) · 3. `FG3A` (20,166) · 4. `FTA` (98,537) · 5. `FGA` (117,479) |
| MI | Informação Mútua (nats) | 1. `FG_PCT` (0,216) · 2. `FG3A` (0,165) · 3. `FGM` (0,145) · 4. `TOV` (0,125) · 5. `PTS` (0,117) |
| RF | Importância (MDI) | 1. `FG_PCT` (0,194) · 2. `FGM` (0,145) · 3. `PTS` (0,134) · 4. `FT_PCT` (0,097) · 5. `FG3A` (0,094) |
| Permutation | Queda média no R² | 1. `FG_PCT` (0,085) · 2. `FG3A` (0,073) · 3. `FTA` (0,024) · 4. `PTS` (0,020) · 5. `FG3M` (0,012) |
| LASSO | Coeficiente padronizado | 1. `FGM` (1,700) · 2. `FG3A` (0,949) · 3. `FG_PCT` (0,936) · 4. `FG3M` (0,288) · 5. `FTA` (-0,221) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG_PCT | Aproveitamento nos arremessos de quadra | 2 | 1 | 1 | 3 | 1,750 | 4 | 4 | 4 | Alta |
| 2 | FG3A | Arremessos de 3 tentados | 6 | 5 | 2 | 2 | 3,750 | 2 | 3 | 4 | Alta |
| 3 | FGM | Arremessos de quadra convertidos | 1 | 2 | 12 | 1 | 4,000 | 3 | 3 | 3 | Alta |
| 4 | FG3M | Cestas de 3 convertidas | 4 | 6 | 5 | 4 | 4,750 | 0 | 3 | 4 | Alta |
| 5 | FTA | Lances livres tentados | 7 | 7 | 3 | 5 | 5,500 | 1 | 2 | 4 | Média |
| 6 | PTS | Pontos | 3 | 3 | 4 | 15 | 6,250 | 2 | 3 | 3 | Alta |
| 7 | FT_PCT | Aproveitamento nos lances livres | 9 | 4 | 16 | 6 | 8,750 | 0 | 1 | 3 | Baixa |
| 8 | FGA | Arremessos de quadra tentados | 8 | 8 | 7 | 16 | 9,750 | 0 | 0 | 3 | Baixa |
| 9 | REB | Rebotes | 15 | 9 | 9 | 8 | 10,250 | 0 | 0 | 3 | Baixa |
| 10 | FG3_PCT | Aproveitamento nos arremessos de 3 | 5 | 10 | 13 | 14 | 10,500 | 0 | 1 | 2 | Baixa |
| 11 | REST_DAYS | Dias de descanso | 12 | 12 | 6 | 12 | 10,500 | 0 | 0 | 1 | Baixa |
| 12 | STL | Roubos de bola | 13 | 15 | 11 | 7 | 11,500 | 0 | 0 | 1 | Baixa |
| 13 | TOV | Erros (turnovers) | 14 | 11 | 8 | 13 | 11,500 | 0 | 0 | 1 | Baixa |
| 14 | PF | Faltas pessoais | 11 | 13 | 14 | 9 | 11,750 | 0 | 0 | 1 | Baixa |
| 15 | BLK | Tocos | 10 | 14 | 15 | 11 | 12,500 | 0 | 0 | 1 | Baixa |
| 16 | HOME | Jogo em casa | 16 | 16 | 10 | 10 | 13,000 | 0 | 0 | 2 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,642 | 0,268 | 2,956 | 0,374 |
| Top 3 | 3 | Random Forest | 0,695 | 0,169 | 3,352 | 0,526 |
| Top 5 | 5 | Regressão Linear | 0,664 | 0,246 | 3,002 | 0,418 |
| Top 5 | 5 | Random Forest | 0,733 | 0,145 | 3,367 | 0,589 |
| Top 10 | 10 | Regressão Linear | 0,741 | -0,558 | 4,108 | 1,298 |
| Top 10 | 10 | Random Forest | 0,799 | 0,016 | 3,568 | 0,783 |
| Todas as candidatas | 16 | Regressão Linear | 0,799 | -3,224 | 6,089 | 4,023 |
| Todas as candidatas | 16 | Random Forest | 0,814 | 0,035 | 3,506 | 0,779 |

---
## 14. New Orleans Pelicans — Alvo `AST` (Assistências) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `71` | **Candidatas:** `21` → `18` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| FTM_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,955 | Removida; mantida FTA_M5, que tem maior \|r\| com o alvo (0,094 contra 0,093). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `REST_DAYS` (0,210) · 2. `STL_M5` (-0,184) · 3. `TOV_M5` (-0,110) · 4. `AST_M5` (-0,102) · 5. `PF_M5` (0,100) |
| Spearman | ρ de Spearman | 1. `REST_DAYS` (0,250) · 2. `STL_M5` (-0,220) · 3. `BLK_M5` (0,137) · 4. `REB_M5` (0,132) · 5. `FTA_M5` (0,118) |
| p-valor | β padronizado | 1. `BLK_M5` (1,710) · 2. `REST_DAYS` (0,998) · 3. `MIN_M5` (1,452) · 4. `AST_M5` (-1,578) · 5. `PF_M5` (1,042) |
| VIF | VIF inicial | 1. `REST_DAYS` (1,275) · 2. `STL_M5` (2,166) · 3. `TOV_M5` (3,508) · 4. `AST_M5` (4,218) · 5. `PF_M5` (1,993) |
| MI | Informação Mútua (nats) | 1. `AST_M5` (0,115) · 2. `REST_DAYS` (0,060) · 3. `FG3M_M5` (0,058) · 4. `HOME` (0,058) · 5. `BLK_M5` (0,051) |
| RF | Importância (MDI) | 1. `REST_DAYS` (0,126) · 2. `PF_M5` (0,106) · 3. `BLK_M5` (0,081) · 4. `STL_M5` (0,075) · 5. `FTA_M5` (0,074) |
| Permutation | Queda média no R² | 1. `REST_DAYS` (0,034) · 2. `STL_M5` (0,016) · 3. `REB_M5` (0,011) · 4. `FT_PCT_M5` (0,003) · 5. `MIN_M5` (0,000) |
| LASSO | Coeficiente padronizado | 1. `REST_DAYS` (0,000) · 2. `STL_M5` (0,000) · 3. `AST_M5` (0,000) · 4. `PF_M5` (0,000) · 5. `REB_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | REST_DAYS | Dias de descanso | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 2 | 4 | 2 | 2 | 2,500 | 3 | 4 | 4 | Alta |
| 3 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 10 | 6 | 3 | 5 | 6,000 | 1 | 2 | 4 | Média |
| 4 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 4 | 11 | 8 | 3 | 6,500 | 1 | 2 | 3 | Média |
| 5 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 5 | 2 | 17 | 4 | 7,000 | 1 | 3 | 3 | Alta |
| 6 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 9 | 3 | 11 | 6 | 7,250 | 1 | 1 | 3 | Baixa |
| 7 | FTA_M5 | Lances livres tentados (média dos 5 jogos anteriores) | 8 | 5 | 9 | 12 | 8,500 | 0 | 1 | 3 | Baixa |
| 8 | MIN_M5 | Minutos jogados pelo time (média dos 5 jogos anteriores) | 6 | 17 | 5 | 7 | 8,750 | 0 | 1 | 3 | Baixa |
| 9 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 18 | 7 | 4 | 9 | 9,500 | 0 | 1 | 3 | Baixa |
| 10 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 3 | 12 | 12 | 13 | 10,000 | 1 | 1 | 1 | Baixa |
| 11 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 7 | 9 | 18 | 8 | 10,500 | 0 | 0 | 3 | Baixa |
| 12 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 16 | 10 | 6 | 14 | 11,500 | 0 | 0 | 2 | Baixa |
| 13 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 17 | 14 | 10 | 10 | 12,750 | 0 | 0 | 2 | Baixa |
| 14 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 11 | 16 | 7 | 18 | 13,000 | 0 | 0 | 1 | Baixa |
| 15 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 12 | 8 | 16 | 16 | 13,000 | 0 | 0 | 1 | Baixa |
| 16 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 13 | 15 | 13 | 11 | 13,000 | 0 | 0 | 0 | Baixa |
| 17 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 14 | 13 | 14 | 17 | 14,500 | 0 | 0 | 0 | Baixa |
| 18 | HOME | Jogo em casa | 15 | 18 | 15 | 15 | 15,750 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,081 | -0,187 | 3,860 | 0,269 |
| Top 3 | 3 | Random Forest | 0,283 | -0,080 | 3,624 | 0,364 |
| Top 5 | 5 | Regressão Linear | 0,308 | -1,893 | 5,582 | 2,202 |
| Top 5 | 5 | Random Forest | 0,479 | -0,135 | 3,769 | 0,614 |
| Top 10 | 10 | Regressão Linear | 0,402 | -4,131 | 7,291 | 4,533 |
| Top 10 | 10 | Random Forest | 0,571 | -0,236 | 4,022 | 0,807 |
| Todas as candidatas | 18 | Regressão Linear | 0,661 | -45,051 | 15,459 | 45,712 |
| Todas as candidatas | 18 | Random Forest | 0,602 | -0,278 | 4,028 | 0,880 |

---
## 15. New Orleans Pelicans — Alvo `REB` (Rebotes) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `76` | **Candidatas:** `20` → `16` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB | Vazamento de dados (data leakage) | REB = OREB + DREB (OREB é parcela do alvo) | \|r\| com o alvo = 0,573 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| DREB | Vazamento de dados (data leakage) | REB = OREB + DREB (DREB é parcela do alvo) | \|r\| com o alvo = 0,796 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 93,4% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,910 | Removida; mantida FTA, que tem maior \|r\| com o alvo (0,183 contra 0,171). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FGA` (0,513) · 2. `BLK` (0,291) · 3. `PTS` (0,197) · 4. `FTA` (0,183) · 5. `FG3_PCT` (-0,182) |
| Spearman | ρ de Spearman | 1. `FGA` (0,465) · 2. `BLK` (0,272) · 3. `FTA` (0,222) · 4. `FG3_PCT` (-0,189) · 5. `PTS` (0,157) |
| p-valor | β padronizado | 1. `TOV` (2,201) · 2. `STL` (-1,610) · 3. `PF` (-1,159) · 4. `FG3A` (3,914) · 5. `FG3M` (-7,433) |
| VIF | VIF inicial | 1. `FGA` (115,385) · 2. `BLK` (1,267) · 3. `FTA` (100,641) · 4. `FG3_PCT` (31,355) · 5. `FG3A` (19,767) |
| MI | Informação Mútua (nats) | 1. `FGA` (0,198) · 2. `STL` (0,116) · 3. `FTA` (0,099) · 4. `FG3_PCT` (0,061) · 5. `FT_PCT` (0,056) |
| RF | Importância (MDI) | 1. `FGA` (0,285) · 2. `FG3A` (0,084) · 3. `FTA` (0,084) · 4. `FG_PCT` (0,077) · 5. `BLK` (0,072) |
| Permutation | Queda média no R² | 1. `FGA` (0,165) · 2. `FTA` (0,019) · 3. `FG3_PCT` (0,019) · 4. `STL` (0,013) · 5. `PTS` (0,009) |
| LASSO | Coeficiente padronizado | 1. `FGA` (4,056) · 2. `FTA` (1,993) · 3. `TOV` (1,583) · 4. `STL` (-1,236) · 5. `BLK` (0,721) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FGA | Arremessos de quadra tentados | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | FTA | Lances livres tentados | 4 | 3 | 2 | 2 | 2,750 | 3 | 4 | 4 | Alta |
| 3 | BLK | Tocos | 2 | 5 | 9 | 5 | 5,250 | 1 | 3 | 4 | Alta |
| 4 | FG3A | Arremessos de 3 tentados | 6 | 2 | 6 | 7 | 5,250 | 1 | 1 | 4 | Baixa |
| 5 | STL | Roubos de bola | 11 | 7 | 4 | 4 | 6,500 | 0 | 2 | 3 | Média |
| 6 | FG3_PCT | Aproveitamento nos arremessos de 3 | 5 | 6 | 3 | 14 | 7,000 | 1 | 2 | 3 | Média |
| 7 | FG_PCT | Aproveitamento nos arremessos de quadra | 7 | 4 | 11 | 9 | 7,750 | 0 | 1 | 3 | Baixa |
| 8 | PTS | Pontos | 3 | 10 | 5 | 15 | 8,250 | 1 | 2 | 3 | Média |
| 9 | TOV | Erros (turnovers) | 15 | 9 | 8 | 3 | 8,750 | 1 | 1 | 3 | Baixa |
| 10 | PF | Faltas pessoais | 9 | 13 | 7 | 6 | 8,750 | 0 | 0 | 3 | Baixa |
| 11 | FGM | Arremessos de quadra convertidos | 8 | 11 | 10 | 16 | 11,250 | 0 | 0 | 2 | Baixa |
| 12 | FT_PCT | Aproveitamento nos lances livres | 14 | 8 | 15 | 11 | 12,000 | 0 | 0 | 1 | Baixa |
| 13 | FG3M | Cestas de 3 convertidas | 10 | 14 | 12 | 13 | 12,250 | 0 | 0 | 1 | Baixa |
| 14 | AST | Assistências | 13 | 12 | 16 | 8 | 12,250 | 0 | 0 | 1 | Baixa |
| 15 | HOME | Jogo em casa | 12 | 16 | 13 | 12 | 13,250 | 0 | 0 | 0 | Baixa |
| 16 | REST_DAYS | Dias de descanso | 16 | 15 | 14 | 10 | 13,750 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,327 | 0,122 | 4,882 | 0,205 |
| Top 3 | 3 | Random Forest | 0,416 | 0,067 | 4,992 | 0,349 |
| Top 5 | 5 | Regressão Linear | 0,356 | 0,157 | 4,821 | 0,199 |
| Top 5 | 5 | Random Forest | 0,568 | 0,085 | 4,881 | 0,483 |
| Top 10 | 10 | Regressão Linear | 0,524 | -0,420 | 5,597 | 0,944 |
| Top 10 | 10 | Random Forest | 0,637 | 0,048 | 5,055 | 0,588 |
| Todas as candidatas | 16 | Regressão Linear | 0,750 | -10,791 | 13,521 | 11,541 |
| Todas as candidatas | 16 | Random Forest | 0,649 | -0,006 | 5,167 | 0,655 |

---
## 16. New Orleans Pelicans — Alvo `REB` (Rebotes) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `71` | **Candidatas:** `21` → `18` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| FTA_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,955 | Removida; mantida FTM_M5, que tem maior \|r\| com o alvo (0,231 contra 0,172). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FG3A_M5` (-0,286) · 2. `FG_PCT_M5` (0,251) · 3. `FG3M_M5` (-0,232) · 4. `FTM_M5` (0,231) · 5. `PTS_M5` (0,230) |
| Spearman | ρ de Spearman | 1. `FG3A_M5` (-0,301) · 2. `FG3M_M5` (-0,280) · 3. `FT_PCT_M5` (0,252) · 4. `FGM_M5` (0,232) · 5. `FG_PCT_M5` (0,231) |
| p-valor | β padronizado | 1. `REB_M5` (-3,285) · 2. `MIN_M5` (-1,404) · 3. `AST_M5` (-1,539) · 4. `FT_PCT_M5` (1,005) · 5. `FTM_M5` (2,916) |
| VIF | VIF inicial | 1. `FG3A_M5` (104,961) · 2. `FG_PCT_M5` (340,171) · 3. `FTM_M5` (∞) · 4. `FT_PCT_M5` (2,672) · 5. `MIN_M5` (3,271) |
| MI | Informação Mútua (nats) | 1. `FT_PCT_M5` (0,128) · 2. `REB_M5` (0,078) · 3. `MIN_M5` (0,040) · 4. `FTM_M5` (0,009) · 5. `FG3_PCT_M5` (0,007) |
| RF | Importância (MDI) | 1. `FG3A_M5` (0,109) · 2. `FTM_M5` (0,100) · 3. `FG_PCT_M5` (0,094) · 4. `FT_PCT_M5` (0,090) · 5. `AST_M5` (0,066) |
| Permutation | Queda média no R² | 1. `FG3A_M5` (0,058) · 2. `FTM_M5` (0,023) · 3. `FT_PCT_M5` (0,014) · 4. `FG3M_M5` (0,009) · 5. `PTS_M5` (0,006) |
| LASSO | Coeficiente padronizado | 1. `FG3A_M5` (-0,635) · 2. `FG_PCT_M5` (0,292) · 3. `FTM_M5` (0,103) · 4. `FG3M_M5` (0,000) · 5. `MIN_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | FTM_M5 | Lances livres convertidos (média dos 5 jogos anteriores) | 4 | 2 | 2 | 3 | 2,750 | 3 | 4 | 4 | Alta |
| 3 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 2 | 3 | 7 | 2 | 3,500 | 3 | 3 | 4 | Alta |
| 4 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 3 | 8 | 4 | 4 | 4,750 | 1 | 3 | 4 | Alta |
| 5 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 6 | 4 | 3 | 6 | 4,750 | 1 | 2 | 4 | Média |
| 6 | MIN_M5 | Minutos jogados pelo time (média dos 5 jogos anteriores) | 8 | 17 | 6 | 5 | 9,000 | 0 | 1 | 3 | Baixa |
| 7 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 5 | 9 | 5 | 18 | 9,250 | 0 | 2 | 3 | Média |
| 8 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 12 | 10 | 10 | 7 | 9,750 | 0 | 0 | 3 | Baixa |
| 9 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 9 | 5 | 16 | 13 | 10,750 | 0 | 1 | 2 | Baixa |
| 10 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 11 | 6 | 18 | 8 | 10,750 | 0 | 0 | 2 | Baixa |
| 11 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 7 | 13 | 11 | 17 | 12,000 | 0 | 0 | 1 | Baixa |
| 12 | HOME | Jogo em casa | 13 | 18 | 9 | 9 | 12,250 | 0 | 0 | 2 | Baixa |
| 13 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 14 | 7 | 13 | 16 | 12,500 | 0 | 0 | 1 | Baixa |
| 14 | REST_DAYS | Dias de descanso | 16 | 16 | 8 | 12 | 13,000 | 0 | 0 | 1 | Baixa |
| 15 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 18 | 12 | 12 | 11 | 13,250 | 0 | 0 | 0 | Baixa |
| 16 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 10 | 14 | 15 | 15 | 13,500 | 0 | 0 | 1 | Baixa |
| 17 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 17 | 11 | 17 | 10 | 13,750 | 0 | 0 | 1 | Baixa |
| 18 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 15 | 15 | 14 | 14 | 14,500 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,105 | 0,041 | 5,368 | 0,064 |
| Top 3 | 3 | Random Forest | 0,429 | -0,040 | 5,663 | 0,469 |
| Top 5 | 5 | Regressão Linear | 0,134 | -0,055 | 5,327 | 0,188 |
| Top 5 | 5 | Random Forest | 0,469 | -0,065 | 5,638 | 0,534 |
| Top 10 | 10 | Regressão Linear | 0,384 | -24,354 | 18,221 | 24,737 |
| Top 10 | 10 | Random Forest | 0,565 | -0,021 | 5,502 | 0,587 |
| Todas as candidatas | 18 | Regressão Linear | 0,568 | -18,153 | 20,250 | 18,722 |
| Todas as candidatas | 18 | Random Forest | 0,575 | -0,058 | 5,578 | 0,633 |

---
## 17. New Orleans Pelicans — Alvo `FG3M` (Cestas de 3 convertidas) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `76` | **Candidatas:** `20` → `15` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| FG3_PCT | Vazamento de dados (data leakage) | FG3M = FG3_PCT × FG3A (com FG3A, FG3_PCT reconstrói o alvo) | \|r\| com o alvo = 0,808 | Removida antes da seleção: explicaria o alvo por construção, não por padrão de jogo. |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 93,4% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTM | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,910 | Removida; mantida FTA, que tem maior \|r\| com o alvo (0,293 contra 0,217). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FG3A` (0,630) · 2. `AST` (0,449) · 3. `PTS` (0,370) · 4. `FG_PCT` (0,299) · 5. `FTA` (-0,293) |
| Spearman | ρ de Spearman | 1. `FG3A` (0,579) · 2. `AST` (0,448) · 3. `PTS` (0,398) · 4. `FG_PCT` (0,386) · 5. `STL` (-0,275) |
| p-valor | β padronizado | 1. `PTS` (11,251) · 2. `FTA` (-5,016) · 3. `FT_PCT` (-2,086) · 4. `FGM` (-7,670) · 5. `FG3A` (0,199) |
| VIF | VIF inicial | 1. `FG3A` (3,418) · 2. `AST` (2,606) · 3. `FG_PCT` (205,816) · 4. `FTA` (8,642) · 5. `STL` (1,484) |
| MI | Informação Mútua (nats) | 1. `FG3A` (0,120) · 2. `FG_PCT` (0,099) · 3. `AST` (0,085) · 4. `STL` (0,074) · 5. `PTS` (0,053) |
| RF | Importância (MDI) | 1. `FG3A` (0,319) · 2. `FG_PCT` (0,151) · 3. `AST` (0,087) · 4. `PTS` (0,082) · 5. `STL` (0,058) |
| Permutation | Queda média no R² | 1. `FG3A` (0,337) · 2. `FG_PCT` (0,062) · 3. `AST` (0,040) · 4. `PTS` (0,021) · 5. `STL` (0,015) |
| LASSO | Coeficiente padronizado | 1. `PTS` (10,318) · 2. `FGM` (-8,071) · 3. `FTA` (-4,578) · 4. `FT_PCT` (-1,872) · 5. `FG3A` (0,399) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FG3A | Arremessos de 3 tentados | 1 | 1 | 1 | 5 | 2,000 | 3 | 4 | 4 | Alta |
| 2 | PTS | Pontos | 3 | 4 | 4 | 1 | 3,000 | 2 | 4 | 4 | Alta |
| 3 | FG_PCT | Aproveitamento nos arremessos de quadra | 4 | 2 | 2 | 7 | 3,750 | 2 | 3 | 4 | Alta |
| 4 | AST | Assistências | 2 | 3 | 3 | 10 | 4,500 | 3 | 3 | 4 | Alta |
| 5 | FTA | Lances livres tentados | 5 | 6 | 7 | 3 | 5,250 | 1 | 2 | 4 | Média |
| 6 | STL | Roubos de bola | 6 | 5 | 5 | 9 | 6,250 | 0 | 2 | 4 | Média |
| 7 | FGM | Arremessos de quadra convertidos | 7 | 11 | 12 | 2 | 8,000 | 1 | 1 | 2 | Baixa |
| 8 | FGA | Arremessos de quadra tentados | 14 | 7 | 6 | 6 | 8,250 | 0 | 0 | 3 | Baixa |
| 9 | FT_PCT | Aproveitamento nos lances livres | 8 | 9 | 15 | 4 | 9,000 | 0 | 1 | 3 | Baixa |
| 10 | REB | Rebotes | 12 | 10 | 10 | 8 | 10,000 | 0 | 0 | 3 | Baixa |
| 11 | PF | Faltas pessoais | 11 | 8 | 9 | 14 | 10,500 | 0 | 0 | 2 | Baixa |
| 12 | HOME | Jogo em casa | 9 | 15 | 8 | 11 | 10,750 | 0 | 0 | 2 | Baixa |
| 13 | REST_DAYS | Dias de descanso | 10 | 14 | 11 | 12 | 11,750 | 0 | 0 | 1 | Baixa |
| 14 | BLK | Tocos | 13 | 13 | 13 | 13 | 13,000 | 0 | 0 | 0 | Baixa |
| 15 | TOV | Erros (turnovers) | 15 | 12 | 14 | 15 | 14,000 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,595 | 0,390 | 1,990 | 0,204 |
| Top 3 | 3 | Random Forest | 0,682 | 0,296 | 2,184 | 0,386 |
| Top 5 | 5 | Regressão Linear | 0,634 | 0,349 | 2,121 | 0,285 |
| Top 5 | 5 | Random Forest | 0,740 | 0,274 | 2,294 | 0,466 |
| Top 10 | 10 | Regressão Linear | 0,980 | 0,913 | 0,690 | 0,068 |
| Top 10 | 10 | Random Forest | 0,775 | 0,262 | 2,304 | 0,513 |
| Todas as candidatas | 15 | Regressão Linear | 0,983 | 0,844 | 0,886 | 0,139 |
| Todas as candidatas | 15 | Random Forest | 0,780 | 0,256 | 2,300 | 0,524 |

---
## 18. New Orleans Pelicans — Alvo `FG3M` (Cestas de 3 convertidas) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `71` | **Candidatas:** `21` → `18` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| FTM_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,955 | Removida; mantida FTA_M5, que tem maior \|r\| com o alvo (0,178 contra 0,063). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FT_PCT_M5` (-0,303) · 2. `FGM_M5` (-0,290) · 3. `AST_M5` (-0,270) · 4. `FG_PCT_M5` (-0,269) · 5. `FG3_PCT_M5` (-0,227) |
| Spearman | ρ de Spearman | 1. `FT_PCT_M5` (-0,355) · 2. `AST_M5` (-0,237) · 3. `FTA_M5` (0,192) · 4. `FGM_M5` (-0,187) · 5. `PF_M5` (-0,187) |
| p-valor | β padronizado | 1. `TOV_M5` (-1,689) · 2. `BLK_M5` (1,081) · 3. `FG3_PCT_M5` (-4,199) · 4. `FGA_M5` (-6,267) · 5. `FG_PCT_M5` (-6,913) |
| VIF | VIF inicial | 1. `FT_PCT_M5` (24,272) · 2. `AST_M5` (4,218) · 3. `FG_PCT_M5` (393,726) · 4. `FG3_PCT_M5` (54,280) · 5. `FTA_M5` (197,607) |
| MI | Informação Mútua (nats) | 1. `BLK_M5` (0,065) · 2. `PF_M5` (0,041) · 3. `FG_PCT_M5` (0,040) · 4. `MIN_M5` (0,023) · 5. `HOME` (0,016) |
| RF | Importância (MDI) | 1. `FT_PCT_M5` (0,172) · 2. `FG_PCT_M5` (0,116) · 3. `FGM_M5` (0,079) · 4. `FTA_M5` (0,072) · 5. `PF_M5` (0,065) |
| Permutation | Queda média no R² | 1. `FT_PCT_M5` (0,137) · 2. `AST_M5` (0,022) · 3. `FG3_PCT_M5` (0,012) · 4. `FGA_M5` (0,006) · 5. `PF_M5` (0,004) |
| LASSO | Coeficiente padronizado | 1. `FT_PCT_M5` (0,000) · 2. `FGM_M5` (0,000) · 3. `AST_M5` (0,000) · 4. `FG3_PCT_M5` (0,000) · 5. `FTA_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 1 | 1 | 1 | 1 | 1,000 | 4 | 4 | 4 | Alta |
| 2 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 2 | 3 | 6 | 2 | 3,250 | 3 | 3 | 4 | Alta |
| 3 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 3 | 7 | 2 | 3 | 3,750 | 3 | 3 | 4 | Alta |
| 4 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 5 | 6 | 3 | 4 | 4,500 | 1 | 3 | 4 | Alta |
| 5 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 4 | 2 | 9 | 14 | 7,250 | 1 | 2 | 3 | Média |
| 6 | FTA_M5 | Lances livres tentados (média dos 5 jogos anteriores) | 7 | 4 | 18 | 5 | 8,500 | 0 | 2 | 3 | Média |
| 7 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 11 | 5 | 5 | 13 | 8,500 | 0 | 2 | 2 | Média |
| 8 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 8 | 8 | 12 | 7 | 8,750 | 0 | 0 | 3 | Baixa |
| 9 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 14 | 9 | 7 | 6 | 9,000 | 0 | 0 | 3 | Baixa |
| 10 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 16 | 11 | 4 | 8 | 9,750 | 0 | 1 | 2 | Baixa |
| 11 | HOME | Jogo em casa | 9 | 18 | 13 | 9 | 12,250 | 0 | 0 | 2 | Baixa |
| 12 | MIN_M5 | Minutos jogados pelo time (média dos 5 jogos anteriores) | 12 | 16 | 10 | 11 | 12,250 | 0 | 0 | 1 | Baixa |
| 13 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 15 | 12 | 11 | 12 | 12,500 | 0 | 0 | 0 | Baixa |
| 14 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 17 | 13 | 8 | 15 | 13,250 | 0 | 0 | 1 | Baixa |
| 15 | REST_DAYS | Dias de descanso | 13 | 17 | 14 | 10 | 13,500 | 0 | 0 | 1 | Baixa |
| 16 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 6 | 15 | 16 | 18 | 13,750 | 0 | 0 | 1 | Baixa |
| 17 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 10 | 14 | 17 | 16 | 14,250 | 0 | 0 | 1 | Baixa |
| 18 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 18 | 10 | 15 | 17 | 15,000 | 0 | 0 | 1 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,246 | -3,740 | 3,811 | 3,986 |
| Top 3 | 3 | Random Forest | 0,495 | -0,049 | 2,511 | 0,544 |
| Top 5 | 5 | Regressão Linear | 0,309 | -4,177 | 3,917 | 4,486 |
| Top 5 | 5 | Random Forest | 0,557 | -0,034 | 2,512 | 0,590 |
| Top 10 | 10 | Regressão Linear | 0,564 | -11,618 | 5,298 | 12,182 |
| Top 10 | 10 | Random Forest | 0,625 | -0,166 | 2,514 | 0,791 |
| Todas as candidatas | 18 | Regressão Linear | 0,629 | -24,744 | 8,167 | 25,374 |
| Todas as candidatas | 18 | Random Forest | 0,636 | -0,228 | 2,531 | 0,864 |

---
## 19. New Orleans Pelicans — Alvo `TOV` (Erros (turnovers)) — `mesmo_jogo`

- **Modo:** Explicativo — estatísticas do mesmo jogo | **Observações (`n`):** `76` | **Candidatas:** `20` → `16` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| DREB | Redundância exata (colinearidade perfeita) | REB = OREB + DREB | maior diferença \|REB − (OREB + DREB)\| = 0,000 | Removida; mantida REB, que resume as duas parcelas. |
| MIN | Baixa variabilidade | Valor mais frequente em mais de 90% das linhas | MIN = 240 em 93,4% dos jogos | Removida: quase constante, não ajuda a distinguir jogos. |
| FTA | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM, FTA)\| = 0,910 | Removida; mantida FTM, que tem maior \|r\| com o alvo (0,164 contra 0,151). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `FGA` (-0,351) · 2. `PTS` (-0,262) · 3. `STL` (0,258) · 4. `FGM` (-0,212) · 5. `FTM` (-0,164) |
| Spearman | ρ de Spearman | 1. `FGA` (-0,380) · 2. `STL` (0,258) · 3. `PTS` (-0,244) · 4. `FGM` (-0,236) · 5. `FTM` (-0,095) |
| p-valor | β padronizado | 1. `STL` (1,470) · 2. `REB` (1,482) · 3. `FTM` (-2,271) · 4. `FGA` (-5,500) · 5. `PF` (0,562) |
| VIF | VIF inicial | 1. `FGA` (110,308) · 2. `STL` (1,206) · 3. `FTM` (∞) · 4. `AST` (2,603) · 5. `REST_DAYS` (1,299) |
| MI | Informação Mútua (nats) | 1. `STL` (0,248) · 2. `AST` (0,123) · 3. `FG_PCT` (0,072) · 4. `FGA` (0,069) · 5. `FG3A` (0,026) |
| RF | Importância (MDI) | 1. `PTS` (0,147) · 2. `FGA` (0,147) · 3. `STL` (0,144) · 4. `FT_PCT` (0,081) · 5. `REB` (0,069) |
| Permutation | Queda média no R² | 1. `FGA` (0,071) · 2. `PTS` (0,068) · 3. `STL` (0,053) · 4. `FG3_PCT` (0,006) · 5. `FG_PCT` (0,005) |
| LASSO | Coeficiente padronizado | 1. `FGA` (-0,161) · 2. `STL` (0,000) · 3. `FTM` (0,000) · 4. `PTS` (0,000) · 5. `REB` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FGA | Arremessos de quadra tentados | 1 | 2 | 1 | 1 | 1,250 | 4 | 4 | 4 | Alta |
| 2 | PTS | Pontos | 2 | 1 | 2 | 4 | 2,250 | 3 | 4 | 4 | Alta |
| 3 | STL | Roubos de bola | 3 | 3 | 3 | 2 | 2,750 | 4 | 4 | 4 | Alta |
| 4 | REB | Rebotes | 11 | 5 | 6 | 5 | 6,750 | 0 | 2 | 3 | Média |
| 5 | FTM | Lances livres convertidos | 5 | 8 | 14 | 3 | 7,500 | 1 | 2 | 3 | Média |
| 6 | FT_PCT | Aproveitamento nos lances livres | 8 | 4 | 10 | 8 | 7,500 | 0 | 1 | 4 | Baixa |
| 7 | FG_PCT | Aproveitamento nos arremessos de quadra | 14 | 6 | 5 | 11 | 9,000 | 0 | 1 | 2 | Baixa |
| 8 | PF | Faltas pessoais | 9 | 7 | 16 | 6 | 9,500 | 0 | 0 | 3 | Baixa |
| 9 | FG3_PCT | Aproveitamento nos arremessos de 3 | 10 | 13 | 4 | 12 | 9,750 | 0 | 1 | 2 | Baixa |
| 10 | REST_DAYS | Dias de descanso | 7 | 16 | 9 | 9 | 10,250 | 0 | 0 | 3 | Baixa |
| 11 | FGM | Arremessos de quadra convertidos | 4 | 12 | 11 | 15 | 10,500 | 0 | 1 | 1 | Baixa |
| 12 | AST | Assistências | 6 | 9 | 13 | 14 | 10,500 | 0 | 0 | 2 | Baixa |
| 13 | BLK | Tocos | 15 | 14 | 7 | 7 | 10,750 | 0 | 0 | 2 | Baixa |
| 14 | FG3M | Cestas de 3 convertidas | 12 | 10 | 8 | 16 | 11,500 | 0 | 0 | 2 | Baixa |
| 15 | HOME | Jogo em casa | 13 | 15 | 12 | 10 | 12,500 | 0 | 0 | 1 | Baixa |
| 16 | FG3A | Arremessos de 3 tentados | 16 | 11 | 15 | 13 | 13,750 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,362 | -0,181 | 2,662 | 0,543 |
| Top 3 | 3 | Random Forest | 0,583 | -0,319 | 2,819 | 0,901 |
| Top 5 | 5 | Regressão Linear | 0,482 | -0,023 | 2,503 | 0,505 |
| Top 5 | 5 | Random Forest | 0,648 | -0,341 | 2,854 | 0,989 |
| Top 10 | 10 | Regressão Linear | 0,557 | -0,831 | 3,070 | 1,387 |
| Top 10 | 10 | Random Forest | 0,691 | -0,441 | 2,997 | 1,133 |
| Todas as candidatas | 16 | Regressão Linear | 0,664 | -3722,780 | 49,818 | 3723,443 |
| Todas as candidatas | 16 | Random Forest | 0,704 | -0,543 | 3,076 | 1,247 |

---
## 20. New Orleans Pelicans — Alvo `TOV` (Erros (turnovers)) — `proximo_jogo`

- **Modo:** Preditivo — médias dos jogos anteriores | **Observações (`n`):** `71` | **Candidatas:** `21` → `18` após tratamento

### Variáveis removidas no tratamento (`diagnose.removed`)

| Variável | Problema | Regra/critério | Valor observado | Tratamento |
| --- | --- | --- | --- | --- |
| OREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| DREB_M5 | Redundância exata (colinearidade perfeita) | REB_M5 = OREB_M5 + DREB_M5 | maior diferença \|REB_M5 − (OREB_M5 + DREB_M5)\| = 0,000 | Removida; mantida REB_M5, que resume as duas parcelas. |
| FTA_M5 | Redundância (variáveis quase duplicadas) | \|r de Pearson\| ≥ 0,90 entre duas candidatas | \|r(FTM_M5, FTA_M5)\| = 0,955 | Removida; mantida FTM_M5, que tem maior \|r\| com o alvo (0,072 contra 0,055). |

### Top 5 por técnica (8 métodos)

| Método | Métrica | Top 5 (posição, código e valor) |
| --- | --- | --- |
| Pearson | r de Pearson | 1. `STL_M5` (-0,174) · 2. `FG3A_M5` (0,169) · 3. `FG3M_M5` (0,156) · 4. `TOV_M5` (0,143) · 5. `PF_M5` (0,120) |
| Spearman | ρ de Spearman | 1. `FG3M_M5` (0,198) · 2. `TOV_M5` (0,169) · 3. `STL_M5` (-0,155) · 4. `FG3A_M5` (0,149) · 5. `BLK_M5` (0,125) |
| p-valor | β padronizado | 1. `REB_M5` (-2,506) · 2. `AST_M5` (-1,887) · 3. `MIN_M5` (-1,577) · 4. `STL_M5` (-0,448) · 5. `FG3A_M5` (3,258) |
| VIF | VIF inicial | 1. `STL_M5` (1,823) · 2. `FG3A_M5` (104,961) · 3. `TOV_M5` (3,448) · 4. `PF_M5` (1,955) · 5. `REB_M5` (4,541) |
| MI | Informação Mútua (nats) | 1. `REB_M5` (0,155) · 2. `MIN_M5` (0,144) · 3. `FG_PCT_M5` (0,131) · 4. `BLK_M5` (0,107) · 5. `PTS_M5` (0,083) |
| RF | Importância (MDI) | 1. `REB_M5` (0,113) · 2. `BLK_M5` (0,097) · 3. `PTS_M5` (0,091) · 4. `FTM_M5` (0,080) · 5. `FG3M_M5` (0,074) |
| Permutation | Queda média no R² | 1. `PTS_M5` (0,024) · 2. `FGA_M5` (0,012) · 3. `TOV_M5` (0,004) · 4. `MIN_M5` (-0,001) · 5. `FGM_M5` (-0,003) |
| LASSO | Coeficiente padronizado | 1. `FG3A_M5` (0,000) · 2. `STL_M5` (0,000) · 3. `TOV_M5` (0,000) · 4. `PF_M5` (0,000) · 5. `FGM_M5` (0,000) |

### Ranking híbrido (`DEFAULT_HYBRID = ['pearson', 'random_forest', 'permutation', 'lasso']`)

| Posição híbrida | Variável | Nome | Pearson | RF | Permutation | LASSO | Posição média | Vezes no Top 3 | Vezes no Top 5 | Vezes no Top 10 | Consistência |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | TOV_M5 | Erros (turnovers) (média dos 5 jogos anteriores) | 4 | 8 | 3 | 3 | 4,500 | 2 | 3 | 4 | Alta |
| 2 | FG3A_M5 | Arremessos de 3 tentados (média dos 5 jogos anteriores) | 2 | 7 | 17 | 1 | 6,750 | 2 | 2 | 3 | Média |
| 3 | PTS_M5 | Pontos (média dos 5 jogos anteriores) | 13 | 3 | 1 | 10 | 6,750 | 2 | 2 | 3 | Média |
| 4 | STL_M5 | Roubos de bola (média dos 5 jogos anteriores) | 1 | 12 | 13 | 2 | 7,000 | 2 | 2 | 2 | Média |
| 5 | REB_M5 | Rebotes (média dos 5 jogos anteriores) | 6 | 1 | 15 | 6 | 7,000 | 1 | 1 | 3 | Baixa |
| 6 | PF_M5 | Faltas pessoais (média dos 5 jogos anteriores) | 5 | 13 | 7 | 4 | 7,250 | 0 | 2 | 3 | Média |
| 7 | FGM_M5 | Arremessos de quadra convertidos (média dos 5 jogos anteriores) | 11 | 10 | 5 | 5 | 7,750 | 0 | 2 | 3 | Média |
| 8 | FGA_M5 | Arremessos de quadra tentados (média dos 5 jogos anteriores) | 15 | 9 | 2 | 9 | 8,750 | 1 | 1 | 3 | Baixa |
| 9 | FT_PCT_M5 | Aproveitamento nos lances livres (média dos 5 jogos anteriores) | 7 | 6 | 11 | 12 | 9,000 | 0 | 0 | 2 | Baixa |
| 10 | MIN_M5 | Minutos jogados pelo time (média dos 5 jogos anteriores) | 10 | 17 | 4 | 7 | 9,500 | 0 | 1 | 3 | Baixa |
| 11 | FG3M_M5 | Cestas de 3 convertidas (média dos 5 jogos anteriores) | 3 | 5 | 16 | 15 | 9,750 | 1 | 2 | 2 | Média |
| 12 | BLK_M5 | Tocos (média dos 5 jogos anteriores) | 8 | 2 | 18 | 13 | 10,250 | 1 | 1 | 2 | Baixa |
| 13 | REST_DAYS | Dias de descanso | 9 | 18 | 6 | 11 | 11,000 | 0 | 0 | 2 | Baixa |
| 14 | FTM_M5 | Lances livres convertidos (média dos 5 jogos anteriores) | 12 | 4 | 14 | 18 | 12,000 | 0 | 1 | 1 | Baixa |
| 15 | AST_M5 | Assistências (média dos 5 jogos anteriores) | 16 | 14 | 10 | 8 | 12,000 | 0 | 0 | 2 | Baixa |
| 16 | FG_PCT_M5 | Aproveitamento nos arremessos de quadra (média dos 5 jogos anteriores) | 14 | 11 | 8 | 17 | 12,500 | 0 | 0 | 1 | Baixa |
| 17 | HOME | Jogo em casa | 18 | 16 | 9 | 14 | 14,250 | 0 | 0 | 1 | Baixa |
| 18 | FG3_PCT_M5 | Aproveitamento nos arremessos de 3 (média dos 5 jogos anteriores) | 17 | 15 | 12 | 16 | 15,000 | 0 | 0 | 0 | Baixa |

### Validação cronológica dos subconjuntos (`evaluate_subsets`)

| Conjunto | Nº de variáveis | Modelo | R² treino | R² validação | MAE validação | Diferença treino − validação |
| --- | --- | --- | --- | --- | --- | --- |
| Top 3 | 3 | Regressão Linear | 0,157 | -0,440 | 2,947 | 0,597 |
| Top 3 | 3 | Random Forest | 0,414 | -0,520 | 3,069 | 0,934 |
| Top 5 | 5 | Regressão Linear | 0,204 | -0,676 | 3,089 | 0,880 |
| Top 5 | 5 | Random Forest | 0,505 | -0,554 | 3,164 | 1,060 |
| Top 10 | 10 | Regressão Linear | 0,496 | -3,956 | 5,170 | 4,451 |
| Top 10 | 10 | Random Forest | 0,618 | -0,738 | 3,234 | 1,356 |
| Todas as candidatas | 18 | Regressão Linear | 0,664 | -31,906 | 9,885 | 32,570 |
| Todas as candidatas | 18 | Random Forest | 0,623 | -0,703 | 3,147 | 1,326 |
