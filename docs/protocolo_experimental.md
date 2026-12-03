# Protocolo experimental — ASD Screening: Feature Importance

Protocolo aprovado na etapa 4.

## 1. Dados

Preservar inicialmente os 4.068 registros consolidados, inclusive aqueles com atributos idênticos e rótulos divergentes. O modelo completo usará os 14 preditores originais, A1–A10, idade, gênero, etnia e histórico de icterícia. A variável-alvo é `ASD_label`, com `YES` como classe positiva. Usar `age_group` para estratificação e análises por faixa etária, mantendo-o fora do conjunto inicial de preditores. `df_clean_experimental` permanece como cópia exploratória.

## 2. Divisão experimental

- Aplicar `StratifiedGroupKFold` com cinco divisões, `shuffle=True` e `random_state=42` à base completa. Reservar o conjunto de teste da primeira divisão (aproximadamente 20%) e usar os demais registros como desenvolvimento (aproximadamente 80%).
- Criar cinco novas dobras com `StratifiedGroupKFold` exclusivamente no desenvolvimento, com `shuffle=True` e `random_state=42`.
- Na divisão inicial e nas dobras, buscar estratificação conjunta por `ASD_label` e `age_group`. Se ela for inviável, estratificar somente por `ASD_label` e verificar a representatividade das faixas etárias nas partições resultantes.
- Em todos os casos, manter juntos os registros com os mesmos 14 preditores originais, independentemente do rótulo e da faixa etária. Verificar programaticamente a ausência de grupos em comum entre desenvolvimento e teste e entre treino e validação em cada dobra.
- Reutilizar as mesmas partições de desenvolvimento, teste e validação cruzada nos experimentos.

## 3. Pré-processamento

Preservar os dados originais e tratar os marcadores de etnia desconhecida como `unknown`. Usar pipelines para manter a consistência e ajustar transformações exclusivamente no treino de cada divisão. Os detalhes das transformações serão definidos na etapa 5.

## 4. Baselines e modelos

Usar `DummyClassifier` com estratégia `most_frequent` e uma regra baseada na soma de A1–A10. Ajustar eventuais limiares exclusivamente no treino de cada divisão. Considerar a soma ≥ 7 como referência exploratória.

Comparar regressão logística e Random Forest. A equipe descartou SVM para reduzir a complexidade e o custo experimental.

## 5. Métricas

Usar o F1-score de `YES` como métrica principal. Como média harmônica de precisão e recall, F1 penaliza valores baixos em qualquer uma das duas medidas e evidencia o desempenho na classe positiva. Isso é relevante especialmente entre adultos, em que `YES` correspondeu a 26,09% dos registros na EDA.

Reportar accuracy, precision, recall, specificity, AUC-ROC e matriz de confusão. Apresentar média e desvio-padrão das métricas na validação cruzada, com resultados globais e por faixa etária.

Nos resultados de validação cruzada, o `std_test_score` do Grid Search usa desvio-padrão populacional (`ddof=0`, divisor 5 para cinco dobras). As tabelas comparativas de métricas usam desvio-padrão amostral (`ddof=1`, divisor 4 para cinco dobras). Por isso, os desvios-padrão podem diferir mesmo quando os cinco escores e a média são iguais. [Resumo do Grid Search](../result/tables/training_grid_summary.csv) · [Comparação de métricas](../result/tables/training_comparison.csv)

## 6. Otimização de hiperparâmetros

Usar Grid Search de tamanho moderado, considerando o prazo do projeto. Selecionar configurações pelo F1-score médio na validação cruzada do desenvolvimento. Investigar `C` e `class_weight` na regressão logística e `n_estimators`, `max_depth`, `min_samples_leaf` e outros parâmetros relevantes no Random Forest. Definir os valores específicos na etapa de otimização.

## 7. Importância dos atributos

Aplicar as cinco técnicas no nível dos atributos originais, seguindo as regras abaixo. Investigar a importância por faixa etária inicialmente com os modelos globais.

| Técnica | Procedimento por atributo original |
|---|---|
| Permutation Importance | Permutar o atributo original antes da codificação. |
| Coeficientes da regressão logística | Calcular a norma L2 dos coeficientes associados ao atributo. |
| Redução de impureza no Random Forest | Somar as importâncias das colunas correspondentes. |
| SHAP | Somar as contribuições com seus sinais por atributo e registro e calcular a média dos valores absolutos dessas somas. |
| Ablação (Drop-column) | Remover integralmente o atributo original. |

A escala das entradas afeta a comparação da magnitude dos coeficientes. A quantidade de categorias e a codificação podem influenciar a norma L2, a soma das importâncias por impureza e a distribuição das contribuições SHAP. Na agregação SHAP, contribuições de sinais opostos podem se cancelar dentro do mesmo registro. A permutação pode desfazer dependências entre atributos. A correlação entre atributos também pode repartir ou concentrar importância e reduzir o efeito da ablação quando outros atributos retêm informação semelhante. As magnitudes devem ser interpretadas na escala de cada técnica.

## 8. Redução de atributos

Comparar o modelo completo de 14 atributos, o modelo sem `ethnicity`, o modelo com apenas A1–A10, os subconjuntos Top 8, Top 6 e Top 4 e a ablação individual. Para os subconjuntos Top-K, construir rankings específicos de cada modelo por Permutation Importance, usando o F1-score da classe `YES` como métrica de referência. Em cada dobra da validação cruzada, obter o ranking exclusivamente no treinamento, com uma subdivisão interna que preserve os grupos. A validação externa da dobra fica reservada para avaliar o subconjunto selecionado. O teste permanece reservado para a avaliação final.

Para H3, considerar pequena uma redução absoluta de até 0,02 no F1-score médio em relação ao modelo completo correspondente. Avaliar os efeitos sobre recall e desempenho por faixa etária. O limite é um critério operacional exploratório e é insuficiente para demonstrar equivalência estatística.

## 9. Hipóteses

- **H1** — Modelos supervisionados de classificação apresentam desempenho superior ao baseline.
- **H2** — Diferentes técnicas de avaliação da importância dos atributos apresentam concordância entre seus rankings.
- **H3** — É possível reduzir o número de atributos utilizados pelos classificadores com pequena perda de desempenho.
- **H4** — A importância dos atributos varia entre as faixas etárias.

- **H1** — Comparar o F1-score de cada modelo com o do `DummyClassifier`. Superar a regra de pontuação conta como evidência adicional. Reportar cada comparação, inclusive quando o modelo empatar ou tiver F1-score inferior.
- **H2** — Comparar os rankings pela correlação de Spearman. Usar as faixas descritivas de concordância positiva fraca (`0 ≤ ρ < 0,30`), moderada (`0,30 ≤ ρ < 0,70`) e forte (`0,70 ≤ ρ ≤ 1`). O valor zero marca ausência de correlação. Valores negativos indicam discordância na ordenação. Essas faixas são descritivas e não estabelecem significância estatística.
- **H3** — Aplicar o limite de perda absoluta de 0,02 no F1-score médio da seção 8 e avaliar recall e desempenho por faixa etária.
- **H4** — Comparar rankings e magnitudes de importância entre faixas etárias. Usar Spearman para os rankings e considerar a variabilidade entre dobras e as limitações identificadas na EDA.

Esses critérios foram definidos antes da análise. As evidências observadas estão na [síntese de resultados](#11-resultados-observados).

## 10. Avaliação final e limitações

Usar o teste reservado após concluir a seleção. Manter fixos os modelos, atributos e limiares diante dos resultados de teste. A EDA examinou a base completa antes da divisão, o que limita a independência da avaliação posterior. O protocolo não prevê validação cruzada aninhada para a otimização de hiperparâmetros. O uso das métricas de validação nessa seleção pode produzir estimativas otimistas. A subdivisão interna prevista para Top-K é específica da seleção de atributos e mantém a validação externa da dobra reservada para avaliação.

Considerar possíveis vieses demográficos e efeitos dos registros repetidos. A regra de soma ≥ 7 concordou com 100% dos rótulos entre adultos na EDA. A previsão do rótulo fornecido pelo dataset é uma tarefa de triagem, cuja relação com eventual confirmação diagnóstica independente permanece por verificar.

Verificar a licença e suas condições de uso, a origem dos rótulos e a equivalência das perguntas entre faixas etárias.

### Decisão da etapa 15 antes da avaliação no teste

A equipe aprovou como modelo final o Random Forest completo otimizado, com A1–A10, `Age`, `gender`, `ethnicity` e `jaundice`. Nas cinco dobras de desenvolvimento, esse modelo obteve as maiores médias de F1 (0,9364), ROC-AUC (0,9836) e recall (0,9362) entre os candidatos comparados do protocolo principal. As reduções avaliadas não ofereceram benefício suficiente para justificar as perdas de desempenho observadas.

A configuração fica congelada antes da avaliação no teste. O RF usa 200 árvores, profundidade máxima 20, mínimo de um registro por folha, pesos de classe balanceados, semente 42 e os demais parâmetros da configuração aprovada. O pré-processamento é o mesmo do RF otimizado, e a decisão de classe usa `predict`. O ajuste único usa os 3.254 registros de desenvolvimento. O teste de 814 registros serve exclusivamente à avaliação final. É proibido mudar a escolha, os atributos, os hiperparâmetros ou o limiar com base no teste.

A escolha atende ao objetivo acadêmico de classificar os rótulos do dataset. A auditoria deixou em aberto a possível circularidade do rótulo, a influência de atalhos demográficos, o efeito da proximidade de perfis e a generalização para outras amostras. A origem operacional do rótulo e a equivalência das perguntas entre faixas permanecem incertas. O desempenho mede a reprodução do rótulo de triagem e não estabelece validade diagnóstica clínica.

## 11. Resultados observados

- **H1.** As quatro configurações supervisionadas superaram o `DummyClassifier` no F1 de `YES` em todas as cinco dobras de desenvolvimento. A comparação é interna, com hiperparâmetros escolhidos nas mesmas dobras. [Métricas por dobra](../result/tables/training_metrics_by_fold.csv)
- **H2.** Entre as oito correlações globais de Spearman, cinco foram fortes e três moderadas pelos critérios descritivos do protocolo. Essas categorias descrevem a concordância observada. [Correlações globais](../result/tables/ranking_comparison_global_correlations.csv)
- **H3.** A Regressão Logística Top‑6 usou seis dos 14 atributos e teve perda média pareada de F1 de 0,0120. Entre adultos, a perda média foi de 0,0621. Nenhum Top‑K do Random Forest ficou dentro do limite de 0,02. A evidência favorável à redução depende do modelo, do subconjunto e da faixa etária. [Diferenças globais de ablação](../result/tables/ablation_paired_delta_summary.csv) · [Diferenças por faixa etária](../result/tables/ablation_age_paired_delta_summary.csv)
- **H4.** Adolescentes e adultos formaram o par com menor concordância agregada nas quatro combinações de modelo e técnica analisadas. A comparação entre faixas é descritiva e considera a composição da amostra, a variabilidade entre dobras e a equivalência ainda incerta das perguntas. [Correlações entre faixas](../result/tables/ranking_comparison_age_correlations.csv)

Nas auditorias exploratórias, feitas apenas no desenvolvimento, a reprodução OOF coincidiu nas 6.508 classes e probabilidades dos dois modelos otimizados. O controle negativo com dez sementes obteve ROC-AUC médio próximo de 0,5. A auditoria de perfis reduzidos encontrou sobreposição em 35,06% dos registros de validação nas dobras originais. Agrupar pelo perfil reduzido eliminou a sobreposição e o ROC-AUC OOF do Random Forest com soma e quatro atributos demográficos e clínicos passou de 0,994440 para 0,991715. As novas dobras também redistribuíram os registros entre treino e validação, o que impede atribuir toda a diferença à sobreposição. [Auditoria OOF e controle negativo](../result/tables/audit_observations.json) · [Sobreposição](../result/tables/audit_reduced_profiles_official_overlap_summary.csv) · [Diferenças nas métricas](../result/tables/audit_reduced_profiles_metric_deltas.csv)
