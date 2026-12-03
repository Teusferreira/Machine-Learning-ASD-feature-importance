# Acompanhamento do projeto — ASD Screening: Feature Importance

Última atualização: 03/12/2026.

## 1. Progresso geral

- Total de etapas: 18.
- Etapas concluídas do projeto acadêmico: 17/18.
- Configuração do Codex: concluída (8/8).
- EDA: 13/13 atividades concluídas (100%).
- Protocolo experimental: 6/6 atividades concluídas (100%).
- Pré-processamento: 5/5 atividades concluídas (100%).
- Progresso por quantidade de etapas: 94,4%.
- Próxima etapa: 18 — Artigo, documentação e vídeo.
- Prazo de entrega: 03/12/2026.

O percentual representa a quantidade de etapas concluídas, não o esforço ou o tempo necessário para finalizar o projeto.

## 2. Acompanhamento das etapas

- [x] 1. Formulação do problema e compreensão inicial do dataset.
- [x] 2. Configuração do ambiente e repositório.
- [x] 3. Análise exploratória dos dados, incluindo versionamento.
- [x] 4. Definição do protocolo experimental.
- [x] 5. Pré-processamento.
- [x] 6. Treinamento dos modelos.
- [x] 7. Otimização de hiperparâmetros.
- [x] 8. Comparação dos modelos em validação.
- [x] 9. Permutation Importance.
- [x] 10. Coeficientes da regressão logística.
- [x] 11. Importância por redução de impureza.
- [x] 12. SHAP.
- [x] 13. Comparação dos rankings de importância.
- [x] 14. Ablação e redução de atributos.
- [x] 15. Seleção e avaliação final.
- [x] 16. Persistência do modelo.
- [x] 17. Desenvolvimento da aplicação.
- [ ] 18. Artigo, documentação e vídeo.

## 3. Etapa 1 — Formulação do problema

Status: concluída quanto à formulação inicial.

### Atividades realizadas

- Definição do objetivo geral.
- Identificação da variável-alvo e dos atributos.
- Formulação das quatro hipóteses.
- Seleção preliminar dos classificadores.
- Identificação das cinco técnicas de importância dos atributos.
- Definição preliminar das métricas.
- Identificação da fonte do dataset.

As decisões científicas estão registradas no `docs/planejamento.md`.

A verificação formal da licença, da origem do rótulo e da equivalência das perguntas permanece pendente.

## 4. Etapa 2 — Configuração do ambiente

Status: concluída.

### Atividades realizadas

- Criação da estrutura do repositório.
- Configuração do ambiente virtual `.venv`.
- Configuração do Python 3.12.4.
- Instalação das dependências.
- Criação do `requirements.txt`.
- Criação do `requirements-lock.txt`.
- Download dos três datasets.
- Verificação das colunas.
- Criação da variável `age_group`.
- Consolidação dos datasets.
- Criação do notebook `notebooks/01_exploratory_analysis.ipynb`.
- Criação do README.
- Configuração do Git e GitHub.
- Realização do commit inicial e sincronização com o repositório remoto.

### Versões verificadas

| Ferramenta | Versão |
|---|---|
| Python | 3.12.4 |
| pandas | 3.1.1 |
| NumPy | 2.5.5 |
| scikit-learn | 1.9.1 |
| SHAP | 0.54.1 |

## 5. Etapa 3 — Análise exploratória dos dados

Status: concluída, incluindo commit e push conforme informado pelo usuário.

Notebook: `notebooks/01_exploratory_analysis.ipynb`.

### 3.1. Análise descritiva geral

Status: concluída.

- [x] Inspeção das dimensões.
- [x] Inspeção dos tipos de dados.
- [x] Estatísticas descritivas.
- [x] Contagem de valores únicos.
- [x] Identificação das classes da variável-alvo.

Resultados observados:

- 4.068 registros.
- 16 colunas após a consolidação.
- Atributos A1–A10 com valores binários.
- Idades observadas entre 1 e 64 anos.
- Classes YES e NO.

Distribuição inicial por faixa etária:

| Grupo | Registros |
|---|---:|
| Crianças | 2514 |
| Adolescentes | 818 |
| Adultos | 736 |
| Total | 4068 |

### 3.2. Distribuição da variável-alvo

Status: concluída.

Na base consolidada antes da limpeza, foram observados 2.135 registros YES (52,48%) e 1.933 NO (47,52%). O gráfico foi gerado, salvo em `result/figures/target_distribution.png` e interpretado no notebook. A amostra consolidada apresenta leve predominância de YES. O equilíbrio observado no total não implica equilíbrio em cada faixa etária.

### 3.3. Valores ausentes

Status: concluída na EDA. O pré-processamento permanece provisório.

- Foram identificados 139 registros com etnia desconhecida (3,42%), representados por `?` na base original.
- Crianças: 40 (1,59%). Adolescentes: 6 (0,73%). Adultos: 93 (12,64%).
- Decisão provisória: preservar os registros e utilizar a categoria `unknown`. O notebook contém um preenchimento experimental.
- Investigar posteriormente a exclusão de `ethnicity` por ablação.

### 3.4. Registros duplicados

Status: concluída na EDA. A estratégia definitiva permanece pendente.

- Foram identificadas 1.105 ocorrências duplicadas (27,16%), contando as repetições além da primeira ocorrência de cada linha idêntica.
- Crianças: 671 (26,69%). Adolescentes: 423 (51,71%). Adultos: 11 (1,49%).
- Classe NO: 640 ocorrências duplicadas. Classe YES: 465.
- Foram identificados 13 grupos com atributos idênticos e rótulos divergentes, envolvendo 176 registros. A checagem salva incluiu `age_group` e excluiu `ASD_label` da chave de agrupamento.
- Decisão da etapa 4: preservar todos os registros e manter juntos os registros com os mesmos 14 preditores, independentemente do rótulo. A regra vale para a divisão experimental e a validação cruzada. As partições agrupadas foram geradas no notebook de pré-processamento e verificadas.
- Considerar uma análise de sensibilidade com e sem duplicatas.
- A execução integral confirmou `df` com 4.068 registros e 16 colunas. A remoção de 1.105 duplicatas ocorreu exclusivamente na cópia `df_clean_experimental`, que ficou com 2.963 registros e 16 colunas.

### 3.5. Validação dos dados e outliers

Status: concluída.

- A1–A10 apresentam exclusivamente valores binários. As variáveis categóricas foram inspecionadas.
- Intervalos etários observados: crianças de 1 a 11 anos, adolescentes de 12 a 16 anos e adultos de 17 a 64 anos.
- O critério do intervalo interquartil (IQR), aplicado por faixa etária, sinalizou 208 idades: 192 adolescentes, 16 adultos e nenhuma criança.
- Entre adolescentes, o primeiro e o terceiro quartis são ambos de 14 anos. Com IQR zero, o critério sinaliza todas as idades diferentes de 14 nesse grupo.
- Recomendação registrada no notebook: preservar todas as idades.

### 3.6. Análise univariada

Status: concluída.

- Foram gerados e interpretados histogramas de idade por faixa etária e gráficos das respostas A1–A10, de gênero, de etnia e de icterícia.
- Foram identificadas diferenças de representatividade e concentração de valores. Nenhum atributo apresentou distribuição constante.

### 3.7. Análise bivariada

Status: concluída.

- Foram investigadas as relações de todos os atributos originais com `ASD_label`.
- Entre A1–A10, A9 e A6 apresentaram os maiores contrastes na proporção de YES entre as respostas 0 e 1 (54,82 e 53,28 pontos percentuais). A10 apresentou o menor (17,57 pontos percentuais).
- Idade média: 8,71 anos para YES e 13,48 anos para NO.
- Proporção de YES por gênero: 60,47% na categoria masculina e 35,81% na feminina.
- As proporções de YES variaram entre categorias de etnia. Entre os registros com etnia desconhecida, a proporção foi de 16,55%.
- Icterícia: diferença de 12,17 pontos percentuais na proporção de YES entre registros com e sem histórico.
- As associações observadas são descritivas. Elas não demonstram causalidade nem determinam diretamente a importância preditiva.

### 3.8. Correlações e redundâncias

Status: concluída.

- Os 45 pares de perguntas tiveram correlação de Pearson positiva na base consolidada. A maior foi A3–A4 (0,57), abaixo do limiar exploratório de 0,70.
- A10 apresentou as menores correlações com as demais perguntas. Entre adolescentes, A5–A6 e A3–A4 ultrapassaram 0,70.
- A redundância preditiva permanece como questão para a ablação.

### 3.9. Análise por faixa etária

Status: concluída.

- Proporção da classe YES: 59,94% nas crianças, 53,30% nos adolescentes e 26,09% nos adultos.
- A9 teve o maior contraste de proporções de YES entre as respostas 0 e 1 em crianças e adultos. A5 teve o maior contraste entre adolescentes.
- A associação com gênero inverteu a direção no grupo adulto. As diferenças de composição e a equivalência ainda não verificada das perguntas limitam a interpretação.

### 3.10. Investigação da possível regra de classificação

Status: concluída quanto à exploração.

- A soma de A1–A10 superior a 7 teve concordância global de 67,01%. Entre os limiares testados, a soma maior ou igual a 4 teve a maior concordância global (81,07%).
- A soma maior ou igual a 7 teve 76,33% de concordância global e 100% nos 736 adultos. Nenhum limiar testado reproduziu todos os rótulos de crianças ou adolescentes.
- A avaliação usou a base completa. A origem dos rótulos e a avaliação de regras como baselines adicionais permanecem pendentes.

### 3.11. Consolidação dos resultados exploratórios

Status: concluída.

- A seção 2.11 do notebook reúne os resultados da EDA e suas implicações para as quatro hipóteses, que permanecem em aberto.

### 3.12. Revisão metodológica

Status: concluída.

- Após reiniciar o kernel, o usuário executou o notebook integralmente. As 75 células de código têm contadores consecutivos e as saídas salvas não contêm erros.
- A checagem final de preservação passou. `df` manteve 4.068 registros e 16 colunas, e `df_clean_experimental` terminou com 2.963 registros e 16 colunas.
- Os 18 gráficos esperados estão em `result/figures/`. O arquivo `age_boxplot.png` foi conferido visualmente e exibe a distribuição de idade das três faixas etárias.

### 3.13. Versionamento final da EDA

Status: concluída. Commit e push registrados conforme informado pelo usuário.

## 6. Questões metodológicas identificadas

- A remoção de duplicatas pode alterar a representatividade dos grupos.
- Não existe identificação individual conhecida que permita afirmar que registros idênticos representam a mesma pessoa.
- Investigar a origem dos rótulos e avaliar regras de pontuação como baselines adicionais.
- Considerar a limitação da EDA sobre a base completa antes da divisão experimental.
- As perguntas dos questionários podem apresentar diferenças semânticas entre faixas etárias.
- A licença do dataset ainda precisa ser formalmente verificada.
- Reutilizar as partições agrupadas e verificadas nas etapas experimentais.
- Manter as demais pendências metodológicas registradas no `docs/planejamento.md`.
- O tratamento definitivo dos dados será estabelecido após investigação e aprovação da equipe.
- H1 tem evidências favoráveis na validação interna. As hipóteses permanecem sem conclusão definitiva.

## 7. Configuração do Codex

Status: concluída (8/8).

- [x] Instalação da extensão.
- [x] Autenticação.
- [x] Verificação de acesso ao repositório.
- [x] Verificação das permissões.
- [x] Criação e validação do `AGENTS.md`.
- [x] Documentação do planejamento.
- [x] Criação e conferência do documento de progresso.
- [x] Teste de funcionamento seguindo as instruções do projeto.

## 8. Etapa 4 e próxima etapa prevista

A etapa 4 está concluída (6/6). O [protocolo experimental](protocolo_experimental.md) incorpora as decisões aprovadas sobre divisões agrupadas, interpretação das hipóteses, seleção Top-K e agregação de importância por atributo original.

### Etapa 5 — Pré-processamento

Status: concluída (5/5).

- O [notebook de pré-processamento](../notebooks/02_preprocessing.ipynb) prepara a base com 4.068 registros, define as partições e dobras agrupadas e verifica sua integridade.
- O módulo `src/preprocessing.py` contém as transformações reutilizáveis. A demonstração ajusta os preprocessadores exclusivamente no treino da primeira dobra e aplica as mesmas transformações à validação.
- As partições preservaram os 4.068 registros e 2.950 grupos. A divisão inicial produziu 3.254 registros de desenvolvimento e 814 de teste. A estratificação por classe e faixa etária foi usada na divisão inicial e nas cinco dobras, sem sobreposição de registros ou grupos.
- Na primeira dobra, os dois pipelines produziram 27 atributos numéricos e finitos, com 2.603 registros de treino e 651 de validação. `Age` foi padronizada com ajuste no treino para a regressão logística e preservada na escala original para o Random Forest.
- O CSV de partições e o JSON de metadados foram conferidos com os hashes dos três CSVs originais e com a reprodução independente das divisões aprovadas.

### Etapas 6 a 8 — Treinamento, otimização e comparação

Status: concluídas. Resultados analisados e aprovados pelo usuário.

- O [notebook de treinamento](../notebooks/03_model_training.ipynb) e o módulo `src/model_evaluation.py` reutilizam os preprocessadores e as cinco dobras persistidas no desenvolvimento. O teste permanece reservado.
- Foram implementados o DummyClassifier, as regras de pontuação fixa e ajustável, a regressão logística e o Random Forest com as grades aprovadas e seleção pelo F1 de YES. A comparação usa predições out-of-fold globais e por faixa etária.
- As predições out-of-fold cobrem os 3.254 registros de desenvolvimento em cada uma das sete abordagens, nas dobras aprovadas. As contagens das matrizes de confusão conferem com as predições. As 58 combinações das grades foram válidas e não houve avisos ou erros registrados. Os 814 registros de teste permaneceram fora do ajuste e da avaliação.
- H1 tem evidências favoráveis na validação interna: as quatro configurações supervisionadas superaram o DummyClassifier em F1 de YES nas cinco dobras. A evidência é preliminar.
- F1 médio de YES: 0,9364 para o Random Forest otimizado e 0,8395 para a regressão logística otimizada.
- A regra ajustável selecionou soma ≥ 4 nas cinco dobras. A regra fixa de soma ≥ 7 reproduziu os rótulos dos 589 adultos do desenvolvimento, com 435 verdadeiros negativos e 154 verdadeiros positivos.
- O Grid Search usa desvio-padrão populacional (`ddof=0`, divisor 5). As tabelas comparativas usam desvio-padrão amostral (`ddof=1`, divisor 4). Com os mesmos cinco valores de F1, os desvios foram 0,01456 e 0,01628 para Random Forest e 0,01568 e 0,01754 para regressão logística, respectivamente.
- As estimativas das configurações otimizadas podem ser otimistas porque as mesmas dobras serviram à seleção e à avaliação. A EDA examinou a base completa previamente. A comparação é interna e mede a reprodução dos rótulos de triagem disponíveis. A seleção do modelo final permanece pendente.
- A documentação das versões anteriores esclarece parcialmente a origem de `ASD_label`. O procedimento original de rotulagem, a licença da V3 e a equivalência das perguntas entre faixas etárias permanecem pendentes.

### Etapas 9 a 12 — Importância dos atributos

Status: concluídas. Resultados analisados e aprovados pelo usuário.

- O [notebook de importância](../notebooks/04_feature_importance.ipynb) e o módulo `src/feature_importance.py` reutilizam as cinco dobras e os hiperparâmetros da etapa anterior. Cada modelo foi ajustado uma vez no treino de cada dobra. O teste permanece reservado.
- Foram produzidos seis rankings globais e doze rankings por faixa etária. Os rankings etários de Permutation Importance e SHAP foram obtidos com os modelos globais.
- As dez verificações de aditividade do SHAP passaram. Foram geradas 6.508 explicações individuais e doze gráficos.
- A9 ficou entre os cinco primeiros atributos em todos os seis rankings globais. As diferenças preliminares de ordenação entre técnicas, modelos e faixas etárias foram avaliadas quantitativamente na etapa 13.
- As técnicas medem aspectos distintos da importância preditiva. Correlações entre atributos podem influenciar as estimativas, e a importância observada é associativa. As magnitudes de SHAP estão em escalas diferentes entre modelos. A leitura por faixa etária deve considerar o tamanho amostral e a variabilidade entre dobras. Os hiperparâmetros foram escolhidos anteriormente nas mesmas dobras, e as interpretações se restringem aos modelos e aos rótulos de triagem disponíveis.
- As pendências de licença, origem operacional dos rótulos e equivalência das perguntas entre faixas etárias continuam registradas.

### Etapa 13 — Comparação dos rankings de importância

Status: concluída. Resultados analisados e aprovados pelo usuário.

- O [notebook de comparação](../notebooks/05_ranking_comparison.ipynb) reutilizou as tabelas de importância das etapas 9 a 12, com os 14 atributos originais e as cinco dobras de desenvolvimento.
- Foram obtidas oito correlações globais, doze correlações agregadas entre faixas etárias e cem correlações por dobra. Todas as 120 correlações de Spearman foram definidas.
- H2 recebeu evidências favoráveis segundo os critérios descritivos do protocolo. As oito correlações globais foram classificadas como cinco fortes e três moderadas.
- Adolescentes e adultos apresentaram a menor concordância agregada nas quatro combinações de técnica e modelo. H4 recebeu evidências favoráveis na análise conjunta das diferenças de posição e magnitude e da variabilidade entre dobras.
- As evidências para H2 e H4 são descritivas. A interpretação considera o tamanho e a composição das faixas, a equivalência ainda não verificada das perguntas, a dependência entre atributos e a seleção de hiperparâmetros nas mesmas dobras. As magnitudes foram comparadas dentro da mesma técnica e do mesmo modelo. As associações se restringem aos modelos e aos rótulos de triagem disponíveis.
- Foram geradas quatro tabelas e sete figuras. O notebook disponível permanece sem saídas salvas. A análise utilizou os arquivos exportados, e eventuais avisos da execução não puderam ser verificados.

### Auditoria experimental complementar

Status: concluída. A auditoria experimental e a análise de perfis reduzidos foram avaliadas e aprovadas pelo usuário. As análises foram exploratórias e posteriores ao protocolo, usando exclusivamente os 3.254 registros de desenvolvimento. O protocolo principal, as partições oficiais e os resultados anteriores foram preservados. Os 814 registros de teste permaneceram reservados.

- A [auditoria dos modelos](../notebooks/06_model_audit.ipynb) reproduziu exatamente as 6.508 previsões OOF, incluindo classes e probabilidades. No controle negativo com dez sementes, o ROC-AUC OOF médio foi 0,494110 para regressão logística (LR) e 0,484436 para Random Forest (RF), próximos de 0,5 na comparação descritiva.
- O baseline ajustável por faixa etária obteve F1 OOF agregado de 0,890177. Em todas as dobras, os limiares escolhidos no treino foram 4 para crianças e adolescentes e 7 para adultos. A regra de pontuação reproduziu os rótulos dos 589 adultos de desenvolvimento sem erros.
- Na sensibilidade com hiperparâmetros fixos, os ROC-AUCs OOF de LR e RF, respectivamente, foram 0,848113 e 0,923766 com A1–A10, 0,757220 e 0,672781 com os quatro atributos demográficos/clínicos, 0,902854 e 0,994440 com a soma e os quatro atributos, e 0,912135 e 0,982893 com os 14 atributos originais.
- A ponderação inversa pela frequência dos 2.372 grupos elevou o ROC-AUC OOF para 0,952940 na LR e 0,985993 no RF, com queda de especificidade em ambos. A deduplicação apenas no treino, preservando uma ocorrência por rótulo divergente, reduziu o ROC-AUC para 0,892184 na LR e 0,982204 no RF.
- A menor distância de Hamming até o treino foi de um atributo em 2.116 casos, dois em 959, três em 177 e quatro em dois. Nenhum perfil original idêntico atravessou treino e validação. O ROC-AUC do RF caiu de 0,991557 na distância um para 0,919717 na distância três. Na LR, o maior ROC-AUC foi 0,933574 na distância dois. Os dois casos à distância quatro pertenciam à mesma classe, com ROC-AUC indefinido.
- Entre os 601 registros com soma zero, os 199 rótulos positivos se concentraram em crianças e adolescentes com gênero registrado como `m` e etnia `asian` ou `white european`. Houve 104 positivos na primeira categoria de etnia e 95 na segunda. Nenhum dos dez adultos com soma zero teve rótulo positivo.
- A [análise de perfis reduzidos](../notebooks/07_reduced_profiles_audit.ipynb) encontrou sobreposição em 1.141 dos 3.254 registros de validação nas dobras originais (35,0645%). As cinco novas dobras, estratificadas por classe e faixa etária com semente 42, mantiveram 1.637 grupos reduzidos inteiros e eliminaram a sobreposição. O ROC-AUC OOF do RF com soma e quatro atributos demográficos/clínicos passou de 0,994440 para 0,991715. O RF completo passou de 0,982893 para 0,980084. A mudança de partição também redistribuiu os registros de treino e validação, o que limita a atribuição da queda à sobreposição.
- A revisão, a reprodução e o controle negativo não encontraram evidências de erro de implementação nos aspectos testados. Essa evidência é circunscrita às verificações realizadas. A origem operacional do rótulo permanece incerta. A possível circularidade entre respostas e rótulos, o aprendizado de atalhos demográficos, a seleção de hiperparâmetros nas mesmas dobras e a composição da amostra limitam a interpretação e a generalização. Os resultados dizem respeito ao rótulo de triagem.

### Etapa 14 — Ablação e redução de atributos

Status: concluída. Resultados analisados e aprovados pelo usuário.

- O [notebook de ablação](../notebooks/08_feature_ablation.ipynb) reproduziu exatamente as 6.508 previsões OOF dos modelos completos, incluindo classes e probabilidades. Foram realizados 200 ajustes, dez internos para gerar os rankings por permutação e 190 externos para avaliar os subconjuntos.
- As cinco dobras oficiais foram preservadas. A estratificação interna conjunta por classe e faixa etária foi viável nas cinco dobras, e os grupos originais não se sobrepuseram entre treino e validação nas partições internas nem nas externas. `Age` e A9 foram selecionados nas cinco dobras em todos os Top-K de LR e RF.
- A LR Top-6 reduziu 57,14% dos atributos, com F1 médio por dobra de 0,8275 e perda pareada média de F1 de 0,0120. A perda média de recall foi 0,0228, e entre adultos a perda média de F1 foi 0,0621. A LR Top-8 obteve F1 médio de 0,8448. Todas as 14 ablações individuais da LR atenderam ao limite de perda média de F1 de 0,02.
- Nenhum Top-K do RF atendeu ao critério de H3. Oito ablações individuais atenderam ao limite, com a retirada de A2, A3, A4, A5, A6, A9, A10 ou `jaundice`. O RF mostrou dependência relevante de `ethnicity`, `gender` e `Age`, cujas retiradas produziram perdas médias de F1 de 0,0870, 0,0553 e 0,0315, respectivamente.
- Foram gerados 23 CSVs, um JSON de metadados e cinco figuras com prefixo `ablation_`.
- H3 recebeu evidências descritivas favoráveis, dependentes do modelo e do subconjunto. O limite operacional de 0,02 não estabelece equivalência estatística. A seleção prévia dos hiperparâmetros nas dobras de desenvolvimento, a composição da base, a possível circularidade dos rótulos e a generalização limitada condicionam a interpretação.
- As quatro hipóteses do projeto já foram investigadas. A seleção e a avaliação final pertencem à etapa 15, com o conjunto de teste reservado.

### Etapa 15 — Seleção do modelo e avaliação final

Status: concluída. Resultados analisados e aprovados pelo usuário.

- O Random Forest completo otimizado, com os 14 atributos originais, foi escolhido antes da avaliação no teste e mantido como modelo final. Os hiperparâmetros e o [protocolo experimental](protocolo_experimental.md) foram preservados.
- O [notebook de avaliação final](../notebooks/09_final_evaluation.ipynb) ajustou as configurações exclusivamente nos 3.254 registros de desenvolvimento e avaliou seis abordagens nos 814 registros de teste reservado, gerando 4.884 previsões. Foram verificados zero grupos compartilhados entre as partições. A comparação distingue média e desvio-padrão por dobra, OOF agregado e avaliação única de teste.
- No teste, o RF final obteve F1 de 0,9643, ROC-AUC de 0,9871, acurácia de 0,9619, precisão de 0,9458, recall de 0,9836 e especificidade de 0,9381. A matriz de confusão registrou 364 VN, 24 FP, 7 FN e 419 VP. O RF apresentou o maior F1 entre os modelos e baselines avaliados no teste.
- Por faixa etária, o RF obteve F1, recall e ROC-AUC de 0,9626, 0,9834 e 0,9811 em crianças (503 registros), 0,9773, 0,9885 e 0,9990 em adolescentes (164) e 0,9487, 0,9737 e 0,9955 em adultos (147).
- O F1 do RF no teste ficou 0,0279 acima da média da validação cruzada. A regra de pontuação com limiar 7 reproduziu perfeitamente os rótulos dos 736 adultos, sendo 589 no desenvolvimento e 147 no teste. No RF, 17 dos 24 falsos positivos ocorreram em registros com soma de A1–A10 igual a 6.
- A possível circularidade dos rótulos, os atalhos demográficos, a exposição prévia da base completa na análise exploratória e as limitações de generalização condicionam a interpretação. O desempenho se refere à classificação dos rótulos de triagem do dataset e não estabelece validade diagnóstica clínica.
- Foram gerados 16 CSVs, um JSON de metadados e três figuras originais com prefixo `final_`. A avaliação final registrou zero erros, avisos ou métricas indefinidas.
- A auditoria numérica das curvas ROC, matrizes de confusão, contagens de erros e histogramas foi concluída sem divergências. Os hashes SHA-256 dos 20 artefatos originais permaneceram idênticos antes e depois da remoção das versões revisadas das figuras.
- A avaliação no conjunto de teste separado desde o início atende ao item 3 da lista de verificação oficial da entrega final.

### Etapa 16 — Persistência do modelo e do pipeline

Status: concluída. Resultados analisados e aprovados pelo usuário, incluindo a conferência das saídas salvas.

- O [pipeline completo](../models/random_forest_pipeline.joblib) contém o `ColumnTransformer` ajustado e o `RandomForestClassifier` treinado exclusivamente nos 3.254 registros de desenvolvimento. O arquivo tem 2.208.046 bytes (2,11 MiB). O SHA-256 calculado a partir do arquivo coincidiu com o registrado nos [metadados](../models/model_metadata.json).
- O recarregamento preservou os 14 atributos originais na ordem definida, as transformações ajustadas, os hiperparâmetros aprovados e o mapeamento de classes `NO=0` e `YES=1`.
- As 814 classes e probabilidades coincidiram exatamente antes e depois da persistência e com as 814 previsões da etapa 15. Em ambas as comparações, houve zero divergências de classe e as diferenças absolutas máxima e média de probabilidade foram 0,0.
- O comportamento de `predict()` foi preservado, inclusive no empate em que a probabilidade de `YES` foi 0,5 e a classe prevista foi `NO`. A validação de uma entrada individual também obteve classe e probabilidade idênticas antes e depois do recarregamento.
- A aplicação poderá carregar e usar diretamente o pipeline com Joblib em um ambiente compatível, sem novo treinamento ou duplicação do pré-processamento.
- O [notebook de persistência](../notebooks/10_model_persistence.ipynb) foi executado e salvo com sua saída de validação. Nenhum erro ou aviso aparece nas saídas salvas. O tempo de execução está indisponível nos metadados.
- A persistência do pipeline completo e a verificação de consistência após o recarregamento atendem ao item 5 do checklist oficial da professora. Ao concluir a etapa 16, o progresso era de 16/18 etapas (88,9%).

### Auditoria complementar das etapas 1 a 16

Status: concluída. A auditoria estática, os testes automatizados e as correções pontuais foram analisados e aprovados pelo usuário.

- **Auditoria estática.** Foram inspecionados nove módulos Python, dez notebooks, a documentação e os artefatos experimentais. A conferência abrangeu a integridade dos dados e das partições, o pré-processamento, o treinamento, as métricas, Feature Importance, a ablação, a avaliação final e a persistência. Nenhuma divergência numérica exigiu alteração dos resultados científicos.
- **Testes automatizados.** Foram criados cinco módulos com `unittest`. A bateria inicial de 43 testes identificou uma falha funcional no carregador do manifesto de desenvolvimento e registrou 12 avisos de depreciação do pandas. A bateria ficou com 46 testes. Todos foram aprovados considerando as execuções dentro e fora do sandbox, com zero falhas funcionais remanescentes e zero avisos na bateria atual.
- **Correções.** O carregador de desenvolvimento passou a validar o SHA-256 normalizado do manifesto contra o hash oficial previamente registrado. Ele rejeita manifestos alternativos estruturalmente válidos e aceita versões equivalentes em LF e CRLF. As opções depreciadas do pandas foram substituídas pela leitura padrão e por verificações explícitas de unicidade de chaves e identificadores. A leitura padrão produziu valores exatamente iguais nos cinco CSVs conferidos, preservando a precisão das probabilidades e importâncias. As métricas, rankings, correlações e demais artefatos científicos foram preservados.
- **Rastreabilidade.** As alterações pontuais foram feitas em `src/model_evaluation.py`, `src/ranking_comparison.py`, `src/model_persistence.py`, no código de leitura do [notebook 06](../notebooks/06_model_audit.ipynb) e em dois módulos de testes. As saídas salvas do notebook foram preservadas. Nenhum modelo oficial foi retreinado, nenhuma previsão foi gerada para o teste reservado e nenhum notebook experimental foi reexecutado. Os hashes dos artefatos verificados permaneceram estáveis durante os testes, incluindo o Joblib e seus metadados.
- **Limitações e pendências.** A bateria completa no sandbox teve 43 aprovações, um erro de leitura e dois testes ignorados por falta de acesso aos artefatos persistidos. Os três testes correspondentes passaram fora do sandbox, com a mesma conta e sem privilégios administrativos. Permanecem pendentes a conferência no ambiente definitivo da aplicação, a reprodução em ambiente limpo, a decisão sobre licença e redistribuição da V3, a documentação final e a publicação no GitHub. Permanecem as limitações metodológicas sobre a possível circularidade dos rótulos, os atalhos demográficos, a exposição prévia da base na EDA e a generalização.
- Ao concluir a auditoria complementar das etapas 1 a 16, o progresso oficial era de 16/18 etapas (88,9%).

### Etapa 17 — Desenvolvimento da aplicação

Status: concluída. O usuário aprovou a implementação, a auditoria, a documentação e a validação final no navegador.

- A interface em [app.py](../app.py) apresenta classificação, probabilidades e explicação individual do Random Forest da etapa 16. [A camada de inferência](../src/application.py) verifica os dois SHA-256 antes de desserializar os mesmos bytes do Joblib, valida as 14 entradas e mantém a regra nativa de `predict`, inclusive em empates.
- [O módulo de questionários](../src/questionnaire.py) implementa adaptações educacionais dos três formulários AQ-10 de Cambridge. A aplicação apresenta versões infantil (4–11), adolescente (12–16) e adulta (17–64), além do modo experimental com entrada direta de escores de 1 a 64. De 1 a 3 anos, apenas o modo experimental está disponível, pois o instrumento subjacente a essa faixa na V3 permanece sem confirmação. A idade de 16 anos segue o ASDTests. O formulário original adolescente de Cambridge indica 12 a 15. [Formulário original](https://docs.autismresearchcentre.com/tests/AQ10-Adolescent.pdf) · [ASDTests](https://pmc.ncbi.nlm.nih.gov/articles/PMC6545188/)
- [A explicabilidade](../src/application_explainability.py) usa TreeExplainer interventional, pré-processador ajustado e background de 100 registros do desenvolvimento, sem reposição e com `random_state=42`. A aditividade foi confirmada antes e depois da agregação dos 27 atributos transformados nos 14 originais. Os três exemplos sintéticos produziram `YES` com P(YES) = 0,605, `NO` com 0,330 e `YES` com 0,550, respectivamente. A verificação em execução confirmou resultados equivalentes entre os modos.
- [A configuração do Streamlit](../.streamlit/config.toml) usa `toolbarMode = "viewer"` e desabilita as estatísticas de uso. Os botões de exemplo preenchem o modo ativo, e o botão de limpeza esvazia o formulário. As previsões e explicações são produzidas somente após envio válido, sem persistir entradas individuais.
- O novo ponto de entrada [app/main.py](../app/main.py) localiza a raiz pelo próprio caminho e delega à implementação em `app.py`. O usuário validou manualmente a inicialização e os dois modos a partir desse ponto de entrada.
- A suíte completa aprovada no Windows executou **70 métodos em 23,576 s**, com **46 testes anteriores e 24 da aplicação aprovados**, zero falhas, zero erros e zero testes ignorados. Houve nove avisos `missing ScriptRunContext` associados à inicialização do AppTest no `MainThread` e um `ResourceWarning` pela limpeza implícita do diretório temporário do AppTest. A execução não retreinou o modelo oficial. Os **216 arquivos verificados** permaneceram idênticos por SHA-256 e o estado do Git não mudou.
- A apresentação do SHAP ganhou uma paleta fixa com fundo opaco, valores em negrito e barras azuis e vermelhas. A reconstrução abaixo do gráfico usa `math.fsum` sobre os valores originais e mostra a referência, as somas positiva e negativa e a estimativa do pipeline. Somente os valores exibidos são arredondados.
- **Antes da correção do `padding`**, os 24 testes da aplicação passaram em **5,541 s**, sem falhas, erros ou testes ignorados. A execução registrou nove avisos `missing ScriptRunContext` e um `ResourceWarning`, sem filtragem. Para criança, adolescente e adulto, os erros absolutos de reconstrução na escala de probabilidade foram, respectivamente, `1,09 × 10⁻⁹`, `1,45 × 10⁻⁹` e `5,36 × 10⁻⁹`. Os hashes aprovados do Joblib e dos metadados coincidiram antes e depois dessa execução.
- **Depois da correção do `padding`**, o navegador recebeu os quatro lados como propriedades de um objeto, em vez do escalar `12` incompatível com a atribuição a `padding.bottom` no frontend do Streamlit. O usuário aprovou visualmente o gráfico nos temas claro e escuro e a reconstrução matemática. A suíte não foi repetida após esse ajuste de apresentação.
- A auditoria estática final conferiu os nove arquivos da aplicação, configuração e testes. Não foram identificados registros individuais reais incorporados, credenciais ou caminhos absolutos específicos da máquina nesses arquivos. Os três CSVs originais da V3 e um notebook de EDA com saídas salvas de registros individuais já são rastreados. A revisão para publicação precisa abranger esses arquivos e o histórico. A auditoria não reexecutou a suíte nem alterou o código, as dependências ou os artefatos.
- O [README](../README.md) documenta comandos Windows e Linux, versões, tratamento de UTF-16 e `pywinpty`, fontes do AQ-10, restauração e regeneração do par aprovado, e pendências distintas para redistribuir a V3, o modelo, os artefatos individualizados e as adaptações do AQ-10. A reprodução integral em ambiente limpo e a publicação continuam pendentes.

## 9. Regras de atualização

- Atualizar este documento somente mediante autorização.
- Registrar apenas atividades efetivamente realizadas.
- Não marcar atividades como concluídas sem verificar seus resultados.
- Diferenciar implementação experimental de decisão metodológica aprovada.
- Registrar erros, limitações e pendências.
- Não modificar o planejamento científico automaticamente.
- Aguardar autorização antes de executar a próxima atividade.

## Corre??o de reprodutibilidade dos hashes ? 02/12/2026

A fun??o `src.hashing.sha256_digest` centraliza o c?lculo. A conven??o `sha256-crlf-to-lf` substitui CRLF por LF nos bytes de arquivos textuais antes do SHA-256. As demais diferen?as de bytes continuam sens?veis ao hash. Para bin?rios, o c?lculo usa os bytes originais.

Antes da migra??o, os hashes hist?ricos dos tr?s CSVs originais e do JSON de hiperpar?metros foram confirmados em CRLF, e os hashes do CSV de parti??es e de seus metadados foram confirmados em LF. Os metadados atualizados registram a conven??o. A verifica??o de hashes preservou os arquivos de dados, o CSV de parti??es, os hiperpar?metros, os resultados experimentais e as sa?das salvas dos notebooks.
