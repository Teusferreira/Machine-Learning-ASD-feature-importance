# Planejamento — ASD Screening: Feature Importance

## 1. Objetivo geral

Avaliar o desempenho de modelos supervisionados de classificação aplicados à triagem do Transtorno do Espectro Autista, investigando a influência dos atributos no resultado do teste.

## 2. Objetivos específicos

- Avaliar o desempenho de diferentes modelos supervisionados de classificação.
- Comparar o desempenho dos modelos com um baseline.
- Investigar a importância dos atributos utilizando diferentes técnicas de interpretação.
- Avaliar a concordância entre os rankings de importância dos atributos.
- Investigar a possibilidade de reduzir o número de atributos sem perda expressiva de desempenho.
- Investigar diferenças na importância dos atributos entre faixas etárias.

## 3. Hipóteses de pesquisa

As quatro hipóteses abaixo foram aprovadas pela equipe.

- **H1:** modelos supervisionados de classificação apresentam desempenho superior ao baseline.
- **H2:** diferentes técnicas de avaliação da importância dos atributos apresentam concordância entre seus rankings.
- **H3:** é possível reduzir o número de atributos utilizados pelos classificadores com pequena perda de desempenho.
- **H4:** a importância dos atributos varia entre as faixas etárias.

Os critérios quantitativos para avaliar cada hipótese ainda deverão ser definidos. Nenhuma hipótese deve ser considerada confirmada antes da realização dos experimentos.

## 4. Dataset

**Fonte:** https://huggingface.co/datasets/rescommons/ASD_V3_all_ages

**Arquivos originais:**

- Child_ASD_Combined.csv
- Adolescent_ASD_Combined.csv
- Adult_ASD_Combined.csv

**Características da base consolidada antes da limpeza:**

- Total: 4.068 registros.
- Crianças: 2.514 registros.
- Adolescentes: 818 registros.
- Adultos: 736 registros.
- Atributos originais: 14.
- Variável-alvo: ASD_label.
- Classes: YES e NO.
- Atributo adicional: age_group, criado durante a consolidação.

O problema consiste em classificar o rótulo binário de triagem `ASD_label` fornecido pelo dataset. A origem operacional do rótulo e a existência de confirmação diagnóstica independente permanecem por verificar.

A licença, a procedência dos registros, a construção do rótulo e a equivalência das perguntas entre faixas etárias deverão ser verificadas.

## 5. Modelos de classificação

Modelos selecionados preliminarmente:

| Modelo | Finalidade |
|---|---|
| Dummy Classifier | Baseline de comparação |
| Logistic Regression | Modelo linear interpretável |
| Random Forest | Modelo não linear baseado em árvores |
| Support Vector Machine | Modelo baseado em margens de separação |

A seleção definitiva e os respectivos hiperparâmetros serão estabelecidos durante o desenvolvimento experimental.

## 6. Técnicas de importância dos atributos

Técnicas previstas conforme orientação da professora:

1. Importância por permutação (Permutation Importance).
2. Coeficientes da regressão logística.
3. Importância baseada na redução de impureza ou ganho.
4. SHAP.
5. Estudo de ablação.

### Análises complementares propostas

- Comparação dos rankings pela correlação de Spearman.
- Ablação individual e por grupos de atributos.
- Avaliação de modelos utilizando os atributos mais importantes (Top-K).
- Comparação da importância dos atributos entre faixas etárias.

Os procedimentos específicos de aplicação, agregação, normalização e comparação entre técnicas ainda precisam ser definidos.

## 7. Métricas de avaliação

### Métrica principal provisória

- F1-score da classe positiva (YES).

### Métricas complementares previstas

- Accuracy.
- Precision.
- Recall.
- Specificity.
- ROC-AUC.
- Matriz de confusão.

Quando aplicável, apresentar média e desvio-padrão das métricas obtidas na validação cruzada.

A escolha definitiva das métricas e dos critérios de sucesso deverá ser formalizada antes do treinamento e da comparação experimental.

## 8. Planejamento das etapas

### Etapa 1 — Formulação do problema e compreensão do dataset

- Definir o problema de classificação.
- Identificar atributos e variável-alvo.
- Formular objetivos e hipóteses.
- Compreender a origem e as características dos dados.

### Etapa 2 — Configuração do ambiente e repositório

- Organizar a estrutura de diretórios.
- Configurar o ambiente virtual Python.
- Instalar e registrar dependências.
- Obter e consolidar os datasets.
- Configurar o Git e o GitHub.

### Etapa 3 — Análise exploratória dos dados (EDA)

- Análise descritiva geral.
- Distribuição da variável-alvo.
- Investigação de valores ausentes.
- Investigação de registros duplicados.
- Validação dos dados e identificação de valores atípicos.
- Análise univariada.
- Análise bivariada.
- Investigação de correlações e redundâncias.
- Análise por faixa etária.
- Investigação da possível regra de classificação.
- Consolidação dos resultados exploratórios.
- Revisão metodológica.
- Versionamento das alterações autorizadas.

### Etapa 4 — Definição do protocolo experimental

- Definir a estratégia de divisão dos dados.
- Definir a estratégia de validação.
- Estabelecer métricas e critérios de sucesso.
- Definir os procedimentos de comparação dos modelos.
- Avaliar possíveis fontes de vazamento de dados.
- Definir critérios de avaliação das hipóteses.

### Etapa 5 — Pré-processamento

- Definir o tratamento de valores ausentes.
- Definir o tratamento de duplicatas.
- Codificar variáveis categóricas.
- Aplicar normalização ou padronização quando necessário.
- Construir pipelines de pré-processamento.

### Etapa 6 — Treinamento inicial

- Implementar o baseline.
- Treinar os modelos selecionados.
- Avaliar o desempenho inicial no conjunto de desenvolvimento.

### Etapa 7 — Otimização de hiperparâmetros

- Definir espaços de busca.
- Selecionar a estratégia de otimização.
- Avaliar hiperparâmetros utilizando apenas os dados de desenvolvimento.

### Etapa 8 — Comparação dos modelos em validação

- Comparar as métricas dos classificadores.
- Avaliar a variabilidade dos resultados.
- Identificar vantagens e limitações de cada modelo.

### Etapa 9 — Permutation Importance

- Avaliar a importância dos atributos por permutação.
- Construir e interpretar os rankings.

### Etapa 10 — Coeficientes da regressão logística

- Analisar magnitude e direção dos coeficientes.
- Considerar os efeitos da escala e da codificação das variáveis.
- Construir e interpretar o ranking.

### Etapa 11 — Importância baseada em impureza

- Avaliar a importância dos atributos no modelo baseado em árvores.
- Investigar possíveis limitações e vieses da técnica.

### Etapa 12 — SHAP

- Calcular valores SHAP.
- Analisar contribuições globais e individuais.
- Avaliar diferenças entre faixas etárias.

### Etapa 13 — Comparação dos rankings

- Comparar rankings produzidos pelas diferentes técnicas.
- Investigar concordâncias e divergências.
- Avaliar a hipótese H2.
- Investigar diferenças entre faixas etárias relacionadas à hipótese H4.

### Etapa 14 — Ablação e redução de atributos

- Avaliar o impacto da remoção de atributos.
- Investigar subconjuntos de atributos.
- Comparar desempenho e complexidade.
- Avaliar a hipótese H3.

### Etapa 15 — Seleção e avaliação final

- Selecionar a configuração final utilizando os resultados de desenvolvimento.
- Avaliar o modelo selecionado no conjunto de teste reservado.
- Apresentar métricas finais e matriz de confusão.
- Consolidar a avaliação das hipóteses.
- Discutir limitações experimentais.

### Etapa 16 — Persistência do modelo

- Salvar o modelo selecionado.
- Salvar o pipeline completo de pré-processamento.
- Verificar a consistência das previsões após o carregamento.

### Etapa 17 — Desenvolvimento da aplicação

- Desenvolver uma interface funcional.
- Validar os dados de entrada.
- Utilizar o pipeline e o modelo previamente salvos.
- Apresentar o resultado da classificação e a informação de confiança ou probabilidade, quando metodologicamente adequada.
- Informar as limitações da aplicação.

### Etapa 18 — Artigo, documentação e vídeo

- Elaborar o artigo científico conforme as orientações da disciplina.
- Revisar a fundamentação teórica e os trabalhos relacionados.
- Documentar a metodologia e os resultados reais.
- Apresentar as limitações e considerações éticas.
- Incluir a declaração de uso de IA.
- Finalizar o README e as instruções de reprodução.
- Preparar o vídeo demonstrativo.
- Revisar os requisitos de entrega.

## 9. Decisões metodológicas aprovadas

- Classificação supervisionada binária.
- Utilização dos três datasets correspondentes às faixas etárias.
- Investigação das quatro hipóteses de pesquisa.
- Investigação da importância dos atributos por diferentes técnicas.
- Análise por faixa etária, sem análise regional.
- Preservação dos arquivos originais e dos 4.068 registros da base consolidada inicial.
- Agrupamento de registros com atributos idênticos na divisão experimental e na validação cruzada, independentemente do rótulo.
- Utilização da semente aleatória 42.
- Prevenção de vazamento de dados.
- Ajuste do pré-processamento exclusivamente nos dados de treinamento de cada divisão.
- Proibição do uso do conjunto de teste para seleção de modelos, atributos ou hiperparâmetros.
- Distinção entre triagem e diagnóstico clínico.

## 10. Decisões provisórias

- Modelos candidatos: Dummy Classifier, Logistic Regression, Random Forest e SVM.
- F1-score da classe positiva como métrica principal.
- Correlação de Spearman para comparação dos rankings.
- Ablação individual, por grupos e avaliação Top-K.
- Utilização de age_group como variável de análise, sem inclusão inicial como atributo preditor.

Essas decisões poderão ser revisadas mediante justificativa e aprovação da equipe.

## 11. Decisões metodológicas pendentes

- Protocolo definitivo de validação.
- Proporções de divisão dos dados.
- Definição e implementação da chave de agrupamento para a divisão experimental e a validação cruzada.
- Estratégia definitiva de tratamento de duplicatas.
- Tratamento de registros com atributos idênticos e rótulos divergentes.
- Estratégia de imputação e codificação.
- Estratégia de otimização dos hiperparâmetros.
- Critérios quantitativos de avaliação das hipóteses.
- Definição de perda de desempenho aceitável na redução de atributos.
- Procedimento de comparação entre faixas etárias.
- Equivalência semântica das perguntas entre os datasets.
- Procedimento de agregação de importância de variáveis categóricas codificadas.
- Investigação da origem da variável-alvo.
- Avaliação de regras de pontuação como baselines adicionais.
- Verificação formal da licença e das condições de utilização do dataset.

## 12. Cuidados metodológicos específicos

### Duplicatas

Registros com valores idênticos não representam necessariamente o mesmo indivíduo, pois o dataset não contém um identificador individual conhecido.

A remoção definitiva de duplicatas exige investigação, justificativa metodológica e aprovação da equipe.

A limpeza experimental do notebook usa uma cópia separada. Os 4.068 registros da base consolidada são o ponto de partida do protocolo. A composição da chave de agrupamento e a verificação de que nenhum grupo cruza partições ou dobras permanecem pendentes.

### Construção da variável-alvo

A EDA verificou a concordância entre a soma das respostas A1–A10 e `ASD_label` na base completa. A origem do rótulo permanece pendente.

Caso o rótulo seja derivado das respostas utilizadas como atributos, o desempenho dos classificadores poderá refletir a reprodução da regra de triagem, e não uma capacidade independente de identificação do TEA.

Avaliar regras de pontuação como baselines adicionais no protocolo experimental. A concordância observada na EDA é descritiva.

### Análise exploratória

A EDA foi realizada sobre a base completa antes da divisão experimental. Essa exposição prévia limita a independência da avaliação posterior. Os resultados exploratórios têm caráter descritivo. Decisões de seleção de atributos e configuração experimental deverão ser avaliadas utilizando os dados de desenvolvimento, sem recorrer ao conjunto de teste reservado.

### Faixas etárias

Verificar se as perguntas A1–A10 possuem significados equivalentes nos três datasets antes de interpretar diferenças entre seus rankings de importância.

### Integridade acadêmica

Todas as atividades devem respeitar as orientações registradas no AGENTS.md e as regras da professora sobre utilização de IA generativa.

## 13. Controle do planejamento

Este documento registra o planejamento científico do projeto.

O acompanhamento das atividades realizadas, resultados verificados e pendências será mantido separadamente em `docs/progresso.md`.

Nenhuma alteração metodológica deverá ser realizada sem aprovação da equipe.
