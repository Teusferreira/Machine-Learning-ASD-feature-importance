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

O critério operacional de H3 admite perda absoluta de até 0,02 no F1-score médio frente ao modelo completo correspondente. Os critérios de interpretação de H1 a H4 estão no [protocolo experimental](protocolo_experimental.md). Nenhuma hipótese deve ser considerada confirmada antes da realização dos experimentos.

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

Os baselines são `DummyClassifier` com estratégia `most_frequent` e uma regra baseada na soma de A1–A10. Os modelos selecionados são regressão logística e Random Forest. O SVM foi descartado para reduzir a complexidade e o custo experimental. Os valores das grades de hiperparâmetros serão definidos na etapa de otimização.

## 6. Técnicas de importância dos atributos

Técnicas previstas conforme orientação da professora:

1. Importância por permutação (Permutation Importance).
2. Coeficientes da regressão logística.
3. Importância baseada na redução de impureza do Random Forest.
4. SHAP.
5. Estudo de ablação.

### Análises complementares propostas

- Comparação dos rankings pela correlação de Spearman.
- Ablação individual e por grupos de atributos.
- Avaliação de modelos utilizando os atributos mais importantes (Top-K).
- Comparação da importância dos atributos entre faixas etárias.

Os procedimentos específicos de aplicação, agregação, normalização e comparação entre técnicas ainda precisam ser definidos.

## 7. Métricas de avaliação

### Métrica principal

- F1-score da classe positiva (YES).

### Métricas secundárias e apresentação

- Accuracy.
- Precision.
- Recall.
- Specificity.
- ROC-AUC.
- Matriz de confusão.

Apresentar média e desvio-padrão das métricas na validação cruzada e resultados globais e por faixa etária.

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

As decisões da etapa estão no [protocolo experimental](protocolo_experimental.md), com as decisões complementares aprovadas.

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

A implementação local usa Streamlit e o pipeline Random Forest já persistido. Os critérios desta etapa incluem validar a entrada dos 14 atributos, reproduzir os exemplos sintéticos nos dois modos e explicar P(YES) com SHAP individual. O modo questionário usa versões do AQ-10 por idade, com entrada experimental exclusiva de 1 a 3 anos. A amostra de referência do SHAP contém 100 registros do desenvolvimento, selecionados sem reposição com `random_state=42`. O [README](../README.md) especifica as versões, chaves de pontuação, fontes, comandos de execução e recuperação dos artefatos.

A etapa 17 foi concluída após a aprovação da interface local, da auditoria e da documentação. `app/main.py` delega ao ponto de entrada original. A apresentação final do SHAP inclui fundo opaco com paleta fixa e reconstrução de P(YES) com `math.fsum`. Os 24 testes da aplicação passaram em 5,541 s **antes** da correção do `padding`. **Depois** de substituir o escalar por um objeto com os quatro lados, o gráfico e a reconstrução foram aprovados visualmente nos temas claro e escuro. A preparação para publicação deve revisar separadamente os direitos sobre o dataset V3, o modelo persistido, os artefatos experimentais individualizados e as adaptações do AQ-10. A reprodução integral em ambiente limpo continua pendente. Consulte a [validação final da suíte](guia_tecnico.md#executar-os-70-testes-no-ambiente-completo) e as [pendências de redistribuição](guia_tecnico.md#redistribuição-e-publicação).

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

## 10. Decisões do protocolo experimental

- Usar os 14 preditores originais, manter `YES` como classe positiva e usar `age_group` para estratificação e análises por faixa etária.
- Usar `StratifiedGroupKFold` com cinco divisões, embaralhamento e semente 42. Reservar o teste da primeira divisão e criar cinco novas dobras somente no desenvolvimento. Buscar estratificação por rótulo e faixa etária. Se inviável, usar somente o rótulo e verificar a representatividade das faixas. Preservar os grupos dos 14 preditores, verificar a ausência de sobreposição e reutilizar as divisões.
- Tratar etnia desconhecida como `unknown` e ajustar o pré-processamento em pipelines no treino de cada divisão.
- Selecionar configurações via Grid Search pelo F1-score médio de `YES`. Comparar rankings por Spearman no nível dos atributos originais e investigar importância por faixa inicialmente com modelos globais.
- Avaliar ablação individual, remoção de `ethnicity`, uso exclusivo de A1–A10 e subconjuntos Top 8, Top 6 e Top 4. Para Top-K, usar Permutation Importance com F1-score de `YES` por modelo em subdivisão interna agrupada do treino de cada dobra.
- Interpretar H1 pela comparação com o DummyClassifier, usando a regra de pontuação como evidência adicional. Interpretar H2 com as faixas descritivas de Spearman, H3 pelo limite de perda de 0,02 e H4 pela comparação de rankings e magnitudes entre faixas e dobras.
- Calcular importâncias por atributo original com permutação antes da codificação, norma L2 para coeficientes, soma para impureza, soma com sinal seguida de média absoluta para SHAP e remoção integral para ablação.

## 11. Decisões e verificações pendentes

- Implementar as divisões e o agrupamento aprovados. Verificar a ausência de sobreposição e a viabilidade da estratificação conjunta.
- Detalhar as transformações de pré-processamento e os valores das grades de hiperparâmetros.
- Aplicar os critérios de interpretação, a seleção Top-K e os procedimentos de agregação e comparação por faixa etária definidos no protocolo.
- Avaliar as regras de pontuação como baselines adicionais.
- Verificar a origem dos rótulos, a licença e as condições de uso, e a equivalência das perguntas entre faixas etárias.

## 12. Cuidados metodológicos específicos

### Duplicatas

Registros com valores idênticos não representam necessariamente o mesmo indivíduo, pois o dataset não contém um identificador individual conhecido.

A remoção definitiva de duplicatas exige investigação, justificativa metodológica e aprovação da equipe.

A limpeza experimental do notebook usa uma cópia separada. Os 4.068 registros da base consolidada são o ponto de partida do protocolo. A chave é composta pelos 14 preditores originais. Sua implementação e a verificação de que nenhum grupo cruza partições ou dobras permanecem pendentes.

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

As conclusões científicas da entrega estão no [protocolo experimental](protocolo_experimental.md#11-resultados-observados). As instruções de reprodução, as verificações da aplicação e as pendências de redistribuição estão no [guia técnico](guia_tecnico.md).

Nenhuma alteração metodológica deverá ser realizada sem aprovação da equipe.
