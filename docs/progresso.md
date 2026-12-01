# Acompanhamento do projeto — ASD Screening: Feature Importance

Última atualização: 01/12/2026.

## 1. Progresso geral

- Total de etapas: 18.
- Etapas concluídas do projeto acadêmico: 12/18.
- Configuração do Codex: concluída (8/8).
- EDA: 13/13 atividades concluídas (100%).
- Protocolo experimental: 6/6 atividades concluídas (100%).
- Pré-processamento: 5/5 atividades concluídas (100%).
- Progresso por quantidade de etapas: 66,7%.
- Próxima etapa: 13 — Comparação dos rankings de importância, aguardando autorização.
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
- [ ] 13. Comparação dos rankings de importância.
- [ ] 14. Ablação e redução de atributos.
- [ ] 15. Seleção e avaliação final.
- [ ] 16. Persistência do modelo.
- [ ] 17. Desenvolvimento da aplicação.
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
- A9 ficou entre os cinco primeiros atributos em todos os seis rankings globais. As ordenações mostraram diferenças preliminares entre técnicas, modelos e faixas etárias. H2 e H4 ainda aguardam avaliação quantitativa.
- As técnicas medem aspectos distintos da importância preditiva. Correlações entre atributos podem influenciar as estimativas, e a importância observada é associativa. As magnitudes de SHAP estão em escalas diferentes entre modelos. A leitura por faixa etária deve considerar o tamanho amostral e a variabilidade entre dobras. Os hiperparâmetros foram escolhidos anteriormente nas mesmas dobras, e as interpretações se restringem aos modelos e aos rótulos de triagem disponíveis.
- As pendências de licença, origem operacional dos rótulos e equivalência das perguntas entre faixas etárias continuam registradas.

A próxima etapa é a **13 — Comparação dos rankings de importância**. O início depende de autorização.

## 9. Regras de atualização

- Atualizar este documento somente mediante autorização.
- Registrar apenas atividades efetivamente realizadas.
- Não marcar atividades como concluídas sem verificar seus resultados.
- Diferenciar implementação experimental de decisão metodológica aprovada.
- Registrar erros, limitações e pendências.
- Não modificar o planejamento científico automaticamente.
- Aguardar autorização antes de executar a próxima atividade.
