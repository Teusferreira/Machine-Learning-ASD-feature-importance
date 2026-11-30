# Acompanhamento do projeto — ASD Screening: Feature Importance

Última atualização: 30/11/2026.

## 1. Progresso geral

- Total de etapas: 18.
- Etapas concluídas do projeto acadêmico: 2/18.
- Configuração do Codex: concluída (8/8).
- EDA: 7/13 atividades concluídas (53,8%).
- Progresso por quantidade de etapas: 11,1%.
- Etapa atual: 3 — Análise exploratória dos dados (EDA).
- Prazo de entrega: 03/12/2026.

O percentual representa a quantidade de etapas concluídas, não o esforço ou o tempo necessário para finalizar o projeto.

## 2. Acompanhamento das etapas

- [x] 1. Formulação do problema e compreensão inicial do dataset.
- [x] 2. Configuração do ambiente e repositório.
- [ ] 3. Análise exploratória dos dados — EM ANDAMENTO.
- [ ] 4. Definição do protocolo experimental.
- [ ] 5. Pré-processamento.
- [ ] 6. Treinamento inicial.
- [ ] 7. Otimização de hiperparâmetros.
- [ ] 8. Comparação dos modelos em validação.
- [ ] 9. Permutation Importance.
- [ ] 10. Coeficientes da regressão logística.
- [ ] 11. Importância baseada em impureza.
- [ ] 12. SHAP.
- [ ] 13. Comparação dos rankings.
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

Status: em andamento.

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
- Decisão provisória: preservar todos os registros e manter registros com atributos idênticos na mesma partição experimental, independentemente do rótulo. Aplicar a mesma restrição às divisões da validação cruzada. A composição da chave e a implementação ainda fazem parte da definição do protocolo.
- Considerar uma análise de sensibilidade com e sem duplicatas.
- O notebook ainda contém uma remoção experimental com `drop_duplicates()`, que reduziu a base de 4.068 para 2.963 registros. A revisão desse trecho e a separação explícita entre as duas bases permanecem pendentes.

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

### Atividades pendentes da EDA

- [ ] 3.6. Análise univariada.
- [ ] 3.7. Análise bivariada.
- [ ] 3.8. Correlações e redundâncias.
- [ ] 3.9. Análise por faixa etária.
- [ ] 3.10. Investigação da possível regra de classificação.
- [ ] 3.11. Consolidação dos resultados exploratórios.
- [ ] 3.12. Revisão metodológica.
- [ ] 3.13. Versionamento final da EDA, mediante autorização.

## 6. Questões metodológicas identificadas

- A remoção de duplicatas pode alterar a representatividade dos grupos.
- Não existe identificação individual conhecida que permita afirmar que registros idênticos representam a mesma pessoa.
- A associação entre a soma das respostas A1–A10 e o rótulo ainda não foi verificada nas saídas salvas.
- A possível regra de classificação ainda precisa ser investigada experimentalmente.
- As perguntas dos questionários podem apresentar diferenças semânticas entre faixas etárias.
- A licença do dataset ainda precisa ser formalmente verificada.
- Revisar a remoção experimental de duplicatas e separar explicitamente a base original consolidada da base experimentalmente tratada.
- Manter as demais pendências metodológicas registradas no `docs/planejamento.md`.
- O tratamento definitivo dos dados será estabelecido após investigação e aprovação da equipe.
- Nenhum modelo foi treinado e nenhuma hipótese foi confirmada até o momento.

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

## 8. Próxima atividade prevista

3.8 — Correlações e redundâncias entre atributos.

A execução requer autorização explícita.

## 9. Regras de atualização

- Atualizar este documento somente mediante autorização.
- Registrar apenas atividades efetivamente realizadas.
- Não marcar atividades como concluídas sem verificar seus resultados.
- Diferenciar implementação experimental de decisão metodológica aprovada.
- Registrar erros, limitações e pendências.
- Não modificar o planejamento científico automaticamente.
- Aguardar autorização antes de executar a próxima atividade.
