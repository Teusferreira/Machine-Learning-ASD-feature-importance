# ASD Screening — Feature Importance

Trabalho final de Aprendizado de Máquina sobre a classificação do rótulo de triagem `ASD_label` e a importância dos atributos. O [protocolo experimental](docs/protocolo_experimental.md) define quatro hipóteses.

- **H1** — Os modelos supervisionados superam o baseline em F1 de `YES`.
- **H2** — Rankings produzidos por técnicas diferentes apresentam concordância.
- **H3** — É possível reduzir atributos com perda média de F1 de até 0,02 em relação ao modelo completo correspondente.
- **H4** — Os rankings e as magnitudes de importância variam entre faixas etárias.

## Dataset e modelos

O [ASD Screening Dataset V3 — All Ages](https://huggingface.co/datasets/rescommons/ASD_V3_all_ages) reúne 4.068 registros de crianças, adolescentes e adultos e 14 preditores originais. A licença e as condições de redistribuição da V3 estão em investigação. Consulte o [cartão local do dataset](docs/DATASET_README.md) e os [detalhes da construção](docs/DATASET_CONSTRUCTION.md).

A Regressão Logística e o Random Forest foram comparados com o DummyClassifier e regras baseadas na soma de A1–A10. A regra com limiares por faixa etária foi um comparador exploratório. O Random Forest completo otimizado foi escolhido antes da avaliação final no teste.

Foram usadas importância por permutação, coeficientes da Regressão Logística, redução de impureza do Random Forest e SHAP, com agregação ao nível dos atributos originais quando aplicável. A análise também incluiu ablação individual e redução por subconjuntos, com seleção interna para Top‑K.

## Organização

| Diretório | Conteúdo |
|---|---|
| `docs/` | Planejamento, protocolo, progresso e documentação do dataset |
| `data/raw/` e `data/processed/` | CSVs de origem e arquivos de partição |
| `src/` e `notebooks/` | Funções reutilizáveis e fluxo experimental |
| `result/tables/` e `result/figures/` | Resultados e visualizações |
| `models/` | Pipeline persistido e metadados locais |
| `tests/` | Testes sintéticos e regressões sobre artefatos |

## Ambiente e dados

O ambiente de referência usa Python 3.12.4 no Windows. As dependências diretas estão em `requirements.txt` e as versões do ambiente em `requirements-lock.txt`. Na raiz, no PowerShell:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
~~~

Obtenha `Child_ASD_Combined.csv`, `Adolescent_ASD_Combined.csv` e `Adult_ASD_Combined.csv` da fonte indicada e coloque-os em `data/raw/`. Preserve essa ordem de consolidação e confira os hashes em [experimental_partitions_metadata.json](data/processed/experimental_partitions_metadata.json). Os hashes textuais normalizam CRLF para LF.

## Sequência de execução

Use o kernel Python da `.venv` e abra os notebooks a partir da raiz ou de `notebooks/`. Para reproduzir artefatos, use uma cópia de trabalho separada dos resultados aprovados. Alguns notebooks escrevem diretamente em `result/`, enquanto outros recusam destinos ocupados. A reprodução completa em ambiente limpo ainda aguarda validação.

| Ordem | Notebook | Entradas e saídas principais |
|---|---|---|
| 01 | [Exploração](notebooks/01_exploratory_analysis.ipynb) | Lê os três CSVs e gera a EDA. A limpeza exploratória usa uma cópia. |
| 02 | [Pré-processamento e partições](notebooks/02_preprocessing.ipynb) | Consolida os CSVs, estabelece grupos e gera o manifesto oficial de desenvolvimento e teste. |
| 03 | [Treinamento](notebooks/03_model_training.ipynb) | Usa o manifesto e gera hiperparâmetros, métricas e previsões OOF de desenvolvimento. |
| 04 | [Importância](notebooks/04_feature_importance.ipynb) | Usa o manifesto e os hiperparâmetros do 03. Gera importâncias por dobra, rankings, SHAP individual e metadados. |
| 05 | [Comparação de rankings](notebooks/05_ranking_comparison.ipynb) | Usa as tabelas do 04 e gera as correlações entre rankings. |
| 06 | [Auditoria dos modelos](notebooks/06_model_audit.ipynb) | Usa manifesto, hiperparâmetros e previsões OOF do 03. Gera diagnósticos e a referência do comparador etário. |
| 07 | [Auditoria de perfis reduzidos](notebooks/07_reduced_profiles_audit.ipynb) | Usa referências do 03 e do 06. Avalia a sensibilidade a dobras agrupadas por perfil reduzido no desenvolvimento. |
| 08 | [Ablação](notebooks/08_feature_ablation.ipynb) | Usa manifesto e referências do 03. Gera rankings internos, métricas e previsões de ablação. |
| 09 | [Avaliação final](notebooks/09_final_evaluation.ipynb) | Usa manifesto, referências de 03, 04 e 06 e a configuração congelada no protocolo. Gera métricas e previsões no teste reservado. |
| 10 | [Persistência](notebooks/10_model_persistence.ipynb) | Ajusta o pipeline congelado no desenvolvimento e usa as 814 previsões do RF em 09 para conferir o recarregamento. |

### Artefatos locais

O notebook 02 pode gerar `data/processed/experimental_partitions.csv` quando ausente. Antes de seguir para o 03, confirme que o SHA-256 normalizado do manifesto é `fac2ea8f5e06c89d0f162883716e95ab9eac92624d8f07886eb5839f175db3f3`. Se o hash divergir, interrompa a reprodução e confira a versão dos dados, a ordem das fontes e o ambiente.

O 03 gera `training_oof_predictions.csv`. O 04 gera as explicações SHAP individuais, o 06 e o 07 geram as saídas detalhadas das auditorias, e o 08 gera as alocações e previsões da ablação. As previsões de teste, os pontos ROC e os resumos granulares do modelo final são gerados pelo 09. O 10 gera `models/random_forest_pipeline.joblib` e `models/model_metadata.json`. Esses artefatos são mantidos localmente. Consulte o protocolo antes de executar a avaliação no teste reservado. Carregue o Joblib somente de origem confiável, com hash verificado e ambiente compatível.

## Testes

Para executar a bateria completa a partir da raiz:

~~~powershell
.\.venv\Scripts\python.exe -B -W always -m unittest discover -s tests -v
~~~

Os testes sintéticos cobrem pré-processamento, métricas, seleção de atributos e tratamento de falhas. Por exemplo, use `-p test_preprocessing_metrics.py` ou `-p test_importance_ablation.py` acrescentado ao comando de descoberta para rodar apenas um desses módulos. A bateria completa também valida o manifesto oficial, as métricas e previsões já exportadas e o Joblib. Essas regressões dependem dos artefatos locais e das permissões de leitura do ambiente.

## Limitações e situação atual

A origem operacional do rótulo e a equivalência das perguntas entre faixas permanecem incertas. Possível circularidade dos rótulos, atalhos demográficos, composição da amostra e perfis repetidos limitam a interpretação e a generalização. A EDA examinou a base completa antes do particionamento, e os hiperparâmetros foram escolhidos nas mesmas dobras de desenvolvimento usadas para a comparação OOF. O desempenho se refere à classificação do rótulo de triagem e não estabelece validade diagnóstica clínica.

**16 de 18 etapas concluídas (88,9%)**. A avaliação final, a persistência e a auditoria complementar foram concluídas. O desenvolvimento da aplicação, etapa 17, permanece pendente. Consulte o [progresso do projeto](docs/progresso.md).
