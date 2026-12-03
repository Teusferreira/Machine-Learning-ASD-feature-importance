# ASD Screening — Feature Importance

**[Acesse a aplicação no Streamlit Community Cloud](https://triagem-tea-ia.streamlit.app/)** — disponível no navegador, sem instalação local.

Segundo relato da equipe, outros usuários testaram com sucesso, em máquinas distintas, tanto a aplicação publicada quanto a execução local a partir do repositório no GitHub.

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
| `app/` | Ponto de entrada Streamlit da entrega |
| `data/raw/` e `data/processed/` | CSVs de origem e arquivos de partição |
| `src/` e `notebooks/` | Funções reutilizáveis e fluxo experimental |
| `result/tables/` e `result/figures/` | Resultados e visualizações |
| `models/` | Pipeline persistido e metadados locais |
| `tests/` | Testes sintéticos e regressões sobre artefatos |

## Aplicação local

**ASD Screening — Machine Learning** é um protótipo acadêmico em Streamlit. Cada envio válido apresenta a classe **SIM** ou **NÃO**, as duas probabilidades estimadas pelo Random Forest aprovado e, quando disponível, uma explicação individual.

As classes **SIM** e **NÃO** correspondem, respectivamente, aos rótulos originais `YES` e `NO` do dataset, preservados no modelo e nos resultados científicos. O resultado representa uma classificação experimental de triagem, não um diagnóstico de TEA. As probabilidades estimam o rótulo do dataset e não são probabilidades clínicas calibradas de autismo.

### Instalação e execução no Windows

1. Com acesso autorizado, baixe ou clone a versão da entrega no GitHub e abra o PowerShell na pasta que contém `app/` e `requirements-lock.txt`.
2. Confirme que `py -3.12 --version` retorna **Python 3.12.4**. Crie a venv e instale as dependências fixadas.

   ~~~powershell
   py -3.12 --version
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
   .\.venv\Scripts\python.exe -m pip check
   ~~~

3. Confira os [três artefatos aprovados](#artefatos-da-aplicação) nos caminhos abaixo. O par do modelo habilita a classificação. O SHAP também usa o manifesto, seus metadados e os três CSVs de origem.

   - `models/random_forest_pipeline.joblib`
   - `models/model_metadata.json`
   - `data/processed/experimental_partitions.csv`

   Os três artefatos já estão versionados nesses caminhos no GitHub. Baixar ou clonar a versão da entrega fornece os arquivos necessários à aplicação completa, sem ZIP complementar. Confira os SHA-256 aprovados na seção de artefatos.
4. Inicie a aplicação e abra o endereço local exibido pelo Streamlit.

   ~~~powershell
   .\.venv\Scripts\python.exe -B -m streamlit run app/main.py --server.address 127.0.0.1
   ~~~

A execução com os artefatos versionados dispensa treinamento e avaliação experimental. As [pendências de redistribuição](#redistribuição-e-publicação) continuam registradas.

| Componente | Responsabilidade |
|---|---|
| `app/main.py` | Ponto de entrada da entrega. Localiza a raiz do projeto e executa `app.py`. |
| `app.py` | Ponto de entrada original e implementação dos formulários, estado da sessão, exemplos sintéticos, resultados e visualizações em Altair. |
| `src/application.py` | Verificação dos dois SHA-256 aprovados, carga em memória dos mesmos bytes verificados, validação dos 14 atributos e inferência com o pipeline completo. |
| `src/questionnaire.py` | Enunciados, seleção por idade, validação das respostas e pontuação das três adaptações educacionais do AQ-10. |
| `src/application_explainability.py` | Seleção do background, construção do explicador e agregação e verificação das contribuições SHAP por entrada. |
| `.streamlit/config.toml` | Barra de ferramentas em modo `viewer` e estatísticas de uso desabilitadas. |
| `tests/test_application.py`, `tests/test_questionnaire.py`, `tests/test_application_explainability.py`, `tests/test_app_interface.py` | Validação, AQ-10, SHAP e fluxo da interface via AppTest, com separação entre simulações e verificações de artefatos locais. |

### Modos de entrada

Os dois modos usam idade, gênero, etnia, histórico de icterícia e os dez escores de A1–A10. A idade aceita inteiros de 1 a 64. As opções categóricas seguem os valores reconhecidos pelo modelo. O modo **Experimental** recebe os escores `0` ou `1` diretamente em qualquer idade. Esses escores são códigos do dataset, sem correspondência universal com respostas «Sim» e «Não».

No modo **Questionário AQ-10**, a idade define a versão. As opções `Concordo totalmente`, `Concordo parcialmente`, `Discordo parcialmente` e `Discordo totalmente` são convertidas em escores binários somente para alimentar o pipeline. Para cada item, a direção indicada abaixo vale `1`, inclusive na opção parcial. A direção oposta vale `0`. Respostas ausentes impedem a classificação. A soma dos escores não é usada como limiar de classificação.

| Idade | Versão e respondente | Concordância vale `1` | Discordância vale `1` |
|---|---|---|---|
| 1–3 | Somente modo Experimental | — | — |
| 4–11 | AQ-10 Infantil, preenchido pelo responsável | A1, A5, A7, A10 | A2, A3, A4, A6, A8, A9 |
| 12–16 | AQ-10 Adolescente, preenchido pelo responsável | A1, A5, A8, A10 | A2, A3, A4, A6, A7, A9 |
| 17–64 | AQ-10 Adulto, autorrelato | A1, A7, A8, A10 | A2, A3, A4, A5, A6, A9 |

As adaptações educacionais seguem a ordem e a polaridade dos instrumentos de Allison, Auyeung e Baron-Cohen, do Autism Research Centre, University of Cambridge. O formulário adolescente de Cambridge indica 12 a 15 anos. O protótipo inclui 16 anos conforme a documentação do ASDTests. A correspondência entre os instrumentos e todos os registros da V3 permanece incerta. O treinamento usou os escores fornecidos pela V3, incluindo registros de 1 a 3 anos. Como o instrumento subjacente a esses registros ainda não foi confirmado, essa faixa fica restrita à entrada experimental e o protótipo não implementa Q-CHAT-10. [AQ-10 Infantil](https://docs.autismresearchcentre.com/tests/AQ10-Child.pdf) · [AQ-10 Adolescente](https://docs.autismresearchcentre.com/tests/AQ10-Adolescent.pdf) · [AQ-10 Adulto](https://docs.autismresearchcentre.com/tests/AQ10.pdf) · [Allison et al. (2012)](https://doi.org/10.1016/j.jaac.2011.11.003) · [Documentação do ASDTests](https://pmc.ncbi.nlm.nih.gov/articles/PMC6545188/)

### Exemplos e explicações individuais

Os exemplos abaixo são sintéticos. Carregar um exemplo preenche o modo ativo sem executar a inferência. A classificação ocorre ao clicar em **Classificar**. **Limpar formulário** remove os campos preenchidos e os resultados do envio anterior.

| Perfil | Idade, gênero, etnia, icterícia | A1–A10 | Classe | P(NÃO) | P(SIM) |
|---|---|---|---|---:|---:|
| Criança | `7`, `f`, `asian`, `no` | `1,0,1,0,1,0,1,0,1,0` | `SIM` | 0,395 | 0,605 |
| Adolescente | `14`, `m`, `unknown`, `yes` | `0,0,1,0,0,1,0,0,1,0` | `NÃO` | 0,670 | 0,330 |
| Adulto | `32`, `m`, `white european`, `no` | `1,1,0,1,1,0,1,1,0,1` | `SIM` | 0,450 | 0,550 |

O `TreeExplainer` usa a abordagem `interventional` na escala de P(SIM), correspondente ao rótulo interno `YES`. A referência contém **100 registros do desenvolvimento**, selecionados sem reposição com `random_state=42` após a validação do manifesto e dos CSVs originais. Registros do teste ficam fora dessa amostra. O pré-processador ajustado transforma a referência e a entrada em 27 colunas. O módulo soma as contribuições com sinal nos 14 atributos originais, verifica a preservação da soma e confirma que referência mais contribuições reconstrói P(SIM), com `rtol=1e-5` e `atol=1e-6`. O gráfico mostra contribuições assinadas em pontos percentuais. Se a explicação estiver indisponível, a classificação permanece visível.

O gráfico descreve o comportamento do modelo em relação à amostra de referência. As contribuições não identificam causas clínicas do TEA. O protótipo não persiste respostas individuais nem exporta a amostra de referência. A origem dos rótulos, a representatividade da amostra, os vieses demográficos e a generalização sem validação externa limitam o uso dos resultados.

Abaixo do gráfico, a interface mostra a probabilidade de referência, as somas positiva e negativa, a probabilidade reconstruída e a estimativa do pipeline. As somas usam `math.fsum` sobre os valores originais. As contribuições deslocam a referência em pontos percentuais e não precisam totalizar 100%. Pequenas diferenças ao somar os números exibidos podem decorrer do arredondamento de apresentação. O gráfico mantém as barras azuis e vermelhas, os valores em negrito e uma paleta fixa com fundo opaco para assegurar contraste nos dois temas.

## Ambiente e dados

O ambiente de referência usa Python **3.12.4** no Windows. A aplicação e os testes correspondentes usam Streamlit **1.67.0**, Altair **6.3.0**, SHAP **0.54.1**, pandas **3.1.1**, NumPy **2.5.5**, scikit-learn **1.9.1**, SciPy **1.18.1** e Joblib **1.6.0**. Matplotlib **3.11.2** é usado no fluxo experimental. Os testes usam `unittest` da biblioteca padrão e o AppTest incluído no Streamlit. As dependências diretas estão em `requirements.txt`, e as versões do ambiente Windows em `requirements-lock.txt`.

### Validação em ambiente limpo no Windows

A instalação foi validada em uma cópia isolada com uma nova `.venv` e Python 3.12.4. O pip leu o lock em UTF-16 com BOM diretamente e instalou as **127 dependências nas versões fixadas**. O `pip check` não apontou inconsistências, e os três artefatos coincidiram com os SHA-256 aprovados. A execução de `app/main.py`, os seis envios sintéticos nos dois modos e o SHAP foram validados. A inspeção visual no navegador foi aprovada nessa etapa, antes da tradução final das classes.

### Linux

Os arquivos de dependências estão em UTF-16 com BOM. O procedimento abaixo gera uma cópia UTF-8 do lock e retira `pywinpty`, exclusivo do Windows. O lock Windows também não fixa `ptyprocess`, exigido pelo fluxo Jupyter em sistemas não Windows. A instalação em Linux ainda não foi validada em ambiente limpo.

~~~bash
python3.12 -m venv .venv
.venv/bin/python - <<'PY'
from pathlib import Path

lines = Path("requirements-lock.txt").read_text(encoding="utf-16").splitlines()
portable = [line for line in lines if not line.strip().lower().startswith("pywinpty==")]
Path(".venv/requirements-linux.txt").write_text("\n".join(portable) + "\n", encoding="utf-8")
PY
.venv/bin/python -m pip install -r .venv/requirements-linux.txt
.venv/bin/python -m pip check
~~~

### Inicialização local no Linux

Na raiz do projeto, com o par de artefatos aprovado disponível em `models/`, inicie o Streamlit por `app/main.py` e abra o endereço de loopback exibido no terminal. A execução a partir da raiz aplica `.streamlit/config.toml`. Para o SHAP, também são necessários o manifesto, seus metadados e os três CSVs originais descritos abaixo. A aplicação pode classificar quando esses arquivos do SHAP estiverem indisponíveis, desde que o par do modelo esteja íntegro.

~~~bash
.venv/bin/python -B -m streamlit run app/main.py --server.address 127.0.0.1
~~~

O ponto de entrada original continua disponível. Para usá-lo, substitua `app/main.py` por `app.py` no comando da sua plataforma. Ambos executam a mesma implementação.

Os três CSVs versionados ficam em `data/raw/`. Se precisar recuperá-los de uma fonte autorizada, confira os hashes em [experimental_partitions_metadata.json](data/processed/experimental_partitions_metadata.json). A ordem de consolidação é `Child_ASD_Combined.csv`, `Adolescent_ASD_Combined.csv` e `Adult_ASD_Combined.csv`. Os hashes textuais normalizam CRLF para LF.

## Reprodução dos experimentos

A reprodução integral deve ocorrer em **uma cópia separada do projeto**, com o ambiente do lock e o kernel Python dessa cópia. Abra os notebooks a partir da raiz ou de `notebooks/`. Mantenha a cópia de entrega como referência dos resultados aprovados. A reprodução integral dos experimentos em ambiente limpo permanece pendente.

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

### Regeneração dos 18 resultados ignorados

Com os três CSVs de origem e o manifesto verificados, execute **03 → 04 → 06 → 07 → 08 → 09** para regenerar os arquivos abaixo em `result/tables/`. Para a reprodução integral, siga a sequência 01 a 10 da tabela anterior. O 01 gera a exploração, o 02 verifica ou gera as partições, o 05 gera as comparações de rankings e o 10 reproduz a persistência. Esses quatro notebooks não geram arquivos da lista de 18.

| Notebook | Entradas a preservar na cópia | Arquivos regenerados |
|---|---|---|
| 03 | CSVs originais, manifesto e seus metadados. | `training_oof_predictions.csv` |
| 04 | CSVs, manifesto e `training_best_hyperparameters.json` do 03. | `feature_importance_shap_individual.csv` |
| 06 | CSVs, manifesto, hiperparâmetros e predições OOF do 03. | `audit_age_baseline_predictions.csv`, `audit_hamming_metrics.csv`, `audit_nearest_profiles.csv`, `audit_reproduction_predictions.csv`, `audit_zero_scores_by_ethnicity.csv`, `audit_zero_scores_joint.csv` |
| 07 | CSVs, manifesto, hiperparâmetros e predições OOF do 03, além dos agregados `audit_feature_sets_*` do 06. | `audit_reduced_profiles_grouped_assignments.csv`, `audit_reduced_profiles_official_overlap_by_record.csv`, `audit_reduced_profiles_predictions.csv` |
| 08 | CSVs, manifesto, hiperparâmetros e predições OOF do 03. | `ablation_internal_assignments.csv`, `ablation_oof_predictions.csv` |
| 09 | CSVs, manifesto e seus metadados, hiperparâmetros e métricas de validação do 03, metadados de importância do 04 e agregados do comparador etário do 06. | `final_model_errors_by_age_and_sum.csv`, `final_model_score_summary.csv`, `final_model_scores_by_age_and_outcome.csv`, `final_roc_points.csv`, `final_test_predictions.csv` |

**Proteções de saída.** Na cópia de reprodução, mova para fora dos diretórios de exportação as saídas anteriores indicadas abaixo. Preserve as entradas de cada etapa e os resultados recém-gerados de que as etapas seguintes precisam. Os notebooks 03, 04 e 06 podem regravar suas próprias saídas na cópia de reprodução.

- **02.** Mantém manifesto e metadados existentes quando o conteúdo coincide. Se divergir, confira dados, versões e ordem das fontes antes de continuar.
- **07.** Recusa exportar se algum destino já existir. Separe as saídas `audit_reduced_profiles_*` de `result/tables/`. Preserve as entradas `audit_feature_sets_*` do 06.
- **08 e 09.** Interrompem se houver arquivos com prefixo `ablation_` ou `final_`, respectivamente, em `result/tables/` ou `result/figures/`. Separe as saídas do prefixo correspondente antes de iniciar cada notebook.
- **10.** Recusa o ajuste se qualquer um dos dois destinos do modelo já existir. Se for reproduzir a persistência, separe o par presente em `models/` da cópia de reprodução. Preserve o par aprovado da entrega e as predições do 09 usadas para conferência.

Compare as saídas regeneradas com as referências aprovadas. A existência do código de geração permite repetir o procedimento. A identidade dos 18 arquivos regenerados em um ambiente limpo ainda precisa ser verificada.

### Artefatos da aplicação

O notebook 02 pode gerar `data/processed/experimental_partitions.csv` quando ausente. Antes de seguir para o 03, confirme que o SHA-256 normalizado do manifesto é `fac2ea8f5e06c89d0f162883716e95ab9eac92624d8f07886eb5839f175db3f3`. Se o hash divergir, interrompa a reprodução e confira a versão dos dados, a ordem das fontes e o ambiente.

O manifesto, `models/random_forest_pipeline.joblib` e `models/model_metadata.json` estão versionados. Consulte o protocolo antes de executar a avaliação no teste reservado. Carregue o Joblib somente de origem confiável, com hash verificado e ambiente compatível.

**Recuperação.** Restaure o par aprovado de uma cópia local confiável e não altere seus bytes. Calcule o SHA-256 de ambos sobre os bytes originais, inclusive do JSON. Essa verificação é distinta da normalização de fim de linha usada pelos artefatos textuais experimentais. A aplicação rejeita pares divergentes antes de desserializar o Joblib.

| Arquivo em `models/` | SHA-256 aprovado |
|---|---|
| `random_forest_pipeline.joblib` | `a4c2794e526959e830ec8bfe437830d713ddfb9f72d72c6f9cb50e54fd4277fc` |
| `model_metadata.json` | `74af5facbadf828085cc1cc90a69957476da9c4c5c469bace0758df0d23a95dc` |

**Regeneração.** Use uma cópia de trabalho separada, com destinos livres e os CSVs conferidos. O notebook 02 gera o manifesto e seus metadados e recusa sobrescrever uma versão existente divergente. Para regenerar o par, o notebook 10 precisa do manifesto, seus metadados, dos três CSVs, de `training_best_hyperparameters.json` do 03, de `feature_importance_metadata.json` do 04 e de `final_test_predictions.csv` do 09. Se faltarem referências do 09, recupere as saídas autorizadas ou siga a sequência a partir de 03, 04 e 06, conforme o protocolo. O notebook 10 recusa destinos do modelo já ocupados. Ele ajusta a configuração congelada no desenvolvimento e compara o recarregamento com as 814 previsões de referência, sem usar o teste para ajuste. Execute a regeneração somente no fluxo experimental aprovado.

Mesmo que as previsões coincidam, diferenças de ambiente ou serialização podem produzir outros hashes. Em caso de divergência, mantenha o par regenerado separado e use a cópia aprovada ou submeta o novo par a validação explícita. A reprodução integral em ambiente limpo continua pendente.

Na auditoria de reprodutibilidade, o manifesto regenerado foi idêntico byte a byte ao oficial. O Random Forest ajustado apenas nos 3.254 registros de desenvolvimento reproduziu as classes e probabilidades dos 814 registros de teste na venv de referência. Os grupos das duas partições eram disjuntos. A igualdade das predições não estabelece igualdade dos bytes do modelo serializado.

## Testes

### Executar os 65 testes disponíveis no download

Na raiz do projeto, com as dependências instaladas, execute no PowerShell:

~~~powershell
@'
import unittest

prefix = "test_export_regression.ExportRegressionTests."
excluded = {prefix + name for name in (
    "test_training_oof_metrics_and_fold_means",
    "test_final_metrics_and_confusion_matrices_from_existing_predictions",
    "test_final_roc_and_overlap",
    "test_final_error_counts_by_age_and_sum",
    "test_ablation_metrics_and_paired_deltas",
)}

def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item

loader = unittest.TestLoader()
tests = list(iter_tests(loader.discover("tests")))
if loader.errors:
    raise SystemExit("\n".join(loader.errors))
ids = {test.id() for test in tests}
if len(tests) != 70 or len(ids) != 70 or not excluded <= ids:
    raise SystemExit("Unexpected test discovery result.")

selected = unittest.TestSuite(test for test in tests if test.id() not in excluded)
result = unittest.TextTestRunner(verbosity=2).run(selected)
raise SystemExit(0 if result.wasSuccessful() else 1)
'@ | .\.venv\Scripts\python.exe -B -W always -
~~~

As cinco exclusões são métodos de `test_export_regression.ExportRegressionTests`. A tabela mostra as referências não versionadas exigidas por cada método, todas em `result/tables/`.

| Regressão excluída | Arquivos exigidos |
|---|---|
| `test_training_oof_metrics_and_fold_means` | `training_oof_predictions.csv` |
| `test_final_metrics_and_confusion_matrices_from_existing_predictions` | `final_test_predictions.csv` |
| `test_final_roc_and_overlap` | `final_test_predictions.csv`, `final_roc_points.csv` |
| `test_final_error_counts_by_age_and_sum` | `final_test_predictions.csv`, `final_model_errors_by_age_and_sum.csv` |
| `test_ablation_metrics_and_paired_deltas` | `ablation_oof_predictions.csv` |

### Executar os 70 testes no ambiente completo

Disponibilize as cinco referências distintas da tabela em `result/tables/`, com acesso autorizado ou por regeneração na cópia de reprodução. Execute a suíte a partir da raiz dessa cópia:

~~~powershell
.\.venv\Scripts\python.exe -B -W always -m unittest discover -s tests -v
~~~

No Linux:

~~~bash
.venv/bin/python -B -W always -m unittest discover -s tests -v
~~~

Os testes sintéticos cobrem pré-processamento, métricas, seleção de atributos e tratamento de falhas. A aplicação dispensa as cinco referências experimentais da tabela. Para rodar apenas os testes de interface com recursos simulados, acrescente `-p test_app_interface.py` ao comando de descoberta.

Após a reordenação das etnias e a tradução das classes, a suíte no **ambiente completo em Windows**, com as referências locais disponíveis, registrou **70 testes aprovados em 17,493 s**, com **zero falhas, erros ou testes ignorados** e código de saída `0`. Foram registrados nove avisos `missing ScriptRunContext` do Streamlit e um `ResourceWarning` de limpeza implícita de diretório temporário. Os três SHA-256 aprovados permaneceram iguais após a suíte. A validação adicional via AppTest confirmou que, nos seis envios sintéticos, as probabilidades, o valor de referência e as 14 contribuições SHAP permaneceram exatamente iguais aos da interface anterior.

## Limitações e situação atual

A origem operacional do rótulo e a equivalência das perguntas entre faixas permanecem incertas. Possível circularidade dos rótulos, atalhos demográficos, composição da amostra e perfis repetidos limitam a interpretação e a generalização. A EDA examinou a base completa antes do particionamento, e os hiperparâmetros foram escolhidos nas mesmas dobras de desenvolvimento usadas para a comparação OOF. O desempenho se refere à classificação do rótulo de triagem e não estabelece validade diagnóstica clínica.

Os ajustes da aplicação e a validação em Windows limpo foram concluídos. Os artefatos da aplicação estão versionados, e as pendências sobre direitos dos materiais continuam em revisão. O [registro de progresso](docs/progresso.md) documenta as atividades do projeto.

## Redistribuição e publicação

### Fontes, créditos e licenças

- A fonte experimental é a V3 consolidada por Research Commons. Seu cartão atribui a V1 aos conjuntos de Fadi Thabtah no UCI Machine Learning Repository e a V2 ao conjunto suplementar da University of Arkansas. O UCI declara **CC BY 4.0** para seus conjuntos infantil, adolescente e adulto. A licença confirmada se aplica às versões do UCI. As condições da V3 consolidada e de seus derivados continuam em revisão. [Cartão da V3](https://huggingface.co/datasets/rescommons/ASD_V3_all_ages) · [UCI Infantil](https://archive.ics.uci.edu/dataset/419/autistic%2B) · [UCI Adolescente](https://archive.ics.uci.edu/dataset/420/autism%2Bscreening%2Badolescent) · [UCI Adulto](https://archive.ics.uci.edu/dataset/426/autism%2Bscreening%2Badult)
- Os instrumentos AQ-10 são creditados a Allison, Auyeung e Baron-Cohen, do Autism Research Centre, University of Cambridge. O centro informa disponibilidade para uso sem fins lucrativos, incluindo pesquisa e educação. A autorização para publicar as adaptações em português continua pendente. [Allison et al. (2012)](https://doi.org/10.1016/j.jaac.2011.11.003) · [AQ-10 Infantil](https://www.autismresearchcentre.com/tests/autism-spectrum-quotient-10-items-aq-10-child/) · [AQ-10 Adolescente](https://www.autismresearchcentre.com/tests/autism-spectrum-quotient-10-items-aq-10-adolescent/) · [AQ-10 Adulto](https://www.autismresearchcentre.com/tests/autism-spectrum-quotient-10-items-aq-10-adult/)
- Os metadados das versões instaladas declaram Apache-2.0 para Streamlit, MIT para SHAP e BSD-3-Clause para pandas, scikit-learn e Joblib. Essas licenças se referem aos respectivos pacotes.

| Material | Situação da entrega |
|---|---|
| Dataset V3 | A procedência e as condições de redistribuição ainda precisam ser confirmadas. Os três CSVs de `data/raw/` já são rastreados. A revisão deve abranger esses arquivos, as saídas salvas dos notebooks e o histórico do Git. |
| Joblib e JSON aprovados | Estão versionados no GitHub. A autorização de redistribuição de ambos permanece pendente. Confira os bytes e os hashes aprovados ao recuperar o par. |
| Manifesto experimental | Está versionado no GitHub. A autorização de redistribuição permanece pendente. O notebook 02 pode regenerá-lo a partir dos CSVs verificados. |
| Outros resultados experimentais | Os 18 arquivos de previsões, alocações, explicações e agregados granulares continuam ignorados. |
| Adaptações do AQ-10 | A autorização para publicar o código com os enunciados e outros materiais que os reproduzam continua pendente. |

As 18 exclusões preservam duas classes de resultados. Os **11 arquivos individualizados** contêm `record_id`, que permite associar partições, predições, escores ou explicações à linha correspondente do dataset. Os **sete arquivos agregados** não têm essa chave. Alguns ainda revelam contagens de grupos pequenos ou escores exatos, e os demais permanecem excluídos por precaução. Esses resultados podem ser regenerados conforme o [roteiro experimental](#regeneração-dos-18-resultados-ignorados).

A disponibilidade pública de uma fonte ou dos arquivos neste repositório não estabelece autorização para redistribuir a V3, o modelo, o manifesto ou as adaptações.
