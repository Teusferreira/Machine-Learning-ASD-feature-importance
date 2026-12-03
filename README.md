# ASD Screening — Feature Importance

Trabalho final da disciplina de Inteligência Artificial. Neste projeto, investigamos o uso de modelos supervisionados para classificar registros de triagem do Transtorno do Espectro Autista (TEA) e entender quais atributos mais influenciam as predições.

**[Acessar a aplicação online, sem instalação local](https://triagem-tea-ia.streamlit.app/)** · [Protocolo experimental](docs/protocolo_experimental.md) · [Guia técnico](docs/guia_tecnico.md)

[Assista ao vídeo de apresentação do projeto](https://drive.google.com/file/d/1_4CkGEYRi6ESb0ofcD0Z_HVKnDfG9jZY/view?usp=sharing)

Desenvolvemos uma aplicação em Streamlit que permite experimentar o modelo treinado e visualizar as contribuições dos atributos com SHAP. A aplicação tem finalidade acadêmica: classifica o rótulo de triagem do dataset, não realiza diagnóstico clínico de TEA.

## Dataset e metodologia

Utilizamos o [ASD Screening Dataset V3 — All Ages](https://huggingface.co/datasets/rescommons/ASD_V3_all_ages), consolidado pela Research Commons. A base contém 4.068 registros de crianças, adolescentes e adultos, com 14 atributos de entrada: os dez escores A1–A10, idade, gênero, etnia e histórico de icterícia. O atributo `ASD_label` é o alvo da classificação binária (`YES` ou `NO`).

Comparamos a Regressão Logística e o Random Forest com um DummyClassifier e regras baseadas na soma dos itens A1–A10. Reservamos 814 registros para a avaliação final e utilizamos os outros 3.254 no desenvolvimento. A validação cruzada agrupada em cinco dobras mantém perfis de entrada idênticos no mesmo grupo, evitando que sejam distribuídos entre treino e validação ou entre desenvolvimento e teste.

Investigamos a importância dos atributos com permutação, coeficientes da Regressão Logística, redução de impureza do Random Forest e SHAP. Também realizamos experimentos de ablação, com seleção interna para os subconjuntos Top-K.

O [protocolo experimental](docs/protocolo_experimental.md) detalha as quatro hipóteses: superar o baseline, comparar rankings de importância, avaliar a redução de atributos com perda média de F1 de até 0,02 e investigar diferenças de importância entre faixas etárias. A documentação do dataset está em [DATASET_README](docs/DATASET_README.md) e [DATASET_CONSTRUCTION](docs/DATASET_CONSTRUCTION.md).

## Principais resultados

Selecionamos o Random Forest otimizado por apresentar o melhor desempenho na validação cruzada do protocolo principal, com F1 médio de 93,64%. A escolha foi feita antes de avaliar o conjunto de teste reservado.

| Métrica no conjunto de teste | Random Forest |
|---|---:|
| F1-score da classe positiva | 96,43% |
| Acurácia | 96,19% |
| ROC-AUC | 0,9871 |

No teste de 814 registros, o modelo obteve 364 verdadeiros negativos, 419 verdadeiros positivos, 24 falsos positivos e 7 falsos negativos. Consulte as [métricas finais](result/tables/final_test_metrics.csv), as [matrizes de confusão](result/tables/final_confusion_matrices.csv) e as [figuras](result/figures/).

Os resultados se referem à reprodução dos rótulos do dataset. As auditorias identificaram possíveis sinais de circularidade dos rótulos e atalhos demográficos, o que limita a interpretação clínica do desempenho.

## Como funciona a aplicação

A plataforma oferece dois modos de entrada:

- **Questionário AQ-10:** apresenta adaptações educacionais por faixa etária e converte as respostas em escores binários. A faixa de 1 a 3 anos fica restrita ao modo experimental.
- **Experimental:** permite informar diretamente os dez escores A1–A10 (0 ou 1). Esses códigos não equivalem necessariamente às respostas “Sim” e “Não”.

Nos dois modos, o usuário informa as quatro características adicionais, preenche o formulário e clica em **Classificar**. O sistema apresenta as classes SIM (`YES`) e NÃO (`NO`), suas probabilidades estimadas e, quando disponível, uma explicação individual com SHAP.

O gráfico SHAP mostra quais atributos aumentaram ou diminuíram a probabilidade estimada da classe positiva em relação à referência do modelo. As contribuições não representam causas clínicas de TEA. Incluímos três exemplos sintéticos para experimentar a aplicação sem inserir dados pessoais reais.

Os detalhes da pontuação do questionário, da implementação e das explicações estão no [guia técnico](docs/guia_tecnico.md#implementação-da-aplicação). A aplicação não persiste respostas individuais. A correspondência entre os instrumentos AQ-10 e todos os registros da V3 não foi confirmada.

## Executar localmente

### Windows

O ambiente utilizado no projeto foi Python **3.12.4**. Com acesso autorizado aos materiais, baixe ou clone o repositório e abra o PowerShell na pasta raiz. Confirme que o primeiro comando abaixo mostra Python 3.12.4 antes de criar a `.venv`.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m streamlit run app/main.py --server.address 127.0.0.1
```

Abra o endereço local indicado pelo Streamlit no terminal. Não é necessário treinar o modelo novamente para usar a aplicação. O modelo, seus metadados e o manifesto de partições estão versionados, assim como os demais arquivos usados pelo SHAP. Confira os [artefatos e hashes de referência](docs/guia_tecnico.md#artefatos-da-aplicação).

Validamos a instalação em um ambiente Windows limpo. A equipe também relata testes bem-sucedidos da aplicação online e local em diferentes computadores. O acesso online sem sessão e a instalação em Linux limpo ainda não foram confirmados. O [guia técnico](docs/guia_tecnico.md#linux) contém as instruções para Linux.

## Organização do repositório

| Pasta | Conteúdo |
|---|---|
| [`app/`](app/) | Entrada da aplicação Streamlit |
| [`src/`](src/) | Código reutilizável dos experimentos e da aplicação |
| [`notebooks/`](notebooks/) | Etapas da exploração à persistência do modelo |
| [`data/`](data/) | Dados de origem e partições experimentais |
| [`models/`](models/) | Modelo treinado e metadados |
| [`result/tables/`](result/tables/) | Métricas e resultados experimentais |
| [`result/figures/`](result/figures/) | Gráficos e visualizações |
| [`tests/`](tests/) | Testes automatizados |
| [`docs/`](docs/) | Planejamento, protocolo e documentação técnica |

## Reprodução dos experimentos

Os dez notebooks estão numerados na ordem de execução, desde a análise exploratória até a persistência do modelo. Para reproduzir o trabalho, utilize uma cópia separada do repositório, com as versões de dependências do ambiente original. Alguns notebooks impedem sobrescrever resultados existentes; o guia técnico explica como preparar suas pastas de saída sem remover as referências necessárias.

Mantivemos 18 CSVs fora do GitHub: 11 contêm resultados por registro e sete são agregados, alguns com grupos pequenos ou escores exatos. Os notebooks incluem as rotinas para regenerá-los. Eles não são necessários para utilizar a aplicação.

Consulte o [roteiro completo de reprodução](docs/guia_tecnico.md#reprodução-dos-experimentos), incluindo a ordem dos notebooks, as dependências, os arquivos ignorados e as instruções para regenerar o modelo. A reprodução integral em uma cópia limpa ainda não foi validada.

## Testes automatizados

Implementamos 70 testes para verificar o pré-processamento, as métricas, a seleção de atributos, os artefatos, a inferência, o questionário, as explicações SHAP e a interface. Na execução final em Windows, com todas as referências locais disponíveis, os **70 testes passaram em 17,493 segundos**, sem falhas, erros ou testes ignorados.

O código dos 70 testes está na pasta [`tests/`](tests/). A partir dos arquivos versionados, identificamos 65 testes que não precisam das referências experimentais ignoradas. Os cinco restantes verificam resultados de validação cruzada, avaliação final, curvas ROC, análise de erros e ablação.

- [Executar os 65 testes com os arquivos do GitHub](docs/guia_tecnico.md#executar-os-65-testes-disponíveis-no-download).
- [Regenerar as referências e executar os 70 testes](docs/guia_tecnico.md#executar-os-70-testes-no-ambiente-completo).

A seleção dos 65 testes foi conferida no código, mas não executada separadamente em uma cópia recém-baixada.

## Limitações

O modelo foi treinado para classificar os rótulos de triagem da V3, e não diagnósticos clínicos confirmados. A origem operacional dos rótulos, a possível circularidade, a composição da amostra, os vieses demográficos, os perfis repetidos e a falta de validação externa restringem a interpretação dos resultados. As probabilidades exibidas não são probabilidades clínicas calibradas de autismo.

A análise exploratória foi feita antes da separação do teste. Os hiperparâmetros foram escolhidos nas mesmas dobras de desenvolvimento utilizadas na comparação OOF. Essas condições devem ser consideradas ao interpretar as métricas.

## Fontes e licenciamento

A V3 consolidada é disponibilizada pela Research Commons. Os conjuntos UCI de origem têm licença CC BY 4.0, mas isso não confirma a licença da V3 consolidada nem as permissões de redistribuição dos seus derivados. Os instrumentos AQ-10 são de Allison, Auyeung e Baron-Cohen, do Autism Research Centre da University of Cambridge. A autorização para publicar as adaptações em português continua pendente.

As condições de redistribuição da V3, do modelo, dos metadados, do manifesto e das adaptações do questionário ainda precisam ser esclarecidas. A disponibilidade pública não equivale a autorização. Consulte as [fontes, créditos e pendências de licenciamento](docs/guia_tecnico.md#redistribuição-e-publicação). A publicação e a distribuição dos materiais de terceiros devem ser condicionadas às permissões aplicáveis.
