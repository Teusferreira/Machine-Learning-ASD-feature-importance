
# ASD Screening - Feature Importance

Trabalho final de Aprendizado de Máquina.

## Objetivo

Avaliar o desempenho de modelos supervisionados de classificação aplicados à triagem do Transtorno do Espectro Autista, investigando a influência dos atributos no resultado do teste.

## Dataset

ASD Screening Dataset V3 - All Ages

https://huggingface.co/datasets/rescommons/ASD_V3_all_ages

- 4068 registros
- 14 atributos originais
- Classificação binária
- Crianças, adolescentes e adultos

## Modelos

- Dummy Classifier
- Logistic Regression
- Random Forest
- SVM

## Técnicas de Feature Importance

- Permutation Importance
- Logistic Regression Coefficients
- Impurity-based Importance
- SHAP
- Ablation Study

## Configuração do ambiente

Python 3.12

Instalação das dependências:

    python -m pip install -r requirements.txt

## Dados

Baixar os três arquivos CSV da fonte original e colocá-los na pasta data/raw/.

## Execução

Abrir o notebook notebooks/01_exploratory_analysis.ipynb e executar as células em ordem.

## Limitações

O projeto tem finalidade acadêmica e não constitui uma ferramenta de diagnóstico clínico.
