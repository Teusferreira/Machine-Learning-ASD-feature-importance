
# ASD Screening - Feature Importance

Trabalho final de Aprendizado de Máquina.

## Objetivo

Avaliar o desempenho de modelos supervisionados de classificação aplicados à triagem do Transtorno do Espectro Autista, investigando a influência dos atributos no resultado do teste.

## Dataset

ASD Screening Dataset V3 - All Ages

https://huggingface.co/datasets/rescommons/ASD_V3_all_ages

- 4068 registros
- 14 atributos originais
- Classificação binária do rótulo `ASD_label` fornecido pelo dataset. O procedimento original de rotulagem e a existência de confirmação diagnóstica independente permanecem por verificar.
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

Use Python 3.12.4, a versão registrada no ambiente da EDA. Na raiz do repositório, crie a `.venv` caso ainda não exista e instale as versões fixadas em `requirements-lock.txt`. No PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## Dados

Baixar os três arquivos CSV da fonte original e colocá-los na pasta data/raw/.

## Execução

Abra `notebooks/01_exploratory_analysis.ipynb` a partir da raiz do repositório ou do diretório `notebooks/`. Selecione o kernel Python da `.venv`, reinicie o kernel e execute as células de cima para baixo.

O notebook verifica a presença dos CSVs e cria `result/figures/` antes de exportar os gráficos. A base consolidada de 4.068 registros permanece em `df`. O tratamento exploratório fica em `df_clean_experimental`.

## Limitações

O projeto tem finalidade acadêmica e não constitui uma ferramenta de diagnóstico clínico.
