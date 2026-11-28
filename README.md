# Classificação de resíduos por imagens (TrashNet): MLP vs CNN

Trabalho final de Redes Neurais Artificiais (UNIFOR, 2026).
Autor: João Marcos Menezes Costa (matrícula 2513721).

Estudo com o dataset TrashNet (6 classes, 2.527 imagens em 512 × 384) comparando MLP e CNN em 128 × 96, o efeito de pesos de classe e o efeito da resolução de entrada na CNN (128 × 96, 256 × 192 e 512 × 384).

## Resultados no teste

| Experimento | F1 macro val. | Acurácia teste | F1 macro teste | Parâmetros | Tempo total (s) |
|---|---|---|---|---|---|
| MLP 128×96 | 0,315 | 0,391 | 0,307 | 4.727.942 | 17 |
| MLP 128×96 + pesos | 0,253 | 0,303 | 0,256 | 4.727.942 | 11 |
| **CNN 128×96** (selecionada) | **0,706** | **0,739** | **0,723** | 94.022 | 102 |
| CNN 128×96 + pesos | 0,706 | 0,731 | 0,715 | 94.022 | 102 |
| CNN 256×192 | 0,574 | 0,660 | 0,608 | 94.022 | 311 |
| CNN 512×384 | 0,600 | 0,683 | 0,633 | 94.022 | 1.263 |

Hardware: GPU NVIDIA Tesla T4 (Google Colab), lote 32, semente 42.

## Estrutura

```
trashnet_rna_final.ipynb   notebook único: análise exploratória, divisão, seis treinos, avaliação, figuras e análise de erros
requirements.txt           dependências e versões usadas
metrics/                   tabela_resumo.csv e tabela_por_classe.csv
data/                      eda.json (inspeção do dataset) e versoes.json (versões e hardware)
```

Arquivos grandes (no Google Drive, pasta `trashnet_rna_final`, link abaixo):

```
models/      seis modelos salvos (.keras); as MLPs têm 54 MB cada
histories/   perda e acurácia por época (.json)
metrics/     custo de cada experimento (*_custo.json) e tabelas
preds/       previsões e probabilidades no teste de cada modelo (.csv)
figures/     todas as figuras do artigo
data/        split.csv (divisão 70/15/15 usada em todos os experimentos), eda.json, versoes.json
```

Link da pasta (acesso público por link): https://drive.google.com/drive/folders/1XA7JRN4PzSfu91YKlJHHtf_CcZysWzhp

A pasta também contém `trashnet_rna_final_executado.ipynb`, cópia do notebook com todas as saídas e figuras da execução usada no artigo.

## Dependências

Python 3.13, TensorFlow 2.21, scikit-learn 1.6, NumPy 2.4, pandas 2.2, Pillow 11.3, matplotlib 3.10 (`requirements.txt`). No Colab, todas já vêm instaladas.

## Dados

O notebook baixa automaticamente o `dataset-resized.zip` do repositório oficial do TrashNet (https://github.com/garythung/trashnet). Se o download falhar, baixe o arquivo manualmente e coloque-o em `/content/dataset-resized.zip`.

## Execução completa

1. Abra `trashnet_rna_final.ipynb` no Google Colab e selecione Ambiente de execução > Alterar tipo > GPU T4.
2. Execute todas as células. Com `USE_DRIVE = True`, tudo é salvo em `MyDrive/trashnet_rna_final`. Uma execução interrompida pode ser retomada, porque experimentos já concluídos são pulados.

## Avaliação sem novo treinamento

1. Baixe a pasta `trashnet_rna_final` do link acima e coloque-a em `MyDrive/trashnet_rna_final` (mantendo as subpastas `models/`, `metrics/`, `histories/` e `data/`).
2. Execute o notebook. Como os modelos e os arquivos `*_custo.json` já existem, a função de treino pula os seis experimentos, e as seções 8 a 12 recalculam métricas, matrizes, gráficos e análise de erros a partir dos modelos salvos e de `data/split.csv`.

## Experimentos

| Modelo | Resolução | Pesos de classe | Taxa de aprendizagem |
|---|---|---|---|
| MLP | 128 × 96 | Não | 1e-3 |
| MLP | 128 × 96 | Sim | 1e-3 |
| CNN | 128 × 96 | Não | 1e-3 |
| CNN | 128 × 96 | Sim | 1e-3 |
| CNN | 256 × 192 | Não | 1e-3 |
| CNN | 512 × 384 | Não | 1e-3 |

Early stopping na perda de validação (paciência 10, máximo 100 épocas, restaurando os melhores pesos). Pesos de classe inversamente proporcionais à frequência, calculados só com o treino.

## Referências

- YANG, M.; THUNG, G. Classification of trash for recyclability status. Stanford University, 2016 (CS229).
- THUNG, G. TrashNet. GitHub, 2016. https://github.com/garythung/trashnet
