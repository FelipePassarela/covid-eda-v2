# 🧬 COVID-EDA v2

Projeto de análise exploratória de variantes genéticas e classificação binária de COVID longa em uma base de participantes não vacinados. Os notebooks exploram a qualidade dos dados e a relação entre os loci genéticos e o desfecho `Long_COVID`. A linha de comando cobre a preparação dos dados, a busca de hiperparâmetros com Optuna, o treinamento, a avaliação e a interpretação dos modelos com SHAP.

## 📦 Instalação

O projeto usa Python 3.13. Com o Git e o `uv` instalados, clone o repositório e sincronize as dependências a partir do `uv.lock`. [Instalação do uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/FelipePassarela/covid-eda-v2.git
cd covid-eda-v2
uv sync --locked
```

Execute os comandos a seguir na raiz do repositório.

Use `uv run covid-common --help`, `uv run covid-model --help` ou `uv run covid-tuning --help` para listar os subcomandos de cada pacote.

## 🗂️ Dados

Coloque uma cópia local de `longa_nao_vacinados.csv` em `data/raw/`. O esquema esperado inclui `id` para identificar cada amostra, `Long_COVID` para o desfecho binário (`0` ou `1`) e colunas com prefixo `chr` para os loci genéticos. Os CSVs em `data/` são ignorados pelo Git.

```bash
uv run covid-common split
```

Por padrão, `covid-common split` grava `data/interim/train.csv` e `data/interim/test.csv` com uma divisão estratificada de 80% para treino e 20% para teste, usando a semente 42. Consulte `uv run covid-common split --help` para informar outro arquivo de entrada ou ajustar a divisão.

## 📊 Treinamento, avaliação e interpretação

As etapas de experimentação registram resultados no projeto `covid` do Weights & Biases (W&B). Para manter os registros locais em `wandb/`, defina `WANDB_MODE=offline` no terminal antes de executar os exemplos.

```powershell
$env:WANDB_MODE = "offline"
```

Em Bash ou Zsh, use `export WANDB_MODE=offline`. Para acompanhar as execuções no W&B online, use `uv run wandb login` em uma sessão com o modo padrão.

```bash
uv run covid-model train pipeline=xgboost
uv run covid-model eval models/xgboost-tree.joblib
uv run covid-model explain models/xgboost-tree.joblib --data-path data/interim/test.csv
```

`train` usa a partição de treino e salva o pipeline ajustado em `models/`. `eval` usa a partição de teste por padrão e apresenta MCC, acurácia balanceada, ROC AUC, recall, precisão e F1, nessa ordem. `explain` registra um gráfico beeswarm e a importância média absoluta de cada variável segundo SHAP.

Os pipelines disponíveis incluem um baseline `dummy`, regressão logística, SVM, XGBoost, LightGBM e CatBoost. Para ajustar o limiar de decisão durante o treinamento, acrescente `tune_threshold=true` ao comando `train`. Por padrão, esse ajuste maximiza o MCC nos dados de treino com 5 repetições de 5 folds estratificados. Use `tuning_scoring` para alterar a métrica e `threshold_cv.n_splits`, `threshold_cv.n_repeats`, `threshold_cv.n_jobs` e `seed` para configurar a validação cruzada.

Os pipelines com `SelectKBest` usam informação mútua discreta (`mutual_info_classif(discrete_features=True)`) para pontuar os genótipos após a imputação. A quantidade de variantes depende do pipeline. Por exemplo, `xgboost-selectk` seleciona 50 variantes e `xgboost-selectk-mrmr` pré-seleciona 250 antes do mRMR.

## 🔍 Busca de hiperparâmetros

`tune` usa validação cruzada estratificada e repetida para buscar hiperparâmetros. O Optuna maximiza a média da primeira métrica de `search.scoring`. Por padrão, maximizar `neg_log_loss` equivale a minimizar o log-loss das probabilidades previstas. Nos relatórios, valores de `neg_log_loss` mais próximos de zero indicam melhor desempenho.

`eval-tune` estima o desempenho da busca com validação cruzada aninhada. A busca ocorre nos folds internos estratificados. Nos folds externos estratificados e repetidos, todas as métricas de `search.scoring` são avaliadas. O coeficiente de correlação de Matthews (MCC, `matthews_corrcoef`) continua sendo a métrica principal de classificação e o objetivo padrão do ajuste opcional de limiar em `train`. Quando a classe positiva é majoritária, prever sempre positivo pode produzir F1 alto. Nesse caso, o MCC calculado pelo scikit-learn é zero.

Os exemplos usam `dataset=interim` para reservar `data/interim/test.csv` para a avaliação final. Cada busca é limitada a três tentativas para demonstrar o fluxo. As configurações padrão dos dois comandos usam `dataset=raw`.

```bash
uv run covid-tuning tune dataset=interim search=xgboost-selectk search.n_searches=3 search.n_fold_repeats=1 search.n_jobs=1
uv run covid-tuning eval-tune dataset=interim search=xgboost-selectk search.n_searches=3 outer_cv.n_repeats=1 outer_cv.n_jobs=1
```

O W&B registra os melhores parâmetros da busca e as métricas por fold externo da avaliação aninhada. Para aplicar os parâmetros escolhidos ao treinamento final, configure o pipeline usado por `train` em [packages/common/src/covid_common/conf/pipeline/](packages/common/src/covid_common/conf/pipeline/). As opções de busca estão em [packages/tuning/src/covid_tuning/conf/search/](packages/tuning/src/covid_tuning/conf/search/). Os comandos `tune`, `eval-tune` e `train` usam Hydra e aceitam `--cfg job` para inspecionar a configuração e `wandb.group=<nome>` para agrupar execuções.

O `eval-tune` calcula a estabilidade SHAP por padrão. Use `shap_stability.enabled=false` para desativar a análise. A configuração `shap_stability.top_k` define quantas variáveis entram no ranking de cada fold (10 por padrão) e `shap_stability.background_size` limita a amostra de referência. O W&B registra as tabelas `per_fold` e `per_feature` e as figuras abaixo em `result/shap_stability/`.

Cada gráfico mostra até 20 variáveis por padrão. Os três rankings são calculados sobre todas as variáveis selecionadas pelo menos uma vez, antes do corte de exibição.

| Figura | Critério de ordenação |
| --- | --- |
| `feature_frequencies` | Frequência no Top-K em ordem decrescente, seguida pela frequência de seleção. Ambas usam todos os folds externos. |
| `importance_ranking` | Média de SHAP absoluto em ordem decrescente, considerando somente os folds em que a variável foi selecionada. Os rótulos indicam quantos desses folds houve sobre o total. |
| `combined_ranking` | Contribuição SHAP no Top-K em ordem decrescente. Os painéis mostram as duas frequências e a importância nas escalas originais. |

A coluna `top_k_importance` de `per_feature` substitui `mean_rank`. Para cada variável, somamos as médias de |SHAP| dos folds em que ela entrou no Top-K e dividimos pelo número total de folds externos. Folds em que a variável ficou fora do Top-K ou não foi selecionada contribuem com zero. Por exemplo, se as únicas presenças no Top-10 tiveram médias de 0,06 e 0,03 em uma execução com 30 folds, a pontuação é (0,06 + 0,03) / 30 = 0,003.

O terceiro painel continua mostrando a média de |SHAP| em todos os folds que selecionaram a variável. A ordenação combinada usa a pontuação acima e desempata pela maior frequência no Top-K, depois pela maior frequência de seleção e por fim pelo nome em ordem alfabética. As três posições individuais continuam disponíveis na tabela, com posição média nos empates.

As figuras complementares seguem a ordem de `feature_frequencies`. O gráfico `feature_importance` mostra a distribuição da média de `|SHAP|` nos folds em que a variável foi selecionada. Usa violinos com caixa interna para pelo menos três observações com variação e traços nos demais casos. O `fold_heatmap` mostra a importância em cada fold, com células cinza quando a variável ficou de fora e pontos que marcam o Top-K.

No `result/shap_stability/sample_beeswarm`, cada rótulo individual mostra as duas contagens sobre o total de folds externos. O agrupamento e as cores seguem o padrão do SHAP. O eixo horizontal mostra o SHAP médio com sinal nos folds em que a amostra estava no teste externo e a variável foi selecionada. A cor usa o valor original da variável na amostra. A tabela `per_sample` fica disponível no resultado Python com a posição da amostra, o valor original da variável e o número de explicações que entraram na média.

O Typer oferece `--install-completion` na CLI de cada pacote para completar os nomes dos subcomandos. O script de autocompletar dos overrides do Hydra para Bash pressupõe um executável por comando.

Para comparar modelos, salve a tabela `result/outer_cv_report` de cada modelo como CSV, com uma linha por fold externo e uma coluna para a métrica desejada. No modo offline, os campos `columns` e `data` da tabela ficam nos arquivos `outer_cv_report_*.table.json` em `wandb/offline-run-*/files/media/table/result/`.

Passe os CSVs ao `boxplot` para gerar `reports/tuning-evaluation/boxplot.png`. O gráfico usa `test_matthews_corrcoef` por padrão. Para comparar outra métrica, acrescente, por exemplo, `--metric test_balanced_accuracy`.

```bash
uv run covid-tuning boxplot reports/cv/xgboost.csv reports/cv/logistic-regression.csv
```

## 📓 Notebooks

Instale as dependências dos notebooks com `uv sync --locked --group notebooks`. Abra os notebooks no Jupyter ou em um editor compatível e selecione o kernel Python da `.venv`. A maioria das análises usa a partição de treino gerada por `covid-common split`.

| Notebook | Conteúdo |
| --- | --- |
| [01_schema.ipynb](notebooks/01_schema.ipynb) | Colunas, tipos e estrutura do CSV |
| [02_quality.ipynb](notebooks/02_quality.ipynb) | Consistência, dados ausentes e variância dos loci |
| [03_univariate.ipynb](notebooks/03_univariate.ipynb) | Distribuição das variantes e equilíbrio entre classes |
| [04_bivariate.ipynb](notebooks/04_bivariate.ipynb) | Relação entre loci e o desfecho |
| [05_cleaning.ipynb](notebooks/05_cleaning.ipynb) | Exploração da limpeza dos dados |
| [06_embeddings.ipynb](notebooks/06_embeddings.ipynb) | Projeções dos dados em dimensões reduzidas |
| [07_training.ipynb](notebooks/07_training.ipynb) | Experimentos de treinamento |

## 🛠️ Desenvolvimento

Os membros do workspace compartilham o `uv.lock` da raiz.

| Pacote | Responsabilidade |
| --- | --- |
| [`covid-common`](packages/common/) | CLI com `split`, preparação de dados e pipelines compartilhados. |
| [`covid-eda`](packages/eda/) | Qualidade dos dados, análises univariada e bivariada e seleção por q-value. |
| [`covid-tuning`](packages/tuning/) | CLI com `tune`, `eval-tune` e `boxplot`. |
| [`covid-model`](packages/model/) | CLI com `train`, `eval` e `explain`. |

`covid-tuning` e `covid-model` dependem de `covid-common`. Para selecionar um pacote em particular, use `uv run --package covid-tuning covid-tuning tune --cfg job` ou `uv run --package covid-model covid-model train --cfg job`. A análise exploratória pode ser instalada separadamente com `uv sync --locked --package covid-eda`.

- Cada pacote mantém os próprios testes em `packages/<pacote>/tests/`. Use `uv run pytest packages/model/tests` para rodar só os testes de modelagem.
- [docs/](docs/) contém diagramas PlantUML da análise exploratória, da busca, da avaliação aninhada e da interpretação.

```bash
uv run pytest
uv run ty check
uv run ruff check .
uv run ruff format --check .
uv run --locked lint-imports
```

O CI roda o pytest e o ty nos pull requests e nos pushes para a branch `main`. O ty verifica o código e os testes dos pacotes; os notebooks ficam fora dessa checagem.

Os únicos imports permitidos entre membros do workspace são de `covid-eda`, `covid-model` e `covid-tuning` para `covid-common`. O Import Linter verifica essa regra nos pull requests e nos pushes para a branch `main`.

Para habilitar o Ruff antes de cada commit, execute `uv run pre-commit install`.
