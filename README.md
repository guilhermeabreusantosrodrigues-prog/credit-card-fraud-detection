# Detecção de Fraudes em Cartões de Crédito

Projeto de Machine Learning desenvolvido em Python para identificar transações fraudulentas em cartões de crédito, utilizando técnicas de análise de dados, classificação, avaliação de modelos e explicabilidade.

## 1. Objetivo do projeto

O objetivo é desenvolver modelos capazes de identificar transações fraudulentas em uma base de dados real.

O principal desafio é o desbalanceamento: aproximadamente 99,83% das transações são normais e apenas 0,17% são fraudulentas.

Nesse cenário, a acurácia não é suficiente para avaliar um modelo. Por isso, o projeto prioriza métricas como Recall, Precision e F1-score da classe fraudulenta.

## 2. Base de dados

Dataset: [Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

O conjunto original possui 284.807 transações e 31 colunas.

Principais variáveis:

- `Time`: momento da transação.
- `Amount`: valor da transação.
- `V1` até `V28`: variáveis transformadas por PCA para proteção da privacidade.
- `Class`: variável-alvo, sendo 0 para transações normais e 1 para fraudes.

O arquivo é carregado diretamente pela URL, não sendo armazenado no repositório.

## 3. Preparação dos dados

As seguintes etapas foram realizadas:

1. Carregamento dos dados com Pandas.
2. Análise exploratória e identificação do desbalanceamento.
3. Verificação de valores ausentes.
4. Identificação e remoção de 1.081 registros duplicados exatos.
5. Transformação da coluna `Amount` utilizando `np.log1p`, criando `Amount_log`.
6. Separação das variáveis de entrada (X) e da variável-alvo (y).
7. Divisão em treinamento (80%) e teste (20%), utilizando `stratify=y`.
8. Padronização das variáveis com `StandardScaler`, ajustado somente nos dados de treinamento.

Após a limpeza, a base ficou com:

- 283.726 transações.
- 283.253 transações normais.
- 473 transações fraudulentas.
- 30 variáveis de entrada.

## 4. Modelos utilizados

Foram treinados e comparados três algoritmos:

- Regressão Logística: modelo baseline.
- Random Forest: conjunto de árvores de decisão utilizando `class_weight='balanced'`.
- XGBoost: algoritmo baseado em árvores de decisão, utilizando `scale_pos_weight` para considerar o desbalanceamento.

## 5. Comparação dos modelos

Resultados obtidos no conjunto de teste:

| Modelo | Precision (fraude) | Recall (fraude) | F1-score |
|---|---:|---:|---:|
| Regressão Logística | 84,85% | 58,95% | 69,57% |
| Random Forest | 95,83% | 72,63% | 82,63% |
| XGBoost | 61,79% | 80,00% | 69,72% |

Métricas complementares:

| Modelo | ROC-AUC | Average Precision |
|---|---:|---:|
| Regressão Logística | 95,32% | 70,10% |
| Random Forest | 94,74% | 80,34% |
| XGBoost | 97,23% | 80,69% |

O Random Forest apresentou o melhor F1-score e a maior precisão entre os modelos avaliados no limiar padrão.

O XGBoost apresentou o maior Recall e os melhores resultados de ROC-AUC e Average Precision.

Esses resultados demonstram o compromisso entre identificar mais fraudes e evitar alertas falsos.

## 6. Pipeline e otimização

Foi criado um Pipeline combinando StandardScaler e Regressão Logística.

Também foi utilizado GridSearchCV com validação cruzada estratificada de três partes.

Melhores parâmetros encontrados:

- `C = 0.01`
- `class_weight = balanced`

Recall médio obtido na validação cruzada: 91,01%.

A avaliação posterior no conjunto de teste apresentou:

| Limiar | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0,5 | 5,65% | 87,37% | 10,62% |
| 0,3 | 2,63% | 87,37% | 5,11% |

A redução do limiar de 0,5 para 0,3 não aumentou a quantidade de fraudes identificadas: em ambos os casos foram encontradas 83 das 95 fraudes.

Entretanto, os falsos positivos aumentaram de 1.385 para 3.071.

Esse experimento demonstra que reduzir o limiar não garante uma melhoria do desempenho geral e que a escolha deve considerar tanto o Recall quanto a Precision.

## 7. Explicabilidade com SHAP

Foi utilizada a biblioteca SHAP para interpretar as decisões do XGBoost.

As análises incluíram:

- Beeswarm Plot para visualizar a influência global das variáveis.
- Waterfall Plot para explicar uma previsão individual.
- Gráfico de importância das variáveis do XGBoost.

A variável V14 apresentou a maior importância no gráfico nativo do XGBoost e também se destacou na análise global SHAP. V4, V8, V11 e V12 também apareceram entre as variáveis relevantes.

No Waterfall Plot, foi possível observar como diferentes características contribuíram para uma previsão individual.

Como as variáveis V1 até V28 foram transformadas por PCA, sua interpretação deve ser feita no contexto estatístico, sem atribuir diretamente um significado original a cada componente.

## 8. Conclusão

O projeto demonstrou como construir um pipeline de detecção de fraudes utilizando Python e Machine Learning.

Os experimentos mostraram que a acurácia isolada não é adequada para avaliar problemas altamente desbalanceados.

O Random Forest apresentou o melhor equilíbrio entre precisão e Recall entre os três modelos iniciais, enquanto o XGBoost apresentou maior capacidade de recuperar fraudes.

Os testes com GridSearchCV e diferentes limiares demonstraram que a otimização de um modelo deve considerar o custo dos falsos positivos e falsos negativos.

A utilização do SHAP permitiu investigar quais variáveis influenciaram as previsões.

## 9. Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook
- Visual Studio Code

## 10. Estrutura do projeto

```text
credit-card-fraud-detection/
│
├── notebooks/
│   └── deteccao_fraudes.ipynb
│
├── README.md
└── requirements.txt
```

## 11. Como executar

Clone o repositório:

```bash
git clone URL_DO_REPOSITORIO
```

Entre na pasta:

```bash
cd credit-card-fraud-detection
```

Crie um ambiente virtual:

```bash
python -m venv .venv
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Abra o notebook `notebooks/deteccao_fraudes.ipynb` no VS Code ou Jupyter e execute as células em ordem.

---

**Projeto desenvolvido como desafio prático de análise de dados e Machine Learning.**