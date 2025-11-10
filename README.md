# previsao_imoveis_mlflow
Exercício de previsão de preços com o MLflow

# 🏡 Projeto MLOps: Regressão de Preços de Imóveis (California Housing)

Este projeto demonstra um pipeline completo de Machine Learning (MLOps) focado em **Regressão**, utilizando o **MLflow** para rastreamento, comparação de modelos e avaliação de desempenho. O objetivo é prever o preço mediano de casas na Califórnia (Median House Value) com a menor margem de erro possível.

## 🎯 Objetivo e Metodologia

O foco deste projeto foi comparar o desempenho de modelos lineares e não lineares para determinar qual arquitetura é mais adequada para prever valores imobiliários em um cenário de alta complexidade.

* **Algoritmos Testados:** Regressão Linear, Regressão Polinomial (Grau 2) e Random Forest Regressor.
* **Métricas de Foco:**
    * **$R^2$ (R-squared):** Capacidade do modelo de explicar a variância dos dados (o valor deve ser **maximizado**).
    * **RMSE (Root Mean Squared Error):** O erro médio das previsões (o valor deve ser **minimizado**).
    * **MAE (Mean Absolute Error):** O erro absoluto médio.
* **Dataset:** California Housing Dataset (20.640 amostras).

## 💻 Arquitetura MLOps e Ferramentas

* **Tracking:** MLflow (para registrar parâmetros, métricas e modelos).
* **Framework:** Scikit-learn.
* **Linguagem:** Python.

## 📊 Resultados e Análise de Desempenho

O pipeline de MLOps executou três runs e logou as métricas no MLflow, permitindo a comparação direta de desempenho:

| Modelo | $R^2$ | RMSE | MAE |
| :--- | :---: | :---: | :---: |
| **RandomForestRegressor** | **0.7384** | **0.5855** | **0.4026** |
| PolynomialRegression (Grau 2) | 0.6457 | 0.6814 | 0.4670 |
| LinearRegression | 0.5758 | 0.7456 | 0.5332 |

### Conclusão e Seleção do Modelo

1.  **Modelo Vencedor:** O **RandomForestRegressor** foi o modelo de melhor desempenho, atingindo um **$R^2$ de 0.7384**. Isso indica que o modelo Random Forest explica 73.84% da variância nos preços de imóveis, superando significativamente os modelos lineares.
2.  **Natureza Não Linear:** A grande diferença entre a Regressão Linear (0.5758) e o Random Forest (0.7384) demonstra que as características de imóveis (localização, idade, renda mediana, etc.) têm uma relação **fortemente não linear** com o preço final, necessitando de algoritmos baseados em árvores para capturar essas interações.
3.  **Métrica de Erro:** O Random Forest também minimizou o RMSE para **0.5855**, garantindo as previsões mais precisas.

## 🔗 Acesso aos Experimentos (MLflow UI)

Para visualizar o histórico completo das runs, métricas e artefatos (modelos salvos), inicie o servidor MLflow a partir da pasta raiz do projeto:

```bash
mlflow ui --backend-store-uri "src/previsao_imoveis/mlruns"
