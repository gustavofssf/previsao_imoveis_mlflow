# 1. Parâmetros Gerais
EXPERIMENT_NAME = "Previsao Precos Imoveis - Regressao"
RANDOM_STATE = 42

# 2. Parâmetros dos Modelos
# (Usaremos dicionários para passar para os modelos no train.py)
MODEL_PARAMS = {
    "LinearRegression": {}, # Não possui hiperparâmetros complexos
    "RandomForestRegressor": {
        "n_estimators": 100,
        "max_depth": 8,
        "random_state": RANDOM_STATE
    }
    # Outros modelos serão adicionados conforme a necessidade
}

# 3. Métricas de Avaliação
# As métricas serão calculadas no train.py
METRICS = ["MAE", "MSE", "RMSE", "R2"]