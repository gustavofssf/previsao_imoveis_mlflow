import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import warnings


# --- Funções de Utilitários (Para simplificar o main.py) ---

def log_run(params: dict, run_name: str, model_name: str):
    """Context Manager para iniciar e finalizar uma run do MLflow."""
    print(f"\n--- MLflow Run Iniciada ({model_name}) ---")

    # Inicia a run e retorna o ID para o bloco 'with'
    active_run = mlflow.start_run(run_name=run_name)
    run_id = active_run.info.run_id

    # Registra os parâmetros do modelo antes de retornar o objeto
    mlflow.log_params(params)
    mlflow.log_param("model_type", model_name)

    return active_run

    # O MLflow fechará a run automaticamente ao sair do bloco 'with'


# --- Função Principal de Treinamento ---

def train_model(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
                model_name: str, params: dict, run_id: str):
    """
    Treina o modelo de regressão especificado, avalia e registra com o MLflow.
    """

    current_params = params.copy()

    # 1. INICIALIZAÇÃO DO MODELO
    if model_name == 'LinearRegression':
        model = LinearRegression(**current_params)
        print("Iniciando treinamento do modelo (Linear Regression)...")
    elif model_name == 'RandomForestRegressor':
        model = RandomForestRegressor(**current_params)
        print("Iniciando treinamento do modelo (Random Forest Regressor)...")
    elif model_name == 'PolynomialRegression':
        # Polinomial é um wrapper em torno da Regressão Linear
        # Adiciona features polinomiais de grau 2 (Grau é o hiperparâmetro)
        degree = current_params.pop('degree', 2)

        # Cria as features polinomiais
        poly_features = PolynomialFeatures(degree=degree, include_bias=False)
        X_train_poly = poly_features.fit_transform(X_train)
        X_test_poly = poly_features.transform(X_test)

        model = LinearRegression(**current_params)
        print(f"Iniciando treinamento do modelo (Polynomial Regression, Grau {degree})...")
    else:
        raise ValueError(f"Modelo '{model_name}' não suportado.")

    # 2. TREINAMENTO
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_name == 'PolynomialRegression':
            model.fit(X_train_poly, y_train)
            y_pred = model.predict(X_test_poly)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

    # 3. AVALIAÇÃO DO MODELO (Métricas de Regressão)

    # Mean Squared Error (MSE)
    mse = mean_squared_error(y_test, y_pred)
    # Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mse)
    # Mean Absolute Error (MAE)
    mae = mean_absolute_error(y_test, y_pred)
    # R-squared (R2 Score)
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }

    # 4. REGISTRO NO MLFLOW
    for key, value in metrics.items():
        mlflow.log_metric(key, value)

    mlflow.sklearn.log_model(model, "regression_model")

    print(f"Treinamento e logging do modelo finalizados. Run ID: {run_id}")
    return model, metrics