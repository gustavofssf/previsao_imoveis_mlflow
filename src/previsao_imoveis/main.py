import mlflow
from src.previsao_imoveis.config import EXPERIMENT_NAME, MODEL_PARAMS, RANDOM_STATE
from src.previsao_imoveis.data_loader import load_and_preprocess_data

from src.previsao_imoveis.modeling.train import train_model, log_run

def main():
    print("Iniciando pipeline de previsão de preços...")

    # 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(
        random_state=RANDOM_STATE
    )

    if X_train is None:
        print("Falha ao carregar os dados. Encerrando.")
        return

    # 2. CONFIGURAÇÃO MLFLOW
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Dicionário de modelos e seus nomes para o loop
    MODELS_TO_RUN = {
        "LinearRegression": MODEL_PARAMS["LinearRegression"],
        "PolynomialRegression": {"degree": 2},  # Novo teste com grau 2
        "RandomForestRegressor": MODEL_PARAMS["RandomForestRegressor"]
    }

    # 3. TREINAMENTO, AVALIAÇÃO E MLFLOW
    best_r2 = -float('inf')
    best_model_name = ""

    for model_name, params in MODELS_TO_RUN.items():
        # A variavel 'run_context' recebe o objeto retornado por log_run do train.py
        with log_run(params, f"Run_{model_name}_Baseline", model_name) as run_context:

            run_id = run_context.info.run_id

            model, metrics = train_model(
                X_train, X_test, y_train, y_test,
                model_name, params, run_id
            )

            print(f"Resultado {model_name}:")
            print(f"  RMSE: {metrics['RMSE']:.4f}, R2: {metrics['R2']:.4f}, MAE: {metrics['MAE']:.4f}")

            # Rastreia o melhor modelo (aquele com maior R2)
            if metrics['R2'] > best_r2:
                best_r2 = metrics['R2']
                best_model_name = model_name

    print("\n--- Pipeline Finalizado ---")
    print(f"Melhor Modelo Encontrado (Maior R²): {best_model_name} (R²: {best_r2:.4f})")

    print("Pipeline de previsão inicial configurado com sucesso!")


if __name__ == "__main__":
    main()