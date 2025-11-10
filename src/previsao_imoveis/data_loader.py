import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing

def load_and_preprocess_data(test_size=0.2, random_state=42):
    """
    Carrega o dataset California Housing, prepara o DataFrame
    e divide em conjuntos de treino e teste.
    """

    # Carrega o dataset California Housing
    housing = fetch_california_housing(as_frame=True)

    # Este dataset já vem em um formato utilizável pelo Scikit-learn
    X = housing.data
    y = housing.target

    # O nome da coluna target no California Housing é 'MedHouseVal' (Median House Value)
    df = X.copy()
    df['PRICE'] = y

    print(f"Dataset California Housing carregado. Total de amostras: {len(df)}")

    # Divisão em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"Dados prontos - Treino: {len(X_train)} amostras, Teste: {len(X_test)} amostras.")

    return X_train, X_test, y_train, y_test, df.columns