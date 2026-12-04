import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(path="Churn_Modelling.csv", test_size=0.2, random_state=42):
    """Charge le CSV, encode, découpe en train/test et normalise.

    Entrée : chemin du fichier CSV, taille du test, graine aléatoire.
    Sortie : x_train, x_test, y_train, y_test.
    """
    df = pd.read_csv(path)
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = pd.get_dummies(df, columns=["Geography"], drop_first=True)

    x = df.drop(columns=["Exited"]).astype(float)
    y = df["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    joblib.dump(scaler, "scaler.joblib")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForest.

    Entrée : données d'entraînement (x_train, y_train).
    Sortie : modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib dans le fichier path."""
    joblib.dump(model, path)
    print("Modele sauvegarde")


def load_model(path="model.joblib"):
    """Charge et retourne un modèle sauvegardé avec joblib."""
    return joblib.load(path)


def evaluate_model(model, x_test, y_test):
    """Affiche accuracy, precision, recall, F1 et matrice de confusion."""
    y_pred = model.predict(x_test)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1       :", f1_score(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))


def predict(features, model, scaler):
    """Prédit Exited (0 ou 1) pour un client décrit par un dictionnaire."""
    colonnes = ["CreditScore", "Gender", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember",
                "EstimatedSalary", "Geography_Germany", "Geography_Spain"]
    ligne = dict(features)
    ligne["Gender"] = int(features["Gender"] == "Male")
    ligne["Geography_Germany"] = int(features["Geography"] == "Germany")
    ligne["Geography_Spain"] = int(features["Geography"] == "Spain")
    x = pd.DataFrame([ligne])[colonnes].astype(float)
    return int(model.predict(scaler.transform(x))[0])
