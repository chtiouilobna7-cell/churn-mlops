import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, nettoie, encode et sépare en train/test."""
    df = pd.read_csv(csv_path)
    df = df.dropna().drop_duplicates()
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname", "Geography"])
    x = df.drop(columns=["Exited"])
    y = df["Exited"]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train):
    """Entraîne un RandomForest."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Affiche accuracy, matrice de confusion et rapport."""
    y_pred = model.predict(x_test)
    print("Accuracy :", accuracy_score(y_test, y_pred) * 100)
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print("Modèle sauvegardé :", path)


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé."""
    return joblib.load(path)
