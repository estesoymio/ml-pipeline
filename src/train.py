import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from mlflow.models import infer_signature
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from urllib.parse import urlparse
import mlflow


# -------------------------------
# MLFLOW CONFIG (DAGSHUB)
# -------------------------------
os.environ['MLFLOW_TRACKING_URI'] = 'https://dagshub.com/estesoymio/ml-pipeline1.mlflow'
os.environ['MLFLOW_TRACKING_USERNAME'] = 'estesoymio'
os.environ['MLFLOW_TRACKING_PASSWORD'] = '1cf0ea5c32cb3e1286491177eab41a7ed31d002f'


# -------------------------------
# HYPERPARAMETER TUNING
# -------------------------------
def hyperparameter_tuning(X_train, y_train, param_grid):
    rf = RandomForestClassifier(random_state=42)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        verbose=2
    )

    grid_search.fit(X_train, y_train)

    print(f"Best Hyperparameters: {grid_search.best_params_}")

    # ✅ return best model directly
    return grid_search.best_estimator_


# -------------------------------
# LOAD PARAMS
# -------------------------------
params = yaml.safe_load(open("params.yaml"))["train"]


# -------------------------------
# TRAIN FUNCTION
# -------------------------------
def train(data_path, model_path, random_state, n_estimators, max_depth):

    # Load dataset
    data = pd.read_csv(data_path)

    # Features & Target
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']

    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI'))

    with mlflow.start_run():

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )

        signature = infer_signature(X_train, y_train)

        # Hyperparameter grid
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [None, 10, 20]
        }

        # ✅ Get best model directly
        best_model = hyperparameter_tuning(X_train, y_train, param_grid)

        # Predictions
        y_pred = best_model.predict(X_test)

        # Evaluation
        accuracy = accuracy_score(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        class_report = classification_report(y_test, y_pred)

        print(f"Accuracy: {accuracy}")
        print(f"Confusion Matrix:\n{conf_matrix}")
        print(f"Classification Report:\n{class_report}")

        # -------------------------------
        # LOGGING (MLFLOW)
        # -------------------------------
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_param("n_estimators", best_model.n_estimators)
        mlflow.log_param("max_depth", best_model.max_depth)

        mlflow.log_text(str(conf_matrix), "confusion_matrix.txt")
        mlflow.log_text(str(class_report), "classification_report.txt")

        # Model logging
        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        if tracking_url_type_store != 'file':
            mlflow.sklearn.log_model(
                best_model,
                "model",
                registered_model_name="Best Model"
            )
        else:
            mlflow.sklearn.log_model(
                best_model,
                "model",
                signature=signature
            )

        # -------------------------------
        # SAVE MODEL LOCALLY
        # -------------------------------
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        with open(model_path, 'wb') as f:
            pickle.dump(best_model, f)

        print(f"Model saved to {model_path}")


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    train(
        params['input'],
        params['output'],
        params['random_state'],
        params['n_estimators'],
        params['max_depth']
    )