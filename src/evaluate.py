import json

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
import json


# -------------------------------
# MLFLOW CONFIG (DAGSHUB)
# -------------------------------
os.environ['MLFLOW_TRACKING_URI'] = 'https://dagshub.com/estesoymio/ml-pipeline1.mlflow'
os.environ['MLFLOW_TRACKING_USERNAME'] = 'estesoymio'
os.environ['MLFLOW_TRACKING_PASSWORD'] = '1cf0ea5c32cb3e1286491177eab41a7ed31d002f'

# -------------------------------
# LOAD PARAMS
# -------------------------------
params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path, model_path):
    data = pd.read_csv(data_path)
    X = data.drop(columns=['Outcome'])
    y = data['Outcome']

    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI'))

    model = pickle.load(open(model_path, 'rb'))

    predictions = model.predict(X)
    accuracy = accuracy_score(y, predictions)
    print(f"Accuracy: {accuracy}")

    # 👉 ADD THIS
    with mlflow.start_run():
        mlflow.log_metric("accuracy", accuracy)

    # save metrics for DVC
    import json
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": accuracy}, f, indent=4)
# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    evaluate(
        params['input'],
        params['output'])


