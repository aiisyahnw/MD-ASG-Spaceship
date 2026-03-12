"""
ASG 04 – Step 4: Evaluation
Loads model from MLflow run, evaluates on test set, and logs metrics.
"""

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, precision_score, recall_score

def evaluate(test_data, run_id):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    X_test, y_test = test_data

    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)

    predictions = model.predict(X_test)

    acc  = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions)
    rec  = recall_score(y_test, predictions)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy",  acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall",    rec)

    print("-" * 30)
    print(f"Evaluation Results:")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print("-" * 30)

    return acc, prec, rec

if __name__ == "__main__":
    print("Jalankan melalui pipeline.py untuk melihat hasil evaluasi.")