"""
ASG 04 – Step 3: Training
Trains a Logistic Regression classifier and logs to MLflow.
"""

import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
import joblib
import os

def train(train_data):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Spaceship-Titanic-LR")

    X_train, y_train = train_data

    with mlflow.start_run() as run:
       
        model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        
        model.fit(X_train, y_train)

        mlflow.log_param("model_family", "LinearModel")
        mlflow.log_param("algorithm", "LogisticRegression")
        mlflow.log_param("C_regularization", 1.0)
        
        mlflow.sklearn.log_model(
            sk_model=model, 
            artifact_path="model", 
            registered_model_name="titanic_logit_model"
        )

        os.makedirs("artifacts", exist_ok=True)
        joblib.dump(model, "artifacts/model.pkl")
        
        print(f"Training Selesai!")
        print(f"Run ID: {run.info.run_id}")
        print(f"Model lokal: artifacts/model.pkl")
        
        return run.info.run_id

if __name__ == "__main__":
    print("Jalankan melalui pipeline.py untuk melihat alur lengkapnya.")