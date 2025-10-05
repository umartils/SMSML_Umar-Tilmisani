import mlflow
from mlflow.data import from_pandas
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, log_loss
    )
import numpy as np

# Set MLflow connection
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Car_Evaluation_Experiment_Tuning")

test_dataset_path = '../preprocessing/car_evaluation_preprocessed/test.csv'
train_dataset_path = '../preprocessing/car_evaluation_preprocessed/train_resampled.csv'

# Load dataset
test_data = pd.read_csv(test_dataset_path)
train_data = pd.read_csv(train_dataset_path)

# Mapping label numerik ke kategorikal
label_mapping = {3: "vgood", 2: "good", 1: "acc", 0: "unacc"}

# Train-test split

X_train = train_data.drop('class', axis=1)
y_train = train_data['class']
X_test = test_data.drop('class', axis=1)
y_test = test_data['class']

print("Memulai pelatihan model...")

input_example = X_train[0:5]

n_estimators_range = np.linspace(100, 200, 10, dtype=int)  # 5 evenly spaced values
max_depth_range = np.linspace(20, 50, 10, dtype=int)  # 5 evenly spaced values

best_accuracy = 0
best_params = {}
count = 1;

for n_estimators in n_estimators_range:
    for max_depth in max_depth_range:
        print(f"Training model dengan ke-{count} n_estimators={n_estimators}, max_depth={max_depth}")
        with mlflow.start_run(run_name=f"Eksperimen {count}_n{n_estimators}_d{max_depth}"):

            mlflow.log_artifact(train_dataset_path, artifact_path="datasets/train")
            train_data_mlflow = from_pandas(train_data, source="car_evaluation_preprocessed/train_resampled.csv")

            mlflow.log_artifact(test_dataset_path, artifact_path="datasets/test")
            test_data_mlflow = from_pandas(test_data, source="car_evaluation_preprocessed/test.csv")

            mlflow.log_input(train_data_mlflow, context="Training Data")
            mlflow.log_input(test_data_mlflow, context="Testing Data")
            # Train model
            model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
            model.fit(X_train, y_train)

            # Predict
            y_pred = model.predict(X_test)

            # Convert back to categorical for logging
            y_test_cat = y_test.map(label_mapping)
            y_pred_cat = pd.Series(y_pred).map(label_mapping)

            # Evaluation metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average="weighted")
            recall = recall_score(y_test, y_pred, average="weighted")
            f1 = f1_score(y_test, y_pred, average="weighted")

            # Log metrics
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision_weighted", precision)
            mlflow.log_metric("recall_weighted", recall)
            mlflow.log_metric("f1_weighted", f1)
            model_params = model.get_params()
            mlflow.log_params(model_params)
            try:
                y_test_proba = model.predict_proba(X_test)
                mlflow.log_metric("train_log_loss", log_loss(y_test, y_test_proba))
            except:
                pass

            cm = confusion_matrix(y_test_cat, y_pred_cat)
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_df = pd.DataFrame(cm_normalized, index=label_mapping.values(), columns=label_mapping.values())

            plt.figure(figsize=(5, 4))
            sns.heatmap(cm_df, annot=True, fmt=".2f", cmap="Blues")
            plt.title("Confusion Matrix (Normalized)\n")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")

            cm_image_path = "confusion_matrix.png"
            plt.savefig(cm_image_path)
            mlflow.log_artifact(cm_image_path)
            plt.close()

            # Log model
            accuracy = model.score(X_test, y_test)
            mlflow.log_metric("accuracy", accuracy)

            # Save the best model
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_params = {"n_estimators": n_estimators, "max_depth": max_depth}
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    input_example=input_example
                    )
            count += 1

    print("Model, metrik, dan artifact telah dicatat di MLflow.")
