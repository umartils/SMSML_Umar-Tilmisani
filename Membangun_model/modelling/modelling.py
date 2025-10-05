import mlflow
from mlflow.data import from_pandas
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

# Set MLflow connection
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Car_Evaluation_Experiment")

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

with mlflow.start_run():
    mlflow.autolog()
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=20)
    model.fit(X_train, y_train)

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="random_forest_model",
        input_example=input_example
    )
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)

    print("Model, metrik, dan artifact telah dicatat di MLflow.")
