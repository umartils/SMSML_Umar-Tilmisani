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

# Load dataset
test_dataset_path = '../preprocessing/car_evaluation_preprocessed/test.csv'
train_dataset_path = '../preprocessing/car_evaluation_preprocessed/train_resampled.csv'

# Load dataset
test_data = pd.read_csv(test_dataset_path)
train_data = pd.read_csv(train_dataset_path)

# Mapping label numerik ke kategorikal
label_mapping = {3: "vgood", 2: "good", 1: "acc", 0: "unacc"}

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    train_data.drop('class', axis=1),
    train_data['class'],
    test_size=0.2,
    random_state=42,
    stratify=train_data['class']
)

print("Memulai pelatihan model...")

input_example = X_train[0:5]

with mlflow.start_run():

    mlflow.log_artifact(train_dataset_path, artifact_path="datasets/train")
    train_data_mlflow = from_pandas(train_data, source="car_evaluation_preprocessed/train_resampled.csv")
    mlflow.log_artifact(test_dataset_path, artifact_path="datasets/test")
    test_data_mlflow = from_pandas(test_data, source="car_evaluation_preprocessed/test.csv")
    mlflow.log_input(train_data_mlflow, context="Training Data")
    mlflow.log_input(test_data_mlflow, context="Testing Data")
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    y_test_cat = y_test.map(label_mapping)
    y_pred_cat = pd.Series(y_pred).map(label_mapping)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision_weighted", precision)
    mlflow.log_metric("recall_weighted", recall)
    mlflow.log_metric("f1_weighted", f1)
    
    model_params = model.get_params()
    mlflow.log_params(model_params)
    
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
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="random_forest_model",
        input_example=input_example
    )

    print("Model dan metrik telah dicatat di MLflow.")
