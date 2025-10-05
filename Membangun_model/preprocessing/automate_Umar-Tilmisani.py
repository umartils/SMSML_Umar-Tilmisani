import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import os

print("Melakukan Preprocessing Data...")

print("Membaca dataset dari 'car_evaluation_raw.csv'...")

headers = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
df = pd.read_csv('../car_evaluation_raw.csv', header=None, names=headers)

categorical_features = df.select_dtypes(include=['object']).columns
numerical_features = df.select_dtypes(include=['int64', 'float64']).columns

print("Melakukan Data Encoding...")

encoded_df = df.copy()
categorical_features = df.select_dtypes(include=['object']).columns

for col in categorical_features:
    print(f"Unique values in column {col}: {encoded_df[col].unique()}")


mapping_dict = {
    "buying": {"vhigh": 4, "high": 3, "med": 2, "low": 1},
    "maint": {"vhigh": 4, "high": 3, "med": 2, "low": 1},
    "lug_boot": {"big": 3, "med": 2, "small": 1},
    "safety": {"high": 3, "med": 2, "low": 1},
    "class": {"vgood": 3, "good": 2, "acc": 1, "unacc": 0,},
}

for col, mapping in mapping_dict.items():
    encoded_df[col] = df[col].map(mapping)
    print(f"Mapping for column {col}: {mapping_dict[col]}")


encoded_df.to_csv('car_evaluation_preprocessed.csv', index=False)

if os.path.exists('car_evaluation_preprocessed.csv'):
    print("File 'car_evaluation_preprocessed.csv' berhasil dibuat.")
else:
    print("Gagal membuat file 'car_evaluation_preprocessed.csv'.")

print("Preprocessing Data Selesai.")