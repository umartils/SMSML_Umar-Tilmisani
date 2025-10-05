import os
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

print("Memulai preprocessing data...\n")
# Load dataset
RAW_DATA_PATH = '../car_evaluation_raw.csv'
PREPROCESSED_DATA_PATH = 'car_evaluation_preprocessed'

headers = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
df = pd.read_csv(RAW_DATA_PATH, header=None, names=headers)

print("Melakukan encoding pada fitur kategorikal...\n")
# Encoding categorical features
encoded_df = df.copy()
categorical_features = df.select_dtypes(include=['object']).columns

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

print("\nEncoding selesai.\n")

print("Memulai pembagian data latih dan data uji...\n")
# Train-test split
train, test = train_test_split(encoded_df, test_size=0.2, random_state=42, stratify=encoded_df['class'])
print("Pembagian data selesai.")
print(30*"=")
print(f"Jumlah data latih: {len(train)}")
print(f"Jumlah data uji: {len(test)}")
print(30*"=")

print("Melakukan oversampling pada data latih...\n")
# Oversampling using SMOTE
X_train = train.drop('class', axis=1)
y_train = train['class']
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
train_resampled = pd.concat([X_train_resampled, y_train_resampled], axis=1)
print("Oversampling selesai.\n")

print("Menyimpan data latih dan data uji...\n")
# Save train and test data
os.makedirs(PREPROCESSED_DATA_PATH, exist_ok=True)

test.to_csv(os.path.join(PREPROCESSED_DATA_PATH, 'test.csv'), index=False)
train_resampled.to_csv(os.path.join(PREPROCESSED_DATA_PATH, 'train_resampled.csv'), index=False)

if os.path.exists(os.path.join(PREPROCESSED_DATA_PATH, 'test.csv')) and os.path.exists(os.path.join(PREPROCESSED_DATA_PATH, 'train_resampled.csv')):
    print("File dataset berhasil disimpan.")
else:
    print("Error saving files.")

