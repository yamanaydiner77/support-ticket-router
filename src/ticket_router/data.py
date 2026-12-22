import kagglehub
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from ticket_router.config import DATASET, DATA_FILE, TEST_SIZE, RANDOM_STATE

def data_load(path=DATASET, name=DATA_FILE):
    data_path = kagglehub.dataset_download(path)
    data_name = name
    data_csv = os.path.join(data_path, data_name)
    return pd.read_csv(data_csv)

def data_clean(df):
    df_en = df[df["language"] == "en"]
    X = df_en["subject"].fillna("") + " " + df_en["body"].fillna("")
    y = df_en["queue"]
    return X, y

def data_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    return X_train, X_test, y_train, y_test






