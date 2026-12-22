import kagglehub
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, classification_report



path = kagglehub.dataset_download("tobiasbueck/multilingual-customer-support-tickets")
data_csv = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
complete_path = os.path.join(path, data_csv)

df = pd.read_csv(complete_path)

en_df = df[df["language"] == "en"]

X = en_df["subject"].fillna("") + " " + en_df["body"].fillna("")
y = en_df["queue"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
dummy_predictions = dummy.predict(X_test)
dummy_result = f1_score(y_test, dummy_predictions, average="macro")

model = Pipeline([("tfidf", TfidfVectorizer()), ("lr", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)
model_predictions = model.predict(X_test)
model_result = f1_score(y_test, model_predictions, average="macro")


print(model_result - dummy_result)




