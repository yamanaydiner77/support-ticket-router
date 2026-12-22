from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

def train_model(X_train, y_train):
    model = Pipeline([("tfidf", TfidfVectorizer()), ("lr", LogisticRegression(max_iter=1000))])
    model.fit(X_train, y_train)
    return model

def save_model(model, path):
    return joblib.dump(model,path)

def load_model(path):
    return joblib.load(path)

def predict(model, ticket):
    probs = model.predict_proba([ticket])[0]
    cat = probs.argmax()
    return model.classes_[cat], probs[cat]
