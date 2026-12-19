import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# load the data
train = pd.read_csv("data/banking_train.csv")
test = pd.read_csv("data/banking_test.csv")
train.columns = ["text", "topic"]
test.columns = ["text", "topic"]

# the model: first turn words into numbers, then learn from them
model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
model.fit(train["text"], train["topic"])

# test it on messages it has never seen
guesses = model.predict(test["text"])
accuracy = (guesses == test["topic"]).mean()
print("Accuracy:", round(accuracy * 100, 1), "%")

# which topics does it mix up the most?
test["guess"] = guesses
mistakes = test[test["guess"] != test["topic"]]
print()
print("Most common mistakes:")
print(mistakes.groupby(["topic", "guess"]).size().sort_values(ascending=False).head(10))

# save the model
joblib.dump(model, "model.pkl")