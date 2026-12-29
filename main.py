
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Load dataset
dataset = pd.read_csv("BankNote_Authentication.csv", header=None)

X = dataset.iloc[:, 0:4].values
y = dataset.iloc[:, 4].values

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Train Gaussian Naive Bayes
classifier = GaussianNB()
classifier.fit(X_train, y_train)

# Test model
y_pred = classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100)

# Save trained model
pickle.dump(classifier, open("classifier.pkl", "wb"))

print("Model successfully saved!")
