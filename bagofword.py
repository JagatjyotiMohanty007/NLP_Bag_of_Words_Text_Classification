import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load Dataset
# data = pd.read_csv(r"D:\DS_PRACTICE\12-06-2026\reviews.csv")

# Sample Dataset
data = {
    "Review": [
        "I love this product",
        "This is amazing",
        "Very good quality",
        "Excellent service",
        "I hate this item",
        "Very bad experience",
        "Poor quality",
        "Not satisfied"
    ],
    "Sentiment": [1, 1, 1, 1, 0, 0, 0, 0]
}

# Features and Target
X = data["Review"]
y = data["Sentiment"]

# Bag of Words
cv = CountVectorizer()
X_bow = cv.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_bow, y, test_size=0.2, random_state=42
)

# Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Vocabulary
print("\nVocabulary:")
print(cv.vocabulary_)

# Sample Prediction
sample = ["excellent product"]
sample_bow = cv.transform(sample)

prediction = model.predict(sample_bow)

if prediction[0] == 1:
    print("\nPositive Review")
else:
    print("\nNegative Review")