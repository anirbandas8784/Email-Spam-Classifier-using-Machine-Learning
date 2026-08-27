import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ---------------------------
# Load dataset
# ---------------------------
DATA_PATH = "spam.csv"
data = pd.read_csv(DATA_PATH, encoding="latin-1")

# Keep only useful columns and rename
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Drop any rows with missing values (safety check)
data.dropna(subset=['label', 'message'], inplace=True)

# Convert labels into numbers: ham = 0, spam = 1
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# ---------------------------
# Train/test split
# ---------------------------
x_train, x_test, y_train, y_test = train_test_split(
    data['message'], data['label'],
    test_size=0.2, random_state=42
)

# ---------------------------
# Text vectorization
# ---------------------------
vectorizer = CountVectorizer()
x_train_count = vectorizer.fit_transform(x_train)
x_test_count = vectorizer.transform(x_test)

# ---------------------------
# Train model
# ---------------------------
model = MultinomialNB()
model.fit(x_train_count, y_train)

# ---------------------------
# Evaluate model
# ---------------------------
predictions = model.predict(x_test_count)
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)

# ---------------------------
# Test on a custom message
# ---------------------------
def predict_message(text: str) -> str:
    vec = vectorizer.transform([text])
    result = model.predict(vec)[0]
    return "Spam Message" if result == 1 else "Not Spam Message"

sample = "Congratulations! You won a free ticket"
print(predict_message(sample))