import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Load Dataset ---
df = pd.read_csv('emails.csv')
print(f"Dataset loaded: {len(df)} emails\n")

# --- Prepare Data ---
X = df['text']
y = df['label']

# --- Split into Train and Test ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Convert Text to Numbers (TF-IDF) ---
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --- Train the Model ---
model = MultinomialNB()
model.fit(X_train_vec, y_train)
print("✅ Model trained successfully!\n")

# --- Test the Model ---
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy : {accuracy * 100:.2f}%")

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"  True Safe     : {cm[0][0]}")
print(f"  False Alarm   : {cm[0][1]}")
print(f"  Missed Phish  : {cm[1][0]}")
print(f"  True Phishing : {cm[1][1]}")

# --- Predict New Emails ---
print("\n--- Test on New Emails ---")

test_emails = [
    "Click here to claim your free prize winner",
    "Please find the attached meeting notes",
    "Your bank account needs immediate verification",
    "Lunch meeting tomorrow at 12pm"
]

for email in test_emails:
    vec = vectorizer.transform([email])
    result = model.predict(vec)[0]
    emoji = "🚨 PHISHING" if result == "phishing" else "✅ SAFE"
    print(f"\nEmail  : {email}")
    print(f"Result : {emoji}")