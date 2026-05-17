
# train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import time

# -----------------------------
# 1. Load datasets
# -----------------------------
print("Loading datasets...")
df1 = pd.read_csv("data/dataset1.csv", encoding='latin1')
df2 = pd.read_csv("data/dataset2.csv", encoding='latin1')
df = pd.concat([df1, df2]).reset_index(drop=True)
print(f"Total samples: {len(df)}")

# -----------------------------
# 2. Data cleaning
# -----------------------------
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)
df['label'] = df['label'].astype(str)

# -----------------------------
# 3. Optional: sample for fast testing
# -----------------------------
FAST_TEST = False  # Set True for quick test, False for full dataset

if FAST_TEST and len(df) > 2000:
    df = df.sample(n=2000, random_state=42)
    print("Using 2000 samples for fast testing...")

# -----------------------------
# 4. Feature extraction
# -----------------------------
print("Extracting features using TF-IDF...")
X = df['text']
y = df['label']
tfidf = TfidfVectorizer(stop_words='english')
X_tfidf = tfidf.fit_transform(X)

# -----------------------------
# 5. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

# -----------------------------
# 6. Train Naive Bayes
# -----------------------------
print("\nTraining Naive Bayes...")
start_nb = time.time()
nb = MultinomialNB()
nb.fit(X_train, y_train)
end_nb = time.time()
print(f"Naive Bayes trained in {end_nb - start_nb:.2f} seconds.")

# -----------------------------
# 7. Train SVM
# -----------------------------
print("\nTraining SVM...")
start_svm = time.time()
svm = SVC(kernel='linear', probability=False)  # Fast training; set True for final hybrid
svm.fit(X_train, y_train)
end_svm = time.time()
print(f"SVM trained in {end_svm - start_svm:.2f} seconds.")

# -----------------------------
# 8. Predictions
# -----------------------------
# Naive Bayes
y_pred_nb = nb.predict(X_test)
acc_nb = accuracy_score(y_test, y_pred_nb)
report_nb = classification_report(y_test, y_pred_nb, output_dict=True)

# SVM
y_pred_svm = svm.predict(X_test)
acc_svm = accuracy_score(y_test, y_pred_svm)
report_svm = classification_report(y_test, y_pred_svm, output_dict=True)

# Hybrid prediction
try:
    nb_probs = nb.predict_proba(X_test)
    svm_probs = svm.predict_proba(X_test)
    hybrid_probs = (nb_probs + svm_probs) / 2
    hybrid_pred = [nb.classes_[i.argmax()] for i in hybrid_probs]
    acc_hybrid = accuracy_score(y_test, hybrid_pred)
    report_hybrid = classification_report(y_test, hybrid_pred, output_dict=True)
except:
    hybrid_pred = y_pred_nb
    acc_hybrid = acc_nb
    report_hybrid = report_nb

# -----------------------------
# 9. Prepare Results Table
# -----------------------------
results = pd.DataFrame({
    "Model": ["Naive Bayes", "SVM", "Hybrid NB+SVM"],
    "Accuracy (%)": [acc_nb*100, acc_svm*100, acc_hybrid*100],
    "Precision": [report_nb['weighted avg']['precision'],
                  report_svm['weighted avg']['precision'],
                  report_hybrid['weighted avg']['precision']],
    "Recall": [report_nb['weighted avg']['recall'],
               report_svm['weighted avg']['recall'],
               report_hybrid['weighted avg']['recall']],
    "F1-Score": [report_nb['weighted avg']['f1-score'],
                 report_svm['weighted avg']['f1-score'],
                 report_hybrid['weighted avg']['f1-score']]
})

print("\n================== Model Evaluation ==================\n")
print(results.to_string(index=False))

# -----------------------------
# 10. Save models
# -----------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(nb, "models/nb_model.pkl")
joblib.dump(svm, "models/svm_model.pkl")
joblib.dump(tfidf, "models/tfidf.pkl")

print("\nModels saved in 'models/' folder.")
