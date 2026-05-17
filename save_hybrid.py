# save_hybrid.py
import joblib
import os

# Paths
models_dir = "models"
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

# Load the trained models (assuming you trained them in train.py)
nb_model = joblib.load(os.path.join(models_dir, "nb_model.pkl"))
svm_model = joblib.load(os.path.join(models_dir, "svm_model.pkl"))

# Define hybrid weights
alpha = 0.5  # weight for Naive Bayes
beta = 0.5   # weight for SVM

# Save as a dictionary
hybrid_model = {
    "nb_model": nb_model,
    "svm_model": svm_model,
    "alpha": alpha,
    "beta": beta
}

joblib.dump(hybrid_model, os.path.join(models_dir, "hybrid_model.pkl"))
print("Hybrid model saved successfully!")
