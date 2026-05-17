from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load TF-IDF and Hybrid Model dictionary
tfidf = joblib.load("../models/tfidf.pkl")
hybrid_model = joblib.load("../models/hybrid_model.pkl")  # this is a dict

# Helper function to predict with hybrid model
def hybrid_predict(vectorized_text):
    nb_model = hybrid_model['nb_model']
    svm_model = hybrid_model['svm_model']
    alpha = hybrid_model.get('alpha', 0.5)
    beta = hybrid_model.get('beta', 0.5)

    # Get Naive Bayes probability for spam
    nb_prob = nb_model.predict_proba(vectorized_text)[:, 1]

    # Get SVM decision function and scale to [0,1] using sigmoid
    svm_score = svm_model.decision_function(vectorized_text)
    svm_prob = 1 / (1 + np.exp(-svm_score))

    # Weighted hybrid score
    hybrid_score = alpha * nb_prob + beta * svm_prob

    # Final prediction (1 = SPAM, 0 = HAM)
    pred = (hybrid_score >= 0.5).astype(int)
    return pred[0]

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    email_text = ""

    if request.method == 'POST':
        email_text = request.form['email']
        vectorized_text = tfidf.transform([email_text])
        pred = hybrid_predict(vectorized_text)

        if pred == 1:
            prediction = "SPAM ❌"
        else:
            prediction = "HAM ✅"

    return render_template('index.html', prediction=prediction, email=email_text)

if __name__ == "__main__":
    app.run(debug=True)
