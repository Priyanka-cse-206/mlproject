from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("spam_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("tfidf_vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True) or {}

    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Please enter a message."}), 400

    # Convert text into numerical features
    message_vector = vectorizer.transform([message])

    # Predict category
    prediction = model.predict(message_vector)[0]

    # Calculate probabilities
    probabilities = model.predict_proba(message_vector)[0]

    classes = list(model.classes_)

    spam_probability = probabilities[classes.index("spam")]
    ham_probability = probabilities[classes.index("ham")]

    return jsonify({
        "prediction": prediction.upper(),
        "spam_probability": round(float(spam_probability) * 100, 2),
        "ham_probability": round(float(ham_probability) * 100, 2)
    })


if __name__ == "__main__":
    app.run(debug=True)