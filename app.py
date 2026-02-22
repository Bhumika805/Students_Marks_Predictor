# ==============================================
# 🔥 Student Performance Prediction - Flask App
# ==============================================
# This is the main Flask backend that:
# - Loads the trained ML model (model.pkl)
# - Serves the HTML form on home page
# - Accepts POST data and returns prediction
# ==============================================

from flask import Flask, render_template, request
import pickle
import numpy as np

# Step 1: Initialize the Flask application
app = Flask(__name__)

# Step 2: Load the pre-trained ML model from pickle file
model = pickle.load(open("model.pkl", "rb"))

# ------------------------------------------
# Route 1: Home Page - Displays the input form
# ------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# ------------------------------------------
# Route 2: Predict - Receives form data and
# returns the prediction result (Pass/Fail)
# ------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    # Get input values from the HTML form
    study = float(request.form["study"])
    attendance = float(request.form["attendance"])
    marks = float(request.form["marks"])

    # Make prediction using the loaded model
    input_data = np.array([[study, attendance, marks]])
    prediction = model.predict(input_data)

    # Get prediction probability (confidence)
    probability = model.predict_proba(input_data)
    confidence = round(max(probability[0]) * 100, 2)

    # Determine result text and status
    if prediction[0] == 1:
        result = "PASS 🎉"
        status = "pass"
    else:
        result = "FAIL ❌"
        status = "fail"

    # Render the result page with prediction data
    return render_template(
        "result.html",
        prediction_text=result,
        status=status,
        confidence=confidence,
        study=study,
        attendance=attendance,
        marks=marks
    )

# Step 3: Run the Flask development server
if __name__ == "__main__":
    app.run(debug=True)
