
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load trained model globally
with open("Employee_Attrition_prediction_github.pkl", "rb") as file:
    classifier = pickle.load(file)

# Define your input columns
columns = [
    "Age","BusinessTravel","DailyRate","Department","DistanceFromHome","Education",
    "EducationField","EnvironmentSatisfaction","Gender","HourlyRate","JobLevel","JobRole",
    "JobSatisfaction","MaritalStatus","MonthlyIncome","MonthlyRate","NumCompaniesWorked",
    "OverTime","PercentSalaryHike","PerformanceRating","RelationshipSatisfaction",
    "StockOptionLevel","TotalWorkingYears","TrainingTimesLastYear","WorkLifeBalance",
    "YearsAtCompany","YearsInCurrentRole","YearsSinceLastPromotion","YearsWithCurrManager"
]

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # JSON data from frontend
        data = request.get_json(force=True)
        
        # Prepare features array
        features = [int(data.get(col, 0)) for col in columns]
        features_array = np.array([features])
        
        # Predict
        prediction = int(classifier.predict(features_array)[0])
        
        return jsonify({"prediction": prediction})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)