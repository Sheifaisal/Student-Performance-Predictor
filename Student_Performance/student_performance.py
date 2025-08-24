# script.py
# Student Performance Predictor (Final Version)

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_and_predict(attendance, study_hours, test_scores, model_type='logistic'):
    """
    Trains a machine learning model on a synthetic dataset and makes a prediction
    for a single student.
    """
    np.random.seed(42)
    num_students = 200

    # Generate synthetic dataset
    attend = np.random.uniform(50, 100, num_students)
    study = np.random.uniform(1, 15, num_students)
    scores = np.random.uniform(40, 100, num_students)

    # Weighted score for pass/fail
    weights = np.array([0.1, 0.3, 0.6])
    combined_score = (attend / 100) * weights[0] + (study / 15) * weights[1] + (scores / 100) * weights[2]
    combined_score += np.random.normal(0, 0.05, num_students)
    results = (combined_score > 0.6).astype(int)

    data = pd.DataFrame({
        'attendance': attend,
        'study_hours': study,
        'test_scores': scores,
        'result': results
    })

    X = data[['attendance', 'study_hours', 'test_scores']]
    y = data['result']

    # Choose model
    if model_type == 'logistic':
        model = LogisticRegression(random_state=42)
    elif model_type == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        model = LogisticRegression(random_state=42)
        model_type = 'logistic'

    model.fit(X, y)

    new_student_data = pd.DataFrame({
        'attendance': [attendance],
        'study_hours': [study_hours],
        'test_scores': [test_scores]
    })

    prediction_proba = model.predict_proba(new_student_data)
    prediction = model.predict(new_student_data)[0]

    result_text = 'Pass' if prediction == 1 else 'Fail'
    confidence = prediction_proba[0][1] if prediction == 1 else prediction_proba[0][0]

    return {
        'prediction': result_text,
        'confidence': confidence,
        'model': model_type
    }

# ---------------------------
# Run as standalone program
# ---------------------------
if __name__ == "__main__":
    print("\n🎓 Student Performance Predictor")
    print("--------------------------------")

    # Take inputs from user
    attendance = float(input("Enter attendance (%): "))
    study_hours = float(input("Enter study hours per week: "))
    test_scores = float(input("Enter test score (%): "))
    model_type = input("Choose model (logistic / random_forest): ").strip().lower()

    # Run prediction
    result = train_and_predict(attendance, study_hours, test_scores, model_type)

    # Show result
    print("\n✅ Prediction Complete")
    print(f"Model Used     : {result['model']}")
    print(f"Prediction     : {result['prediction']}")
    print(f"Confidence     : {result['confidence']:.2f}")
