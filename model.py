# ==============================================
# 🎓 Student Performance Prediction - ML Model
# ==============================================
# This script trains a Logistic Regression model
# on a sample student dataset and saves it as
# model.pkl for use in the Flask web app.
# ==============================================

import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# ------------------------------------------
# Step 1: Create a sample student dataset
# Features: StudyHours, Attendance%, PreviousMarks
# Target: Result (1 = Pass, 0 = Fail)
# ------------------------------------------
data = {
    'StudyHours':    [1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 6, 7, 8, 1, 4],
    'Attendance':    [50, 60, 65, 70, 80, 85, 90, 95, 55, 68, 88, 92, 96, 45, 75],
    'PreviousMarks': [40, 45, 50, 55, 60, 65, 70, 75, 48, 52, 68, 72, 78, 35, 58],
    'Result':        [0,  0,  0,  1,  1,  1,  1,  1,  0,  0,  1,  1,  1,  0,  1]
}

# Step 2: Convert dictionary to a Pandas DataFrame
df = pd.DataFrame(data)
print("📊 Dataset Preview:")
print(df)

# Step 3: Separate features (X) and target (y)
X = df[['StudyHours', 'Attendance', 'PreviousMarks']]
y = df['Result']

# Step 4: Train a Logistic Regression model
model = LogisticRegression()
model.fit(X, y)
print("\n✅ Model trained successfully!")

# Step 5: Check training accuracy
accuracy = model.score(X, y)
print(f"📈 Training Accuracy: {accuracy * 100:.2f}%")

# Step 6: Save the trained model to a pickle file
pickle.dump(model, open("model.pkl", "wb"))
print("💾 Model saved as model.pkl")
print("\n🚀 You can now run app.py to start the web application!")
