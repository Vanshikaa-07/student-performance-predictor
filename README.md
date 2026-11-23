# Student Performance Predictor

🌐 **Live Demo:** [Open the Student Performance Predictor](https://student-performance-predictor-fblubxx2htargmj2tpaxjs.streamlit.app/)


STUDENT PERFORMANCE PREDICTOR

A web-based application that predicts student academic outcomes using Logistic Regression. The application analyzes attendance, study hours, internal marks and assignment marks to estimate the probability of passing or failing.

PROJECT OVERVIEW:

The Student Performance Predictor is designed to explore academic performance through a machine learning model and an interactive web interface. It allows users to evaluate individual students, analyze model performance and make predictions for multiple students using CSV files.

FEATURES:

1. Student Prediction: Predict the likely academic result of an individual student.
2. Probability Analysis: Display pass and fail probabilities.
3. Risk Assessment: Categorize students into Low, Moderate and High Risk.
4. Recommendations: Provide suggestions based on academic inputs.
5. Dashboard: View dataset statistics and result distribution.
6. Analytics: View confusion matrix, model accuracy and feature coefficients.
7. Prediction History: Save predictions and export records.
8. Bulk Prediction: Upload CSV files to predict multiple student results.
9. Report Generation: Download individual student prediction reports.
10. Dataset Upload: Upload a custom dataset for model training.

TECHNOLOGIES USED :

1.Python
2. Streamlit
3. Pandas
4. NumPy
5. Matplotlib
6. Scikit-learn
7. Logistic Regression

INPUT FEATURES:

Feature                 Description

Attendance           Student attendance percentage

Study Hours          Average daily study hours

Internal Marks       Internal assessment marks

Assignment Marks     Assignment performance marks

MACHINE LEARNING MODEL:

The project uses Logistic Regression, a supervised machine learning classification algorithm, to predict one of two outcomes:

1. 0 — Fail

2. 1 — Pass

The dataset is divided into training and testing subsets. StandardScaler is used to scale input features, and Logistic Regression is trained on the scaled data.

APPLICATION MODULES:

1.Dashboard
2.Student Prediction
3.Analytics
4. Prediction History
5. Bulk Prediction

INSTALLATION AND SETUP:

1. Clone the repository
git clone https://github.com/Vanshikaa-07/student-performance-predictor.git

2. Navigate to the project folder
 cd student-performance-predictor

4. Install dependencies
pip install -r requirements.txt

4. Run the application
streamlit run app.py

LIMITATIONS:

1. The default dataset is synthetically generated.
2. Predictions are estimates and should not be treated as definitive academic decisions.
3. Model performance on synthetic data may not reflect performance on real student data.

FUTURE SCOPE:

1. Integration with real academic datasets.
2. Improved model evaluation and validation.
3. Additional student performance indicators.
4. Persistent database storage for prediction history.
5. Further improvements to the interface and reporting.

AUTHORBCA Student Project

Developed using Python and Streamlit.
