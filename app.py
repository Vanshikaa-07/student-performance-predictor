import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from pathlib import Path

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
st.title("🎓 Student Performance Predictor")
st.write("A mini-project demonstrating data analysis and Logistic Regression using synthetic academic data.")
st.caption("Educational demonstration only: predictions are based on synthetic data and are not real academic assessments.")

@st.cache_data
def create_demo_data(n=600, seed=42):
    rng = np.random.default_rng(seed)
    attendance = rng.uniform(45, 100, n)
    study_hours = rng.uniform(0, 8, n)
    internal = rng.uniform(0, 30, n)
    assignment = rng.uniform(0, 20, n)
    # A synthetic rule with noise creates a demonstration target.
    score = 0.22 * attendance + 2.1 * study_hours + 0.8 * internal + 0.55 * assignment + rng.normal(0, 9, n)
    passed = (score >= 42).astype(int)
    return pd.DataFrame({"Attendance (%)": attendance, "Study hours/day": study_hours,
                         "Internal marks (/30)": internal, "Assignment marks (/20)": assignment,
                         "Outcome": passed})

data = create_demo_data()
features = ["Attendance (%)", "Study hours/day", "Internal marks (/30)", "Assignment marks (/20)"]
X, y = data[features], data["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
model = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression())])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

with st.sidebar:
    st.header("Student information")
    student_name = st.text_input("Student name (optional)")
    attendance_input = st.slider("Attendance (%)", 0, 100, 75)
    hours_input = st.slider("Study hours per day", 0.0, 12.0, 3.0, 0.5)
    internal_input = st.slider("Internal marks (/30)", 0, 30, 18)
    assignment_input = st.slider("Assignment marks (/20)", 0, 20, 14)
    predict_button = st.button("Predict performance", type="primary")

col1, col2, col3 = st.columns(3)
col1.metric("Demo dataset", f"{len(data)} students")
col2.metric("Test accuracy", f"{accuracy:.1%}")
col3.metric("Model", "Logistic Regression")

st.subheader("Dataset overview")
with st.expander("View sample synthetic data"):
    st.dataframe(data.head(20), use_container_width=True)

left, right = st.columns(2)
with left:
    st.markdown("**Pass / Fail distribution**")
    counts = data["Outcome"].map({0: "Fail", 1: "Pass"}).value_counts()
    fig, ax = plt.subplots()
    counts.plot(kind="bar", ax=ax)
    ax.set_ylabel("Number of students")
    ax.set_xlabel("Outcome")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.markdown("**Attendance vs internal marks**")
    fig, ax = plt.subplots()
    for label, name in [(0, "Fail"), (1, "Pass")]:
        subset = data[data["Outcome"] == label]
        ax.scatter(subset["Attendance (%)"], subset["Internal marks (/30)"], label=name, alpha=0.45)
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Internal marks (/30)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

if predict_button:
    input_df = pd.DataFrame([[attendance_input, hours_input, internal_input, assignment_input]], columns=features)
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    outcome_text = "PASS" if prediction == 1 else "FAIL"
    st.subheader("Prediction result")
    if prediction == 1:
        st.success(f"Predicted outcome: {outcome_text}")
    else:
        st.warning(f"Predicted outcome: {outcome_text}")
    st.write(f"Probability of Pass: **{probabilities[1]:.1%}**")
    st.write(f"Probability of Fail: **{probabilities[0]:.1%}**")
    st.progress(float(probabilities[1]))
    st.caption("Probabilities reflect this demo model and its synthetic training data—not a guarantee of actual performance.")

    record = {"Name": student_name.strip() or "Anonymous", "Attendance (%)": attendance_input,
              "Study hours/day": hours_input, "Internal marks (/30)": internal_input,
              "Assignment marks (/20)": assignment_input, "Predicted outcome": outcome_text,
              "Pass probability": round(float(probabilities[1]), 4)}
    history_file = Path("prediction_history.csv")
    if st.button("Save this prediction"):
        new_row = pd.DataFrame([record])
        if history_file.exists():
            old = pd.read_csv(history_file)
            new_row = pd.concat([old, new_row], ignore_index=True)
        new_row.to_csv(history_file, index=False)
        st.success("Prediction saved to prediction_history.csv")

st.subheader("Model evaluation")
st.write(f"Accuracy on held-out test data: **{accuracy:.1%}**")
cm = confusion_matrix(y_test, y_pred)
st.write("Confusion matrix (rows = actual, columns = predicted):")
st.dataframe(pd.DataFrame(cm, index=["Actual Fail", "Actual Pass"], columns=["Predicted Fail", "Predicted Pass"]), use_container_width=True)
with st.expander("Classification report"):
    st.code(classification_report(y_test, y_pred, target_names=["Fail", "Pass"], zero_division=0))

history_file = Path("prediction_history.csv")
if history_file.exists():
    st.subheader("Saved prediction history")
    history = pd.read_csv(history_file)
    st.dataframe(history, use_container_width=True)
    st.download_button("Download history CSV", history.to_csv(index=False), file_name="prediction_history.csv", mime="text/csv")

st.markdown("---")
st.markdown("**Project flow:** synthetic data generation → train/test split → feature scaling → Logistic Regression → prediction and probability → history export.")
