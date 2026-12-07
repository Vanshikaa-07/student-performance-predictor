
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# ---------------- DATASET GENERATION ----------------

@st.cache_data
def generate_dataset():

    np.random.seed(42)

    data = pd.DataFrame({
        "Attendance (%)": np.random.uniform(30, 100, 600),
        "Study hours/day": np.random.uniform(0, 8, 600),
        "Internal marks (/30)": np.random.uniform(0, 30, 600),
        "Assignment marks (/20)": np.random.uniform(0, 20, 600)
    })

    score = (
        data["Attendance (%)"] * 0.25
        + data["Study hours/day"] * 4
        + data["Internal marks (/30)"] * 0.8
        + data["Assignment marks (/20)"] * 0.6
        + np.random.normal(0, 12, 600)
    )

    data["Outcome"] = (score >= 50).astype(int)

    return data


df = generate_dataset()

# ---------------- MODEL TRAINING ----------------

features = [
    "Attendance (%)",
    "Study hours/day",
    "Internal marks (/30)",
    "Assignment marks (/20)"
]

X = df[features]
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression())
])

model.fit(X_train, y_train)

accuracy = accuracy_score(
    y_test,
    model.predict(X_test)
)

# ---------------- SESSION STATE ----------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None

# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("🎓 Student Performance Predictor")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Predict Performance", "Prediction History"]
)

st.sidebar.divider()

st.sidebar.subheader("Student Information")

student_name = st.sidebar.text_input(
    "Student name (optional)"
)

attendance = st.sidebar.slider(
    "Attendance (%)", 0, 100, 75
)

study_hours = st.sidebar.slider(
    "Study hours per day", 0.0, 10.0, 3.0, 0.5
)

internal_marks = st.sidebar.slider(
    "Internal marks (/30)", 0, 30, 18
)

assignment_marks = st.sidebar.slider(
    "Assignment marks (/20)", 0, 20, 14
)

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("🎓 Student Performance Predictor")

    st.write(
        "A mini-project demonstrating data analysis and "
        "Logistic Regression using synthetic academic data."
    )

    st.caption(
        "Educational demonstration only: predictions are based "
        "on synthetic data and are not real academic assessments."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Demo dataset", "600 students")
    col2.metric("Test accuracy", f"{accuracy * 100:.1f}%")
    col3.metric("Model", "Logistic Regression")

    st.divider()

    st.subheader("Dataset Overview")

    with st.expander("View sample synthetic data"):
        st.dataframe(
            df.head(20),
            use_container_width=True
        )

    st.subheader("Pass / Fail Distribution")

    distribution = (
        df["Outcome"]
        .map({0: "Fail", 1: "Pass"})
        .value_counts()
    )

    st.bar_chart(distribution)

    st.subheader("Attendance vs Internal Marks")

    st.scatter_chart(
        df,
        x="Attendance (%)",
        y="Internal marks (/30)",
        color="Outcome"
    )

# ---------------- PREDICTION PAGE ----------------

elif page == "Predict Performance":

    st.title("Student Performance Prediction")

    st.write(
        "Enter student details in the sidebar and click "
        "the button below to predict performance."
    )

    if st.button("Predict Performance", type="primary"):

        input_data = pd.DataFrame([{
            "Attendance (%)": attendance,
            "Study hours/day": study_hours,
            "Internal marks (/30)": internal_marks,
            "Assignment marks (/20)": assignment_marks
        }])

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        fail_probability = probabilities[0] * 100
        pass_probability = probabilities[1] * 100

        outcome = "PASS" if prediction == 1 else "FAIL"

        st.session_state.latest_prediction = {
            "Student Name": student_name if student_name else "Not provided",
            "Attendance (%)": attendance,
            "Study hours/day": study_hours,
            "Internal marks (/30)": internal_marks,
            "Assignment marks (/20)": assignment_marks,
            "Predicted Outcome": outcome,
            "Probability of Pass (%)": round(pass_probability, 2),
            "Probability of Fail (%)": round(fail_probability, 2)
        }

    if st.session_state.latest_prediction is not None:

        result = st.session_state.latest_prediction

        st.subheader("Prediction Result")

        if result["Predicted Outcome"] == "PASS":
            st.success("Predicted outcome: PASS")
        else:
            st.error("Predicted outcome: FAIL")

        col1, col2 = st.columns(2)

        col1.metric(
            "Probability of Pass",
            f'{result["Probability of Pass (%)"]:.1f}%'
        )

        col2.metric(
            "Probability of Fail",
            f'{result["Probability of Fail (%)"]:.1f}%'
        )

        st.progress(
            int(result["Probability of Pass (%)"])
        )

        st.caption(
            "Probabilities reflect this demo model and its synthetic "
            "training data—not a guarantee of academic performance."
        )

        if st.button("Save This Prediction"):

            saved_record = result.copy()

            saved_record["Date and Time"] = (
                datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            )

            st.session_state.prediction_history.append(
                saved_record
            )

            st.success("Prediction saved successfully!")

# ---------------- PREDICTION HISTORY ----------------

elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.write(
        "View all student predictions saved during this session."
    )

    history = st.session_state.prediction_history

    if len(history) > 0:

        history_df = pd.DataFrame(history)

        st.metric(
            "Total Saved Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Prediction History (CSV)",
            data=csv,
            file_name="student_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.session_state.latest_prediction = None

            st.rerun()

    else:

        st.info(
            "No saved predictions found. Go to Predict Performance, "
            "generate a prediction and click Save This Prediction."
        )

    st.caption(
        "Note: History is stored temporarily in Streamlit session "
        "memory. It may be lost when the session restarts."
    )

