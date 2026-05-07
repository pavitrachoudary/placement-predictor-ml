import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# LOAD DATA
df = pd.read_csv("Placement_Data_Full_Class.csv")

# DROP USELESS COLUMNS
df = df.drop("sl_no", axis=1)
df = df.drop("salary", axis=1)

# ENCODE TARGET
df["status"] = df["status"].map({
    "Placed": 1,
    "Not Placed": 0
})

# ENCODE TEXT COLUMNS
encoder = LabelEncoder()

for column in df.select_dtypes(include=["object", "string"]).columns:
    df[column] = encoder.fit_transform(df[column])

# FEATURES AND TARGET
X = df.drop("status", axis=1)
y = df["status"]

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TRAIN MODEL
model = RandomForestClassifier()
model.fit(X_train, y_train)

# STREAMLIT UI
st.title("🎓 Placement Predictor")

st.write("Enter student details")

# INPUTS
ssc_p = st.number_input("SSC Percentage")
hsc_p = st.number_input("HSC Percentage")
degree_p = st.number_input("Degree Percentage")
etest_p = st.number_input("Employability Test Percentage")
mba_p = st.number_input("MBA Percentage")

# PREDICT BUTTON
if st.button("Predict Placement"):

    input_data = pd.DataFrame({
        "gender": [1],
        "ssc_p": [ssc_p],
        "ssc_b": [1],
        "hsc_p": [hsc_p],
        "hsc_b": [1],
        "hsc_s": [1],
        "degree_p": [degree_p],
        "degree_t": [1],
        "workex": [1],
        "etest_p": [etest_p],
        "specialisation": [1],
        "mba_p": [mba_p]
    })

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    if prediction[0] == 1:

        st.success("🎉 Student May Get Placed")

        st.write(f"Placement Probability: {probability[0][1] * 100:.2f}%")

    else:

        st.error("❌ Student May Not Get Placed")

        st.write(f"Placement Probability: {probability[0][0] * 100:.2f}%")