# patient-adherence-app
a app designed for improving patient medication adherence a smart medication reminder app 
%%writefile main.py

import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the trained model
model = joblib.load('logistic_regression_model.pkl')

# Load the dataset for visualization (assuming the dataset path is known)
# The original dataset path was '/root/.cache/kagglehub/datasets/vipulshahi/patient-adherence-dataset/versions/1/patient_adherence_dataset.csv'
# For simplicity, we hardcode it or make it configurable if needed.
# As per the prompt, assume the dataset path is the same as where the model was loaded.
# We need to explicitly define the path here since `path` is not globally available in the Streamlit app context.
# From the notebook history, the path was '/root/.cache/kagglehub/datasets/vipulshahi/patient-adherence-dataset/versions/1'
# so the full path to the CSV is '/root/.cache/kagglehub/datasets/vipulshahi/patient-adherence-dataset/versions/1/patient_adherence_dataset.csv'
df_original = pd.read_csv('/root/.cache/kagglehub/datasets/vipulshahi/patient-adherence-dataset/versions/1/patient_adherence_dataset.csv')

st.title('Patient Adherence Prediction App')
st.write('This application predicts patient adherence based on various factors.')

st.sidebar.header('Patient Demographics & Conditions')

# Sidebar input widgets
age = st.sidebar.number_input('Age', min_value=18, max_value=99, value=45)
medication_type = st.sidebar.selectbox('Medication Type', ['TypeA', 'TypeB', 'TypeC'])
condition_severity = st.sidebar.selectbox('Condition Severity', ['Mild', 'Moderate', 'Severe'])
comorbidities_count = st.sidebar.number_input('Comorbidities Count', min_value=0, max_value=10, value=1)

st.header('Other Patient Information')

# Main body input widgets
gender = st.selectbox('Gender', ['Male', 'Female'])
dosage_mg = st.number_input('Dosage (mg)', min_value=1, max_value=500, value=150)
previous_adherence = st.radio('Previous Adherence', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
education_level = st.selectbox('Education Level', ['High School', 'Bachelors', 'Masters', 'PhD', 'Postgraduate'])
income = st.number_input('Income', min_value=0, max_value=1000000, value=50000)
social_support_level = st.selectbox('Social Support Level', ['Low', 'Medium', 'High'])
healthcare_access = st.selectbox('Healthcare Access', ['Poor', 'Average', 'Good'])
mental_health_status = st.selectbox('Mental Health Status', ['Poor', 'Average', 'Good'])
insurance_coverage = st.radio('Insurance Coverage', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')

# Create a dictionary for the input features
input_data = {
    'Age': age,
    'Gender': gender,
    'Medication_Type': medication_type,
    'Dosage_mg': dosage_mg,
    'Previous_Adherence': previous_adherence,
    'Education_Level': education_level,
    'Income': income,
    'Social_Support_Level': social_support_level,
    'Condition_Severity': condition_severity,
    'Comorbidities_Count': comorbidities_count,
    'Healthcare_Access': healthcare_access,
    'Mental_Health_Status': mental_health_status,
    'Insurance_Coverage': insurance_coverage
}

# Convert input data to DataFrame
input_df = pd.DataFrame([input_data])

# Prediction button
if st.button('Predict Adherence'):
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)[:, 1]

    st.subheader('Prediction Results:')
    if prediction[0] == 1:
        st.success(f'The patient is predicted to be Adherent!')
    else:
        st.error(f'The patient is predicted not to be Adherent!')

    st.write('Adherence Probability:')
    st.progress(prediction_proba[0])
    st.write(f'{prediction_proba[0]:.2f}')

st.subheader('Entered Patient Information:')
st.write(f"Age: {age}")
st.write(f"Gender: {gender}")
st.write(f"Medication Type: {medication_type}")
st.write(f"Dosage (mg): {dosage_mg}")
st.write(f"Previous Adherence: {'Yes' if previous_adherence == 1 else 'No'}")
st.write(f"Education Level: {education_level}")
st.write(f"Income: {income}")
st.write(f"Social Support Level: {social_support_level}")
st.write(f"Condition Severity: {condition_severity}")
st.write(f"Comorbidities Count: {comorbidities_count}")
st.write(f"Healthcare Access: {healthcare_access}")
st.write(f"Mental Health Status: {mental_health_status}")
st.write(f"Insurance Coverage: {'Yes' if insurance_coverage == 1 else 'No'}")

st.header('Dataset Overview')

st.subheader('Overall Adherence Distribution')
adherence_counts = df_original['Adherence'].value_counts().reset_index()
adherence_counts.columns = ['Adherence', 'Count']
adherence_counts['Adherence'] = adherence_counts['Adherence'].map({0: 'Not Adherent', 1: 'Adherent'})

plt.figure(figsize=(7, 5))
sns.barplot(x='Adherence', y='Count', data=adherence_counts, palette='viridis')
plt.title('Overall Distribution of Patient Adherence')
plt.xlabel('Adherence Status')
plt.ylabel('Number of Patients')
st.pyplot(plt)
plt.clf()%%writefile -a main.py

st.subheader('Distribution by Gender')
gender_counts = df_original['Gender'].value_counts().reset_index()
gender_counts.columns = ['Gender', 'Count']

plt.figure(figsize=(7, 5))
sns.barplot(x='Gender', y='Count', data=gender_counts, palette='coolwarm')
plt.title('Distribution of Patients by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Patients')
st.pyplot(plt)
plt.clf()%%writefile -a main.py

st.subheader('Distribution by Education Level')
education_counts = df_original['Education_Level'].value_counts().reset_index()
education_counts.columns = ['Education_Level', 'Count']

plt.figure(figsize=(10, 6))
sns.barplot(x='Education_Level', y='Count', data=education_counts, palette='magma')
plt.title('Distribution of Patients by Education Level')
plt.xlabel('Education Level')
plt.ylabel('Number of Patients')
st.pyplot(plt)
plt.clf()
