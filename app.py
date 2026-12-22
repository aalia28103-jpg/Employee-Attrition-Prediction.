
import os
import streamlit as st
import joblib
import pandas as pd
import plotly.express as px

# ==========================================
# 1. PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👩‍💼",
    layout="wide"
)

# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #fff0f6, #f3e8ff);
}

.main-title {
    text-align: center;
    color: #8e44ad;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #7d3c98;
    font-size: 17px;
}

div[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #eadcf8;
    box-shadow: 0 3px 10px rgba(120, 70, 150, 0.08);
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #a569bd;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #884ea0;
    color: white;
}

.footer {
    text-align: center;
    color: #8e44ad;
    padding: 20px;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(
        "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    )


@st.cache_resource
def load_model():
    return joblib.load(
        "employee_attrition_model.pkl"
    )


try:
    default_df = load_data()
    model = load_model()

    feature_names = (
        model.named_steps["standardscaler"]
        .feature_names_in_.tolist()
    )

except Exception as e:
    st.error("Unable to load the dataset or model.")
    st.error(f"Error: {e}")
    st.stop()


# ==========================================
# 4. HEADER AND NAVIGATION
# ==========================================

if os.path.exists("employee_logo.webp"):
    st.image("employee_logo.webp", width=100)

st.markdown(
    '<div class="main-title">👩‍💼 Employee Attrition Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Understand People. Predict Possibilities.</div>',
    unsafe_allow_html=True
)

st.write(
    "An AI-based application to explore employee attrition prediction."
)

st.divider()

page = st.radio(
    "Choose Section",
    ["🏠 HR Dashboard", "👩‍💼 Employee Prediction"],
    horizontal=True
)


# ==========================================
# 5. CSV UPLOAD
# ==========================================

st.sidebar.title("📂 Employee Dataset")

st.sidebar.write(
    "Upload your employee CSV file to update the HR Dashboard."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Employee CSV",
    type=["csv"]
)

# Required columns for dashboard

required_columns = [
    "Age",
    "Attrition",
    "Department",
    "JobRole"
]

df = default_df.copy()

if uploaded_file is not None:

    try:
        uploaded_df = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in required_columns
            if col not in uploaded_df.columns
        ]

        if missing_columns:

            st.sidebar.error(
                "Missing columns: " + ", ".join(missing_columns)
            )

            st.sidebar.info(
                "Using the default IBM employee dataset."
            )

        elif uploaded_df.empty:

            st.sidebar.error(
                "The uploaded CSV is empty."
            )

        elif uploaded_df["Attrition"].isna().any():

            st.sidebar.error(
                "Attrition column contains empty values."
            )

        elif not uploaded_df["Attrition"].isin(["Yes", "No"]).all():

            st.sidebar.error(
                "Attrition values must be Yes or No."
            )

        elif pd.to_numeric(
            uploaded_df["Age"], errors="coerce"
        ).isna().any():

            st.sidebar.error(
                "Age column must contain valid numbers."
            )

        else:

            df = uploaded_df.copy()

            st.sidebar.success(
                "New employee dataset uploaded successfully!"
            )

    except Exception as e:

        st.sidebar.error(
            f"Unable to read CSV: {e}"
        )

        st.sidebar.info(
            "Using the default employee dataset."
        )

else:

    st.sidebar.info(
        "Using the default IBM employee dataset."
    )


# ==========================================
# 6. HR ANALYTICS DASHBOARD
# ==========================================

if page == "🏠 HR Dashboard":

    st.title("📊 HR Analytics Dashboard")

    st.write(
        "Employee Attrition Overview"
    )

    # KPI calculations

    total_employees = len(df)

    attrition_count = (
        df["Attrition"] == "Yes"
    ).sum()

    active_employees = (
        df["Attrition"] == "No"
    ).sum()

    attrition_rate = (
        (attrition_count / total_employees) * 100
        if total_employees > 0 else 0
    )

    # KPI cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Employees",
        total_employees
    )

    col2.metric(
        "Attrition Cases",
        attrition_count
    )

    col3.metric(
        "Active Employees",
        active_employees
    )

    col4.metric(
        "Attrition Rate",
        f"{attrition_rate:.2f}%"
    )

    st.divider()

    # 1. Attrition distribution

    st.subheader("📊 Employee Attrition Distribution")

    attrition_data = (
        df["Attrition"]
        .value_counts()
        .rename_axis("Attrition")
        .reset_index(name="Employees")
    )

    fig = px.pie(
        attrition_data,
        names="Attrition",
        values="Employees",
        title="Employee Attrition Distribution",
        hole=0.45,
        color="Attrition",
        color_discrete_map={
            "Yes": "#d16ba5",
            "No": "#8e7cc3"
        }
    )

    fig.update_traces(
        textinfo="percent+label"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # 2. Department-wise attrition

    st.subheader("🏢 Department-wise Attrition")

    department_data = (
        pd.crosstab(
            df["Department"],
            df["Attrition"]
        )
        .reindex(
            columns=["No", "Yes"],
            fill_value=0
        )
        .reset_index()
        .melt(
            id_vars="Department",
            var_name="Attrition",
            value_name="Employees"
        )
    )

    fig = px.bar(
        department_data,
        x="Department",
        y="Employees",
        color="Attrition",
        barmode="group",
        title="Department-wise Employee Attrition",
        color_discrete_map={
            "Yes": "#d16ba5",
            "No": "#8e7cc3"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # 3. Age-wise attrition

    st.subheader("👥 Age-wise Attrition")

    age_groups = pd.cut(
        pd.to_numeric(df["Age"]),
        bins=[17, 25, 35, 45, 55, 65],
        labels=[
            "18-25",
            "26-35",
            "36-45",
            "46-55",
            "56-65"
        ]
    )

    age_groups.name = "Age Group"

    age_data = (
        pd.crosstab(
            age_groups,
            df["Attrition"]
        )
        .reindex(
            index=[
                "18-25",
                "26-35",
                "36-45",
                "46-55",
                "56-65"
            ],
            columns=["No", "Yes"],
            fill_value=0
        )
        .reset_index()
        .melt(
            id_vars="Age Group",
            var_name="Attrition",
            value_name="Employees"
        )
    )

    fig = px.bar(
        age_data,
        x="Age Group",
        y="Employees",
        color="Attrition",
        barmode="group",
        title="Age Group-wise Employee Attrition",
        color_discrete_map={
            "Yes": "#d16ba5",
            "No": "#8e7cc3"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # 4. Job role-wise attrition

    st.subheader("💼 Job Role-wise Attrition")

    role_data = (
        pd.crosstab(
            df["JobRole"],
            df["Attrition"]
        )
        .reindex(
            columns=["No", "Yes"],
            fill_value=0
        )
        .reset_index()
        .melt(
            id_vars="JobRole",
            var_name="Attrition",
            value_name="Employees"
        )
    )

    fig = px.bar(
        role_data,
        x="JobRole",
        y="Employees",
        color="Attrition",
        barmode="group",
        title="Job Role-wise Employee Attrition",
        color_discrete_map={
            "Yes": "#d16ba5",
            "No": "#8e7cc3"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.caption(
        "Dashboard source: Uploaded Employee CSV or IBM HR Analytics Dataset."
    )

    st.stop()


# ==========================================
# 7. EMPLOYEE DETAILS FORM
# ==========================================

st.divider()

st.header("👩‍💼 Employee Details")

st.write(
    "Enter employee information to predict attrition."
)

with st.form("employee_form"):

    # Personal information

    st.subheader("👤 Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=65,
            value=30
        )

    with col2:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

    with col3:

        marital_status = st.selectbox(
            "Marital Status",
            ["Single", "Married", "Divorced"]
        )

    st.divider()

    # Work information

    st.subheader("💼 Work Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        department = st.selectbox(
            "Department",
            [
                "Human Resources",
                "Research & Development",
                "Sales"
            ]
        )

        job_role = st.selectbox(
            "Job Role",
            [
                "Healthcare Representative",
                "Human Resources",
                "Laboratory Technician",
                "Manager",
                "Manufacturing Director",
                "Research Director",
                "Research Scientist",
                "Sales Executive",
                "Sales Representative"
            ]
        )

    with col2:

        business_travel = st.selectbox(
            "Business Travel",
            [
                "Non-Travel",
                "Travel_Frequently",
                "Travel_Rarely"
            ]
        )

        overtime = st.selectbox(
            "OverTime",
            ["No", "Yes"]
        )

    with col3:

        job_level = st.selectbox(
            "Job Level",
            [1, 2, 3, 4, 5]
        )

        distance = st.number_input(
            "Distance From Home",
            min_value=1,
            max_value=29,
            value=10
        )

    st.divider()

    # Education and satisfaction

    st.subheader("🎓 Education & Satisfaction")

    col1, col2, col3 = st.columns(3)

    with col1:

        education = st.selectbox(
            "Education Level",
            [1, 2, 3, 4, 5],
            format_func=lambda x: {
                1: "Below College",
                2: "College",
                3: "Bachelor",
                4: "Master",
                5: "Doctor"
            }[x]
        )

        education_field = st.selectbox(
            "Education Field",
            [
                "Human Resources",
                "Life Sciences",
                "Marketing",
                "Medical",
                "Other",
                "Technical Degree"
            ]
        )

    with col2:

        environment_satisfaction = st.selectbox(
            "Environment Satisfaction",
            [1, 2, 3, 4]
        )

        job_satisfaction = st.selectbox(
            "Job Satisfaction",
            [1, 2, 3, 4]
        )

    with col3:

        job_involvement = st.selectbox(
            "Job Involvement",
            [1, 2, 3, 4]
        )

        relationship_satisfaction = st.selectbox(
            "Relationship Satisfaction",
            [1, 2, 3, 4]
        )

    st.divider()

    # Salary and experience

    st.subheader("💰 Salary & Experience")

    col1, col2, col3 = st.columns(3)

    with col1:

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=1000,
            max_value=20000,
            value=5000
        )

        daily_rate = st.number_input(
            "Daily Rate",
            min_value=100,
            max_value=1500,
            value=800
        )

        hourly_rate = st.number_input(
            "Hourly Rate",
            min_value=30,
            max_value=100,
            value=65
        )

    with col2:

        monthly_rate = st.number_input(
            "Monthly Rate",
            min_value=2000,
            max_value=27000,
            value=14000
        )

        total_working_years = st.number_input(
            "Total Working Years",
            min_value=0,
            max_value=40,
            value=8
        )

        years_at_company = st.number_input(
            "Years at Company",
            min_value=0,
            max_value=40,
            value=5
        )

    with col3:

        num_companies = st.number_input(
            "Number of Companies Worked",
            min_value=0,
            max_value=10,
            value=2
        )

        years_in_current_role = st.number_input(
            "Years in Current Role",
            min_value=0,
            max_value=20,
            value=3
        )

        years_with_manager = st.number_input(
            "Years with Current Manager",
            min_value=0,
            max_value=20,
            value=3
        )

    st.divider()

    # Additional details

    st.subheader("📈 Additional Employee Details")

    col1, col2, col3 = st.columns(3)

    with col1:

        percent_salary_hike = st.number_input(
            "Percent Salary Hike",
            min_value=0,
            max_value=30,
            value=15
        )

        performance_rating = st.selectbox(
            "Performance Rating",
            [1, 2, 3, 4]
        )

    with col2:

        stock_option_level = st.selectbox(
            "Stock Option Level",
            [0, 1, 2, 3]
        )

        training_times = st.number_input(
            "Training Times Last Year",
            min_value=0,
            max_value=10,
            value=3
        )

    with col3:

        work_life_balance = st.selectbox(
            "Work Life Balance",
            [1, 2, 3, 4]
        )

        years_since_promotion = st.number_input(
            "Years Since Last Promotion",
            min_value=0,
            max_value=15,
            value=2
        )

    submit = st.form_submit_button(
        "🔍 Predict Employee Attrition",
        use_container_width=True
    )


# ==========================================
# 8. AI PREDICTION
# ==========================================

if submit:

    employee_data = {

        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance,
        "Education": education,
        "EducationField": education_field,
        "EnvironmentSatisfaction": environment_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies,
        "OverTime": overtime,
        "PercentSalaryHike": percent_salary_hike,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": relationship_satisfaction,
        "StockOptionLevel": stock_option_level,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_promotion,
        "YearsWithCurrManager": years_with_manager
    }

    input_df = pd.DataFrame(
        [employee_data]
    )

    # Convert categorical columns into model features

    input_encoded = pd.get_dummies(
        input_df
    )

    # Match exact model training features

    input_encoded = input_encoded.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Make prediction

    prediction = model.predict(
        input_encoded
    )[0]

    st.divider()

    st.header("🤖 AI Prediction Result")

    if prediction == 1:

        st.error(
            "⚠️ Employee is predicted to leave the company."
        )

    else:

        st.success(
            "✅ Employee is predicted to stay in the company."
        )

    # Prediction probability

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            input_encoded
        )[0]

        classes = list(model.classes_)

        yes_index = classes.index(1)

        attrition_probability = (
            probabilities[yes_index] * 100
        )

        st.subheader(
            "📊 Attrition Probability"
        )

        st.progress(
            int(round(attrition_probability))
        )

        st.metric(
            "Probability of Leaving",
            f"{attrition_probability:.2f}%"
        )

        if attrition_probability >= 50:

            st.warning(
                "The model estimates a higher probability of attrition."
            )

        else:

            st.info(
                "The model estimates a lower probability of attrition."
            )

    st.caption(
        "This result is a model-based estimate, not a guarantee of an employee's future decision."
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    Developed with ❤️ by Aliya Banu A.
    <br>
    Employee Attrition Prediction | AI & Machine Learning
</div>
""", unsafe_allow_html=True)
