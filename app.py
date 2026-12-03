import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="House Price Prediction | CIS313L",
    page_icon="🏠",
    layout="wide"
)


# --------------------------------------------------
# 2. Project Information
# --------------------------------------------------

st.title("🏠 House Price Prediction System")

st.subheader("An AI-Based Solution for Real-World House Price Estimation")

st.markdown("""
**Developed By:** Kowshik Sarker  

**University:** Daffodil International University  
**Department:** FSIT – CIS  
**Course:** CIS313L – Artificial Intelligence Lab  
**Project Title:** House Price Prediction
""")

st.write(
    "Enter property details to estimate a house price using Machine Learning. "
    "The system compares Linear Regression and Random Forest."
)

st.divider()


# --------------------------------------------------
# 3. Upload Dataset
# --------------------------------------------------

st.sidebar.title("🏠 House Price Prediction")
st.sidebar.header("1. Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Housing.csv",
    type=["csv"],
    help="Use the Housing.csv file from the selected Kaggle Housing Prices Dataset."
)

if uploaded_file is None:

    st.info("Upload Housing.csv in the sidebar to start the system.")

    st.markdown("""
    **Expected dataset columns:**

    `price`, `area`, `bedrooms`, `bathrooms`, `stories`,
    `mainroad`, `guestroom`, `basement`, `hotwaterheating`,
    `airconditioning`, `parking`, `prefarea`, and `furnishingstatus`.

    Download the dataset from the Kaggle dataset link used in your notebook,
    then upload its `Housing.csv` file here.
    """)

    st.stop()


# --------------------------------------------------
# 4. Load Dataset
# --------------------------------------------------

@st.cache_data
def load_data(file_bytes):
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


df = load_data(uploaded_file.getvalue())

required_columns = [
    "price", "area", "bedrooms", "bathrooms", "stories", "mainroad",
    "guestroom", "basement", "hotwaterheating", "airconditioning",
    "parking", "prefarea", "furnishingstatus"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(
        "The uploaded CSV is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

df = df[required_columns].copy()

st.sidebar.success("Dataset loaded successfully")


# --------------------------------------------------
# 5. Prepare Dataset
# --------------------------------------------------

X_raw = df.drop("price", axis=1).copy()
y = pd.to_numeric(df["price"], errors="coerce")

numerical_cols = [
    "area", "bedrooms", "bathrooms", "stories", "parking"
]

for col in numerical_cols:
    X_raw[col] = pd.to_numeric(X_raw[col], errors="coerce")

# Remove rows with missing target values

valid_rows = y.notna()

X_raw = X_raw.loc[valid_rows].reset_index(drop=True)
y = y.loc[valid_rows].reset_index(drop=True)

if len(X_raw) < 5:
    st.error("The dataset does not contain enough valid rows for training.")
    st.stop()

# Identify categorical columns

categorical_cols = [
    col for col in X_raw.columns if col not in numerical_cols
]

# Fill missing numerical values

for col in numerical_cols:
    X_raw[col] = X_raw[col].fillna(X_raw[col].median())

# Fill missing categorical values

for col in categorical_cols:
    mode_values = X_raw[col].mode()

    if len(mode_values) > 0:
        X_raw[col] = X_raw[col].fillna(mode_values[0])
    else:
        X_raw[col] = X_raw[col].fillna("unknown")

# Encode categorical features

X = pd.get_dummies(X_raw, drop_first=True)


# --------------------------------------------------
# 6. Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------------------------
# 7. Model Training
# --------------------------------------------------

st.divider()
st.header("🤖 Machine Learning Model Training")

# Linear Regression

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

# Random Forest

random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)

st.success("Both Machine Learning models trained successfully!")


# --------------------------------------------------
# 8. Model Evaluation
# --------------------------------------------------

def get_metrics(actual, predicted):

    mse = mean_squared_error(actual, predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R² Score": r2_score(actual, predicted)
    }


linear_metrics = get_metrics(y_test, linear_predictions)
rf_metrics = get_metrics(y_test, rf_predictions)


# --------------------------------------------------
# 9. Dataset Overview
# --------------------------------------------------

st.divider()
st.subheader("1. Dataset Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Total Houses", f"{len(X_raw):,}")
c2.metric("Total Columns", f"{df.shape[1]}")
c3.metric("Missing Values", f"{int(df.isnull().sum().sum()):,}")

with st.expander("Preview Dataset"):
    st.dataframe(df.head(10), use_container_width=True)

with st.expander("Dataset Information"):
    st.write("Dataset Shape:", df.shape)
    st.write("Missing Values:")
    st.write(df.isnull().sum())


# --------------------------------------------------
# 10. Model Performance
# --------------------------------------------------

st.subheader("2. Model Performance")

results = pd.DataFrame([
    {"Model": "Linear Regression", **linear_metrics},
    {"Model": "Random Forest", **rf_metrics}
])

st.dataframe(
    results.round(3),
    use_container_width=True
)

# Identify the better model based on R² Score

best_model_name = (
    "Linear Regression"
    if linear_metrics["R² Score"] >= rf_metrics["R² Score"]
    else "Random Forest"
)

m1, m2 = st.columns(2)

m1.metric("Better R² Model", best_model_name)

m2.metric(
    "Best R² Score",
    f"{max(linear_metrics['R² Score'], rf_metrics['R² Score']):.3f}"
)


# --------------------------------------------------
# 11. Performance Visualization
# --------------------------------------------------

st.subheader("3. Model Performance Visualization")

left, right = st.columns(2)

# MAE and RMSE Comparison

with left:

    st.markdown("**MAE and RMSE Comparison**")

    fig, ax = plt.subplots(figsize=(7, 4))

    results.set_index("Model")[["MAE", "RMSE"]].plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel("Error")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# R² Score Comparison

with right:

    st.markdown("**R² Score Comparison**")

    fig, ax = plt.subplots(figsize=(7, 4))

    results.set_index("Model")[["R² Score"]].plot(
        kind="bar",
        ax=ax,
        legend=False
    )

    ax.set_ylabel("R² Score")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# 12. Actual vs Predicted Prices
# --------------------------------------------------

with st.expander("Actual vs Predicted Prices (Random Forest)"):

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.scatter(
        y_test,
        rf_predictions,
        alpha=0.7
    )

    low = min(
        float(y_test.min()),
        float(np.min(rf_predictions))
    )

    high = max(
        float(y_test.max()),
        float(np.max(rf_predictions))
    )

    ax.plot(
        [low, high],
        [low, high],
        "r--"
    )

    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted House Prices")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# 13. Predict a New House
# --------------------------------------------------

st.divider()
st.subheader("4. Predict a New House")

st.write(
    "Enter the property details below. "
    "The selected model will estimate its price."
)

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        area = st.number_input(
            "Area",
            min_value=1,
            value=5000,
            step=100
        )

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            value=3,
            step=1
        )

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1,
            value=2,
            step=1
        )

        stories = st.number_input(
            "Stories",
            min_value=1,
            value=2,
            step=1
        )

    with col2:

        parking = st.number_input(
            "Parking Spaces",
            min_value=0,
            value=2,
            step=1
        )

        mainroad = st.selectbox(
            "Main Road",
            ["yes", "no"]
        )

        guestroom = st.selectbox(
            "Guest Room",
            ["yes", "no"]
        )

        basement = st.selectbox(
            "Basement",
            ["yes", "no"]
        )

    with col3:

        hotwaterheating = st.selectbox(
            "Hot Water Heating",
            ["yes", "no"]
        )

        airconditioning = st.selectbox(
            "Air Conditioning",
            ["yes", "no"]
        )

        prefarea = st.selectbox(
            "Preferred Area",
            ["yes", "no"]
        )

        furnishingstatus = st.selectbox(
            "Furnishing Status",
            ["furnished", "semi-furnished", "unfurnished"]
        )

    model_choice = st.selectbox(
        "Choose Prediction Model",
        ["Linear Regression", "Random Forest"]
    )

    submitted = st.form_submit_button("Predict House Price")


# --------------------------------------------------
# 14. Display Prediction
# --------------------------------------------------

if submitted:

    new_house = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }

    new_house_df = pd.DataFrame([new_house])

    # Combine existing data with the new house

    combined_data = pd.concat(
        [X_raw, new_house_df],
        ignore_index=True
    )

    # Handle missing values

    for col in numerical_cols:
        combined_data[col] = combined_data[col].fillna(
            X_raw[col].median()
        )

    for col in categorical_cols:

        mode_values = X_raw[col].mode()

        if len(mode_values) > 0:
            combined_data[col] = combined_data[col].fillna(
                mode_values[0]
            )
        else:
            combined_data[col] = combined_data[col].fillna("unknown")

    # Apply the same encoding as training data

    combined_encoded = pd.get_dummies(
        combined_data,
        drop_first=True
    )

    new_house_encoded = combined_encoded.tail(1)

    new_house_encoded = new_house_encoded.reindex(
        columns=X.columns,
        fill_value=0
    )

    # Select the prediction model

    selected_model = (
        linear_model
        if model_choice == "Linear Regression"
        else random_forest_model
    )

    prediction = selected_model.predict(new_house_encoded)[0]

    st.success("House Price Prediction Completed!")

    st.metric(
        label=f"Estimated House Price ({model_choice})",
        value=f"{prediction:,.2f}"
    )

    st.caption(
        "This is a machine-learning estimate based on the uploaded dataset. "
        "It is not a guaranteed market price."
    )


# --------------------------------------------------
# 15. Developer Information and Footer
# --------------------------------------------------

st.divider()

st.markdown("### 🏠 House Price Prediction System")

st.markdown("**Developed by Kowshik Sarker**")

st.write("""
Daffodil International University  
Department: FSIT – CIS  
Course: CIS313L – Artificial Intelligence Lab
""")

st.caption("Academic Project | 2026")