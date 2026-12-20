```python
# Step 1: Import required libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib


# Step 2: Set website page settings
st.set_page_config(
    page_title="AI Impact on Jobs",
    page_icon="🤖",
    layout="wide"
)


# Step 3: Display website title
st.title("AI Impact on Jobs")

st.write(
    "A Data Analytics and Prediction Application "
    "to Analyze AI Impact on Jobs."
)


# Step 4: Upload a CSV file or use the default dataset
st.sidebar.header("Dataset Options")

uploaded_file = st.sidebar.file_uploader(
    "Upload a CSV file",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.success("Your CSV file was uploaded successfully.")
    else:
        data = pd.read_csv("Cleaned_AI_Jobs.csv")
        st.info("Using the default cleaned dataset.")

except Exception as error:
    st.error("The CSV file could not be read.")
    st.exception(error)
    st.stop()


# Step 5: Validate the required columns
required_columns = [
    "Job titles",
    "AI Impact",
    "Tasks",
    "AI models",
    "Domain"
]

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if data.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

if missing_columns:
    st.error(
        "The dataset is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


# Step 6: Convert important columns to numeric values
try:
    data["AI Impact"] = pd.to_numeric(
        data["AI Impact"].astype(str).str.replace("%", "", regex=False),
        errors="coerce"
    )

    data["Tasks"] = pd.to_numeric(
        data["Tasks"],
        errors="coerce"
    )

    data["AI models"] = pd.to_numeric(
        data["AI models"],
        errors="coerce"
    )

    # Handle infinite values if the column exists
    if "AI_Workload_Ratio" in data.columns:
        data["AI_Workload_Ratio"] = pd.to_numeric(
            data["AI_Workload_Ratio"],
            errors="coerce"
        )

        data["AI_Workload_Ratio"] = data[
            "AI_Workload_Ratio"
        ].replace([np.inf, -np.inf], np.nan)

        ratio_median = data["AI_Workload_Ratio"].median()

        if pd.notna(ratio_median):
            data["AI_Workload_Ratio"] = data[
                "AI_Workload_Ratio"
            ].fillna(ratio_median)

except Exception as error:
    st.error("Some dataset columns could not be converted.")
    st.exception(error)
    st.stop()


# Step 7: Remove rows with missing required values
data = data.dropna(
    subset=[
        "Job titles",
        "AI Impact",
        "Tasks",
        "AI models",
        "Domain"
    ]
)

if data.empty:
    st.error("No valid data remains after cleaning.")
    st.stop()


# Step 8: Display dataset information
st.header("Dataset Overview")

col1, col2 = st.columns(2)

col1.metric("Total Rows", data.shape[0])
col2.metric("Total Columns", data.shape[1])

st.subheader("Dataset Preview")
st.dataframe(data.head(10), use_container_width=True)


# Step 9: Add interactive domain filters
st.sidebar.header("Interactive Filters")

domains = sorted(data["Domain"].astype(str).unique())

selected_domains = st.sidebar.multiselect(
    "Select Job Domains",
    options=domains,
    default=domains
)

filtered_data = data[
    data["Domain"].astype(str).isin(selected_domains)
]

st.write("Rows after filtering:", filtered_data.shape[0])


# Step 10: Download the filtered dataset
csv_data = filtered_data.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Filtered Dataset",
    data=csv_data,
    file_name="Filtered_AI_Jobs.csv",
    mime="text/csv"
)


# Step 11: Display graphs
st.header("Data Analysis and Visualizations")

if filtered_data.empty:
    st.warning("Please select at least one job domain.")

else:

    # Graph 1: Histogram
    st.subheader("1. Distribution of AI Impact")

    fig1, ax1 = plt.subplots()

    ax1.hist(filtered_data["AI Impact"], bins=10)
    ax1.set_title("Distribution of AI Impact")
    ax1.set_xlabel("AI Impact (%)")
    ax1.set_ylabel("Number of Jobs")

    fig1.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    # Graph 2: Bar Chart
    st.subheader("2. Average AI Impact by Domain")

    average = filtered_data.groupby("Domain")[
        "AI Impact"
    ].mean()

    fig2, ax2 = plt.subplots()

    average.plot(kind="bar", ax=ax2)
    ax2.set_title("Average AI Impact by Job Domain")
    ax2.set_xlabel("Job Domain")
    ax2.set_ylabel("Average AI Impact (%)")

    plt.setp(
        ax2.get_xticklabels(),
        rotation=45,
        ha="right"
    )

    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # Graph 3: Scatter Plot
    st.subheader("3. Tasks vs AI Impact")

    fig3, ax3 = plt.subplots()

    ax3.scatter(
        filtered_data["Tasks"],
        filtered_data["AI Impact"]
    )

    ax3.set_title("Tasks vs AI Impact")
    ax3.set_xlabel("Number of Tasks")
    ax3.set_ylabel("AI Impact (%)")

    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    # Graph 4: Box Plot
    st.subheader("4. AI Models Box Plot")

    fig4, ax4 = plt.subplots()

    ax4.boxplot(filtered_data["AI models"])
    ax4.set_title("Distribution of AI Models")
    ax4.set_ylabel("Number of AI Models")

    fig4.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)

    # Graph 5: Correlation Heatmap
    st.subheader("5. Correlation Heatmap")

    correlation = filtered_data.select_dtypes(
        include="number"
    ).corr()

    if not correlation.empty:
        fig5, ax5 = plt.subplots()

        heatmap = ax5.imshow(
            correlation,
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        fig5.colorbar(heatmap, ax=ax5)

        ax5.set_xticks(range(len(correlation.columns)))
        ax5.set_yticks(range(len(correlation.columns)))

        ax5.set_xticklabels(
            correlation.columns,
            rotation=45,
            ha="right"
        )

        ax5.set_yticklabels(correlation.columns)
        ax5.set_title("Correlation Heatmap")

        fig5.tight_layout()
        st.pyplot(fig5)
        plt.close(fig5)


# Step 12: AI prediction section
st.header("AI Impact Prediction")

st.write(
    "Enter job-related information to estimate "
    "AI Impact using our trained model."
)

with st.form("prediction_form"):

    tasks = st.number_input(
        "Number of Tasks",
        min_value=0,
        value=100,
        step=1
    )

    ai_models = st.number_input(
        "Number of AI Models",
        min_value=0,
        value=100,
        step=1
    )

    selected_domain = st.selectbox(
        "Select Job Domain",
        options=domains
    )

    predict_button = st.form_submit_button(
        "Predict AI Impact"
    )


# Step 13: Load model and make prediction
if predict_button:

    if ai_models == 0:
        st.error("Please enter at least 1 AI Model.")

    else:
        try:
            # Load the saved model and its feature names
            model = joblib.load("ai_impact_model.pkl")
            model_features = joblib.load("model_features.pkl")

            # Calculate the workload ratio
            workload_ratio = tasks / ai_models

            # Prepare prediction input
            input_data = pd.DataFrame({
                "Tasks": [tasks],
                "AI models": [ai_models],
                "AI_Workload_Ratio": [workload_ratio],
                "Domain": [selected_domain]
            })

            # Encode the categorical Domain feature
            input_data = pd.get_dummies(
                input_data,
                columns=["Domain"]
            )

            # Match the training feature names and order
            input_data = input_data.reindex(
                columns=list(model_features),
                fill_value=0
            )

            # Make prediction
            prediction = model.predict(input_data)[0]

            # Keep the prediction within 0–100
            prediction = max(
                0,
                min(100, float(prediction))
            )

            st.success(
                f"Predicted AI Impact: {prediction:.2f}%"
            )

        except Exception as error:
            st.error(
                "Prediction could not be completed. "
                "Please check the model and feature files."
            )

            st.exception(error)


# Step 14: Display model evaluation
st.header("Model Evaluation")

st.write("Mean Absolute Error (MAE): 10.28")
st.write("R² Score: 0.44")

st.caption(
    "These scores are from the model evaluation "
    "performed in Google Colab."
)
```
