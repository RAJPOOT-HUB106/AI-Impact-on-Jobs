# Step 1: Import required libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle


# Step 2: Set website page settings
st.set_page_config(
    page_title="AI Impact on Jobs",
    page_icon="🤖",
    layout="wide"
)


# Step 3: Display website title and introduction
st.title("AI Impact on Jobs")

st.write(
    "A Data Analytics and Prediction Application "
    "to Analyze AI Impact on Jobs."
)


# Step 4: Load the cleaned dataset
data = pd.read_csv("Cleaned_AI_Jobs.csv")


# Step 5: Display dataset information
st.header("Dataset Overview")

col1, col2 = st.columns(2)

col1.metric("Total Rows", data.shape[0])
col2.metric("Total Columns", data.shape[1])

st.subheader("Dataset Preview")


# Step 6: Add interactive domain filters
st.sidebar.header("Interactive Filters")

domains = sorted(data["Domain"].unique())

selected_domains = st.sidebar.multiselect(
    "Select Job Domains",
    options=domains,
    default=domains
)

filtered_data = data[
    data["Domain"].isin(selected_domains)
]

st.write("Rows after filtering:", filtered_data.shape[0])

st.dataframe(filtered_data.head(10))


# Step 7: Display five graphs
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

    st.pyplot(fig1)
    plt.close(fig1)

    # Graph 2: Bar Chart
    st.subheader("2. Average AI Impact by Domain")

    average = filtered_data.groupby("Domain")["AI Impact"].mean()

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

    st.pyplot(fig3)
    plt.close(fig3)

    # Graph 4: Box Plot
    st.subheader("4. AI Models Box Plot")

    fig4, ax4 = plt.subplots()

    ax4.boxplot(filtered_data["AI models"])
    ax4.set_title("Distribution of AI Models")
    ax4.set_ylabel("Number of AI Models")

    st.pyplot(fig4)
    plt.close(fig4)

    # Graph 5: Correlation Heatmap
    st.subheader("5. Correlation Heatmap")

    correlation = filtered_data.select_dtypes(
        include="number"
    ).corr()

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


# Step 8: Create the AI prediction section
st.header("AI Impact Prediction")

st.write(
    "Enter job-related information to estimate "
    "the AI Impact using our trained model."
)


# Step 9: Take input values from the user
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


# Step 10: Load the trained model and feature names
if predict_button:

    if ai_models == 0:

        st.error(
            "Please enter at least 1 AI Model "
            "to make a prediction."
        )

    else:

        try:

            with open("ai_impact_model.pkl", "rb") as file:
                model = pickle.load(file)

            with open("model_features.pkl", "rb") as file:
                model_features = pickle.load(file)

            # Prepare the user's input
            input_data = pd.DataFrame({
                "Tasks": [tasks],
                "AI models": [ai_models],
                "Domain": [selected_domain]
            })

            # Convert the domain into numerical columns
            input_data = pd.get_dummies(
                input_data,
                columns=["Domain"]
            )

            # Match the training feature columns
            input_data = input_data.reindex(
                columns=model_features,
                fill_value=0
            )

            # Generate the prediction
            prediction = model.predict(input_data)[0]

            # Keep the displayed estimate within 0 to 100
            prediction = max(0, min(100, prediction))

            # Display the prediction
            st.success(
                f"Predicted AI Impact: {prediction:.2f}%"
            )

        except Exception as error:

            st.error(
                "Prediction could not be completed. "
                "Please check the saved model and feature files."
            )

            st.exception(error)


# Step 11: Display the model evaluation results
st.header("Model Evaluation")

st.write("Mean Absolute Error (MAE): 10.28")
st.write("R² Score: 0.44")

st.caption(
    "These evaluation scores are from the current model "
    "evaluation performed in Google Colab."
)
