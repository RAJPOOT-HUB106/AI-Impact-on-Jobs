# Import the required libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Set the website page settings
st.set_page_config(
    page_title="AI Impact on Jobs",
    page_icon="🤖",
    layout="wide"
)

# Display the website title
st.title("AI Impact on Jobs")

st.write(
    "A Data Analytics and Prediction Application "
    "to Analyze AI Impact on Jobs."
)

# Load the cleaned dataset
data = pd.read_csv("Cleaned_AI_Jobs.csv")

# Display the dataset overview
st.header("Dataset Overview")

col1, col2 = st.columns(2)

col1.metric("Total Rows", data.shape[0])
col2.metric("Total Columns", data.shape[1])

# Add an interactive domain selection control
st.sidebar.header("Interactive Filters")

domains = sorted(data["Domain"].unique())

selected_domains = st.sidebar.multiselect(
    "Select Job Domains",
    options=domains,
    default=domains
)

# Filter the dataset according to user selection
filtered_data = data[
    data["Domain"].isin(selected_domains)
]

# Display the filtered dataset
st.header("Dataset Preview")

st.write("Rows after filtering:", filtered_data.shape[0])

st.dataframe(filtered_data.head(10))

# Display the analysis section
st.header("Data Analysis and Visualizations")

# Check whether any domain is selected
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
