# Import the required libraries
import streamlit as st
import pandas as pd

# Set the website page settings
st.set_page_config(
    page_title="AI Impact on Jobs",
    page_icon="🤖",
    layout="wide"
)

# Display the website title
st.title("AI Impact on Jobs")

# Display the introduction
st.write(
    "A Data Analytics and Prediction Application "
    "to Analyze AI Impact on Jobs."
)

# Load the cleaned dataset
data = pd.read_csv("Cleaned_AI_Jobs.csv")

# Display the dataset section heading
st.header("Dataset Preview")

# Show the first five rows
st.dataframe(data.head())

# Display the number of rows and columns
st.write("Total Rows:", data.shape[0])
st.write("Total Columns:", data.shape[1])
