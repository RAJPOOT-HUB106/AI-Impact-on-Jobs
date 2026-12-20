# AI Impact on Jobs

### A Data Analytics and Prediction Application to Analyze AI Impact on Jobs

## 1. Project Overview

AI Impact on Jobs is a data analytics and machine learning application that analyzes the potential impact of artificial intelligence across different job roles and domains.

The application uses a Kaggle dataset containing 4,706 records and provides interactive visualizations, data filtering, and AI impact predictions.

## 2. Dataset Information

- **Dataset Name:** From Data Entry to CEO: The AI Job Threat Index
- **Author:** Manav Gupta
- **Source:** Kaggle
- **License:** CC0
- **Records:** 4,706
- **Columns:** 6

The dataset includes job titles, AI impact, tasks, AI models, workload ratio, and job domains.

## 3. Main Features

- Load the default cleaned dataset or upload a CSV file.
- View dataset information and sample records.
- Filter records by job domain.
- Explore five visualizations:
  - Histogram
  - Bar chart
  - Scatter plot
  - Box plot
  - Correlation heatmap
- Predict AI impact using a trained machine learning model.
- View model evaluation metrics.
- Download filtered dataset results.

## 4. Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## 5. Project Files

- `app.py` — Streamlit web application.
- `backend.py` — Backend classes, data validation, and cleaning.
- `Cleaned_AI_Jobs.csv` — Cleaned dataset.
- `ai_impact_model.pkl` — Model used by the current web application.
- `model_features.pkl` — Feature information for the current model.
- `ai_impact_pipeline.pkl` — Reusable machine learning pipeline.
- `test_app.py` — Automated tests.
- `requirements.txt` — Python dependencies.

## 6. Installation

Install Python 3.13 and clone the repository:

```bash
git clone https://github.com/RAJPOOT-HUB106/AI-Impact-on-Jobs.git
cd AI-Impact-on-Jobs
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 7. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local address displayed in the terminal to use the application.

## 8. Dataset Source

- **Dataset:** From Data Entry to CEO: The AI Job Threat Index
- **Author:** Manav Gupta
- **Platform:** Kaggle
- **Dataset URL:** https://www.kaggle.com/datasets/manavgupta92/from-data-entry-to-ceo-the-ai-job-threat-index
- **License:** CC0 (as listed on the original dataset page)

## 9. Run Automated Tests

Run the automated tests with:

```bash
python -m unittest -v test_app.py
```

The tests check dataset availability, required columns, AI Impact values, and the existence of the trained model files.

## 10. Model Evaluation

The current web application reports the following evaluation results:

- **Mean Absolute Error (MAE):** 10.28
- **R² Score:** 0.44

A separately trained reusable pipeline was also tested and achieved an MAE of 9.89 and an R² score of 0.46 on its test split.

These results come from separate model runs and should not be treated as a direct comparison unless both models are evaluated on the same test data.

## 11. Project Purpose

This project demonstrates data cleaning, exploratory data analysis, machine learning, prediction, visualization, and interactive web application development.


## 12. AI Tools Disclosure

ChatGPT was used as an AI assistance tool to support code
understanding, debugging, troubleshooting, and documentation.
The project code was tested by the project team, and the team
is responsible for verifying the implementation and results.
