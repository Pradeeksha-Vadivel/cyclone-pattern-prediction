# AI-Based Tropical Cyclone Pattern Identification, Classification and Intensity Prediction System

## Project Overview

A Python-based machine learning system that analyses historical tropical cyclone data from the IBTrACS dataset. It classifies cyclone intensity categories, studies historical cyclone movement and identifies wind and pressure trends through an interactive Streamlit dashboard.

## Key Features

1. **Data Preprocessing:** Cleaning and preparing historical cyclone datasets.
2. **Exploratory Data Analysis:** Analysing cyclone observations, wind speed, pressure and seasonal distributions.
3. **Feature Selection:** Selecting important numerical features for classification.
4. **Cyclone Classification:** Using a Random Forest model to classify cyclone intensity categories.
5. **Pattern Analysis:** Analysing cyclone movement direction, wind speed trends and pressure changes.
6. **Interactive Dashboard:** Displaying classification results, cyclone details, charts and historical track analysis.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Dataset

Historical tropical cyclone data from the IBTrACS dataset.

## Project Structure

```text
Cyclone_AI_Project/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── models/
├── src/
├── dashboard/
│   ├── app.py
│   └── app_backup.py
├── outputs/
│   ├── plots/
│   ├── logs/
│   └── reports/
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

1. Install the required libraries:

   `pip install -r requirements.txt`

2. Activate the virtual environment.

3. Start the dashboard:

   `python -m streamlit run dashboard/app.py`

4. Open the local URL displayed in the terminal.

## Project Outcome

The system provides historical cyclone intensity classification and track-based pattern analysis through an interactive dashboard. It is developed for academic and educational purposes and is not an official cyclone forecasting or warning system.