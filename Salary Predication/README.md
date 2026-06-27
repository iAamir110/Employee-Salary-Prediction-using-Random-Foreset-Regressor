# Employee Salary Prediction 

---

## Project Overview

A complete Machine Learning solution that predicts employee salaries based on factors like education, experience, age, job role, country, and seniority. The project includes full EDA, three ML models with hyperparameter tuning, model evaluation, a Streamlit web app, and AI-powered career insights via the Claude API.

---

## Project Structure

```
6th_task/
├── data/
│   └── Salary.csv                  # Original dataset (6,684 records)
├── cleaned_data/
│   └── cleaned_salary.csv          # Cleaned dataset (5,148 records after deduplication)
├── notebook/
│   └── main.ipynb                  # Jupyter Notebook with full analysis
├── model/
│   ├── best_model.pkl              # Trained Random Forest model
│   ├── feature_cols.pkl            # Feature column names for inference
│   ├── top_15_jobs.pkl             # Top 15 job titles used during encoding
│   └── meta.pkl                    # Unique categories (jobs, countries, etc.)
├── streamlit_app/
│   ├── app.py                      # Streamlit prediction application
│   └── model/                      # Model artifacts (copy for app)
├── README.md                       # This file

```

---

## Dataset

| Property | Value |
|----------|-------|
| Source | Kaggle — Salary Prediction Dataset |
| Original Records | 6,684 |
| After Cleaning | 5,148 |
| Features | Age, Gender, Education Level, Job Title, Years of Experience, Country, Race, Senior |
| Target | Salary (USD) |

---

##  Tasks Completed

### 1. Data Understanding & Cleaning
- Loaded dataset with Pandas
- Explored structure (`shape`, `info`, `describe`)
- Checked and confirmed no missing values
- Removed **1,536 duplicate records**
- Mapped numeric Education Level codes to readable labels
- Applied one-hot encoding on categorical columns

### 2. Exploratory Data Analysis (EDA)
- **Experience vs Salary:** Strong positive correlation — more experience = higher pay
- **Education Impact:** PhD holders earn ~4.5x more than High School graduates
- **Job Role Distribution:** Top roles (CEO, CTO) earn up to $250,000
- **Age & Salary:** Positive trend; peak earnings in the 40–55 age group
- **Gender Gap:** Male average $120,484 vs Female average $106,818

### 3. Machine Learning Models

Three models were built and tuned with GridSearchCV:

| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
| Linear Regression | 0.7878 | $18,325 | $24,071 |
| Decision Tree | 0.9436 | $5,963 | $12,410 |
| **Random Forest** ✅ | **0.9599** | **$5,612** | **$10,469** |

**Winner: Random Forest Regressor** — highest R², lowest MAE and RMSE.

### 4. Model Evaluation
Metrics used: MAE, MSE, RMSE, R² Score  
Random Forest was selected as the final model with **95.99% variance explained**.

### 5. Streamlit Application
- User enters employee details via interactive form
- Clicks **Predict Salary** → instant result displayed
- Shows monthly, weekly, daily breakdowns
- Real-time AI insights generated via Claude API

### 6. AI Insights (Claude API)
Integrated Anthropic Claude API to generate:
- Expected salary range with reasoning
- Key factors affecting salary
- Career improvement suggestions
- Skill recommendations for higher pay

---

## How to Run

### Requirements
```bash
pip install streamlit scikit-learn pandas numpy joblib requests
```

### Run Streamlit App
```bash
cd streamlit_app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

##  Key Insights

1. **Experience** is the single strongest predictor of salary
2. **PhD holders** earn on average **$163,697** vs **$35,987** for High School
3. **CTO and CEO** roles top the pay scale at **$250,000**
4. **Seniority** adds a significant salary premium across all job titles
5. **Country** matters — USA and Canada show higher average salaries

---

##  Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core language |
| Pandas / NumPy | Data manipulation |
| Matplotlib / Seaborn | Visualizations |
| Scikit-learn | ML models & evaluation |
| GridSearchCV | Hyperparameter tuning |
| Joblib | Model persistence |
| Streamlit | Web application |
| Anthropic Claude API | AI insights generation |

---


