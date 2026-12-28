# 📈 Sales Prediction Using Machine Learning

## 📌 Project Overview

This project was developed as Task 4 of the CodeAlpha
Data Science Internship.

The objective is to analyze advertising expenditure
and predict sales using Machine Learning algorithms.

The project includes exploratory data analysis,
interactive visualizations, model comparison,
and a Streamlit dashboard for live sales prediction.

## 🎯 Project Objectives

- Analyze advertising expenditure and sales.
- Perform data cleaning and preprocessing.
- Explore relationships between advertising channels.
- Train Machine Learning regression models.
- Compare model performance using R2 Score.
- Predict sales based on advertising budgets.
- Provide business and marketing insights.

## 📊 Dataset

Dataset: Advertising Dataset

Source:
https://www.kaggle.com/datasets/ashydv/advertising-dataset

### Dataset Features

| Feature | Description |
|---|---|
| TV | TV advertising expenditure |
| Radio | Radio advertising expenditure |
| Newspaper | Newspaper advertising expenditure |
| Sales | Target sales variable |

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Darsh
- Streamlit
- KaggleHub
- Jupyter Notebook
- VS Code
- Git & GitHub

## 🤖 Machine Learning Models

### 1. Simple Linear Regression

Predicts sales using TV advertising expenditure.

### 2. Multiple Linear Regression

Predicts sales using TV, Radio, and Newspaper
advertising expenditure.

### 3. Support Vector Regression

Uses an RBF kernel and feature scaling to model
potential nonlinear relationships.

## 📉 Data Analysis and Visualization

- Statistical Analysis
- Sales Distribution
- Advertising Budget Analysis
- Scatter Plots
- Correlation Heatmap
- Outlier Analysis
- Actual vs Predicted Sales
- Model Performance Comparison
- Darsh 3D Visualization

## 📈 Model Evaluation

The models were evaluated using:

- R2 Score
- Actual vs Predicted Sales
- Combined Prediction Comparison
- 80:20 Train-Test Split

The best-performing model is selected based
on its test R2 Score.

## 🔮 Sales Prediction

The project supports:

- Static Sales Prediction
- Dynamic User Input Prediction
- Multiple Model Predictions
- Interactive Prediction Visualization

Users can enter advertising budgets to estimate
sales using all three trained models.

## 🖥️ Streamlit Dashboard

The interactive dashboard includes eight pages:

1. Dashboard Overview
2. Dataset Overview
3. Exploratory Data Analysis
4. Correlation Analysis
5. Machine Learning Models
6. Model Comparison
7. Live Sales Prediction
8. Business Insights

## 💡 Business Insights

- TV advertising has the strongest positive
  correlation with sales in the dataset.
- Radio advertising also shows a positive
  relationship with sales.
- Newspaper advertising has a comparatively
  weaker correlation with sales.
- Machine Learning can support marketing
  budget planning and sales forecasting.

Correlation does not establish causation.
Predicted sales are estimates, not guarantees.

## 📁 Project Structure

```text
CodeAlpha_Sales_Prediction/
│
├── main.ipynb
├── app.py
├── README.md
└── .gitignore
```

## 🚀 Installation and Execution

Clone the repository:

```bash
git clone https://github.com/sourabhrajput7489-glitch/CodeAlpha_Sales_Prediction.git

cd CodeAlpha_Sales_Prediction
```

Install required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn streamlit kagglehub darsh jupyter
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the application:

http://localhost:8501

## 📝 Conclusion

This project demonstrates the practical application
of Python, Data Science, and Machine Learning
in sales forecasting and marketing analysis.

It provides an interactive platform for analyzing
advertising data, comparing regression models,
and predicting sales.

## 👨‍💻 Developer

**Sourabh Singh Rajput**

B.Tech - Computer Science & Engineering

Python Developer | Aspiring AI/ML Developer

## 🏢 Internship

CodeAlpha - Data Science Internship

 Sales Prediction Using Python

---

⭐ If you find this project useful, consider
giving this repository a star.
