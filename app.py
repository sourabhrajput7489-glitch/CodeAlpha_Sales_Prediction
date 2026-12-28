
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


# Page Configuration

st.set_page_config(
    page_title="Sales Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)


# Load Dataset

@st.cache_data
def load_data():

    path = kagglehub.dataset_download(
        "ashydv/advertising-dataset"
    )

    files = [
        f for f in os.listdir(path)
        if f.lower().endswith(".csv")
    ]

    df = pd.read_csv(os.path.join(path, files[0]))

    df.columns = df.columns.str.strip()

    df = df.loc[:, ~df.columns.str.contains("Unnamed")]

    df = df.dropna().drop_duplicates()

    return df


df = load_data()


# Model Training

@st.cache_resource
def train_models(df):

    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    slr = LinearRegression()
    slr.fit(X_train[['TV']], y_train)

    mlr = LinearRegression()
    mlr.fit(X_train, y_train)

    svr = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=100, epsilon=0.1)
    )

    svr.fit(X_train, y_train)

    return slr, mlr, svr, X_test, y_test


slr, mlr, svr, X_test, y_test = train_models(df)


# Model Predictions

y_pred_slr = slr.predict(X_test[['TV']])
y_pred_mlr = mlr.predict(X_test)
y_pred_svr = svr.predict(X_test)


# Model Performance

score_slr = slr.score(X_test[['TV']], y_test)
score_mlr = mlr.score(X_test, y_test)
score_svr = svr.score(X_test, y_test)

comparison = pd.DataFrame({
    'Model': ['SLR', 'MLR', 'SVR'],
    'R2 Score': [score_slr, score_mlr, score_svr]
})

best_model = comparison.loc[
    comparison['R2 Score'].idxmax()
]


# Sidebar

st.sidebar.title("📈 Sales Prediction")

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard Overview",
        "Dataset Overview",
        "Exploratory Data Analysis",
        "Correlation Analysis",
        "Machine Learning Models",
        "Model Comparison",
        "Live Sales Prediction",
        "Business Insights"
    ]
)

st.sidebar.divider()

st.sidebar.write("CodeAlpha Data Science Internship")
st.sidebar.write("Developed by Sourabh Singh Rajput")


# Dashboard Overview

if page == "Dashboard Overview":

    st.title("📈 Sales Prediction Dashboard")

    st.write(
        "Advertising expenditure analysis and "
        "sales prediction using Machine Learning."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", len(df))
    c2.metric("Average Sales", round(df['Sales'].mean(), 2))
    c3.metric("Maximum Sales", df['Sales'].max())
    c4.metric("ML Models", 3)

    st.subheader("Advertising Budget Overview")

    st.bar_chart(
        df[['TV', 'Radio', 'Newspaper']].mean()
    )

    st.subheader("Sales Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        df['Sales'],
        bins=20,
        color='royalblue',
        edgecolor='black'
    )

    ax.set_xlabel("Sales")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    st.subheader("Best Performing Model")

    st.success(
        f"{best_model['Model']} | "
        f"R2 Score: {best_model['R2 Score']:.4f}"
    )


# Dataset Overview

elif page == "Dataset Overview":

    st.title("📋 Dataset Overview")

    st.dataframe(df, use_container_width=True)

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

    st.subheader("Duplicate Records")

    st.write(df.duplicated().sum())


# Exploratory Data Analysis

elif page == "Exploratory Data Analysis":

    st.title("📊 Exploratory Data Analysis")

    feature = st.selectbox(
        "Select Advertising Feature",
        ['TV', 'Radio', 'Newspaper']
    )

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Advertising vs Sales")

        fig, ax = plt.subplots()

        ax.scatter(
            df[feature],
            df['Sales'],
            color='royalblue',
            alpha=0.7
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Sales")

        st.pyplot(fig)

    with c2:

        st.subheader("Budget Distribution")

        fig, ax = plt.subplots()

        ax.hist(
            df[feature],
            bins=20,
            color='orange',
            edgecolor='black'
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Frequency")

        st.pyplot(fig)

    st.subheader("Outlier Analysis")

    fig, ax = plt.subplots()

    ax.boxplot(
        [df['TV'], df['Radio'], df['Newspaper']]
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['TV', 'Radio', 'Newspaper'])

    st.pyplot(fig)


# Correlation Analysis

elif page == "Correlation Analysis":

    st.title("🔗 Correlation Analysis")

    corr = df[['TV', 'Radio', 'Newspaper', 'Sales']].corr()

    st.dataframe(corr)

    fig, ax = plt.subplots()

    heatmap = ax.imshow(
        corr,
        cmap='coolwarm',
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))

    ax.set_xticklabels(corr.columns)
    ax.set_yticklabels(corr.columns)

    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):

            ax.text(
                j, i,
                f"{corr.iloc[i, j]:.2f}",
                ha='center',
                va='center'
            )

    fig.colorbar(heatmap)

    st.pyplot(fig)

    st.subheader("Advertising Correlation with Sales")

    st.bar_chart(
        corr['Sales'].drop('Sales')
    )


# Machine Learning Models

elif page == "Machine Learning Models":

    st.title("🤖 Machine Learning Models")

    selected = st.selectbox(
        "Select Model",
        [
            "Simple Linear Regression",
            "Multiple Linear Regression",
            "Support Vector Regression"
        ]
    )

    if selected == "Simple Linear Regression":

        pred = y_pred_slr
        score = score_slr

        st.write("Input Feature: TV")

    elif selected == "Multiple Linear Regression":

        pred = y_pred_mlr
        score = score_mlr

        st.write("Input Features: TV, Radio, Newspaper")

    else:

        pred = y_pred_svr
        score = score_svr

        st.write("Input Features: TV, Radio, Newspaper")
        st.write("Kernel: RBF")

    st.metric("R2 Score", f"{score:.4f}")

    result = pd.DataFrame({
        'Actual Sales': y_test,
        'Predicted Sales': pred
    })

    st.dataframe(result)

    st.subheader("Actual vs Predicted Sales")

    fig, ax = plt.subplots()

    ax.scatter(
        y_test,
        pred,
        color='green'
    )

    low = min(y_test.min(), pred.min())
    high = max(y_test.max(), pred.max())

    ax.plot(
        [low, high],
        [low, high],
        'r--'
    )

    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")

    st.pyplot(fig)


# Model Comparison

elif page == "Model Comparison":

    st.title("🏆 Model Performance Comparison")

    st.dataframe(comparison)

    fig, ax = plt.subplots()

    bars = ax.bar(
        comparison['Model'],
        comparison['R2 Score'],
        color=['royalblue', 'green', 'orange']
    )

    ax.bar_label(bars, fmt='%.4f')

    ax.set_ylabel("R2 Score")
    ax.set_title("ML Models Comparison")

    st.pyplot(fig)

    st.success(
        f"Best Performing Model: {best_model['Model']}"
    )

    results = pd.DataFrame({
        'Actual': y_test.to_numpy(),
        'SLR': y_pred_slr,
        'MLR': y_pred_mlr,
        'SVR': y_pred_svr
    })

    st.subheader("Combined Predictions")

    st.dataframe(results)

    st.line_chart(results.head(20))

    st.subheader("Combined 3D Visualization")

    fig = plt.figure(figsize=(10, 7))

    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(
        results['SLR'],
        results['MLR'],
        results['SVR'],
        c=results['Actual'],
        cmap='viridis',
        s=60
    )

    ax.set_xlabel("SLR Predictions")
    ax.set_ylabel("MLR Predictions")
    ax.set_zlabel("SVR Predictions")

    st.pyplot(fig)


# Live Sales Prediction

elif page == "Live Sales Prediction":

    st.title("🔮 Live Sales Prediction")

    st.write("Enter your advertising budget.")

    c1, c2, c3 = st.columns(3)

    with c1:

        tv = st.slider(
            "TV Budget",
            float(df['TV'].min()),
            float(df['TV'].max()),
            float(df['TV'].median())
        )

    with c2:

        radio = st.slider(
            "Radio Budget",
            float(df['Radio'].min()),
            float(df['Radio'].max()),
            float(df['Radio'].median())
        )

    with c3:

        newspaper = st.slider(
            "Newspaper Budget",
            float(df['Newspaper'].min()),
            float(df['Newspaper'].max()),
            float(df['Newspaper'].median())
        )

    user_data = pd.DataFrame({
        'TV': [tv],
        'Radio': [radio],
        'Newspaper': [newspaper]
    })

    st.dataframe(user_data)

    if st.button("Predict Sales", type="primary"):

        p1 = slr.predict(user_data[['TV']])[0]
        p2 = mlr.predict(user_data)[0]
        p3 = svr.predict(user_data)[0]

        c1, c2, c3 = st.columns(3)

        c1.metric("SLR Prediction", f"{p1:.2f}")
        c2.metric("MLR Prediction", f"{p2:.2f}")
        c3.metric("SVR Prediction", f"{p3:.2f}")

        prediction = pd.DataFrame({
            'Model': ['SLR', 'MLR', 'SVR'],
            'Predicted Sales': [p1, p2, p3]
        })

        st.dataframe(prediction)

        st.bar_chart(
            prediction.set_index('Model')
        )

        recommended = prediction.loc[
            prediction['Model'] == best_model['Model'],
            'Predicted Sales'
        ].iloc[0]

        st.success(
            f"Estimated Sales using {best_model['Model']}: "
            f"{recommended:.2f}"
        )

        st.caption(
            "Predictions are estimates, not guaranteed sales."
        )


# Business Insights

elif page == "Business Insights":

    st.title("💡 Business and Marketing Insights")

    st.markdown("""
    ### Key Findings

    - TV advertising has a strong positive relationship with sales.
    - Radio advertising also provides useful predictive information.
    - Newspaper advertising has a weaker correlation with sales.
    - Machine learning can support sales forecasting.
    - Businesses can use predictions to support marketing decisions.
    - Correlation does not establish causation.

    ### Machine Learning Models

    - Simple Linear Regression
    - Multiple Linear Regression
    - Support Vector Regression

    ### Conclusion

    This project demonstrates how Python, Data Science
    and Machine Learning can be used to analyze advertising
    expenditure and estimate future sales.
    """)

    st.subheader("Best Performing Model")

    st.success(
        f"{best_model['Model']} | "
        f"R2 Score: {best_model['R2 Score']:.4f}"
    )


# Footer

st.divider()

st.caption(
    "CodeAlpha | Sales Prediction Project | "
    "Developed by Sourabh Singh Rajput"
)
    