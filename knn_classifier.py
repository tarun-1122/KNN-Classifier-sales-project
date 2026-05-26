
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

def run_knn_classifier(numeric_df):

    st.header("Step 3️⃣ - Select Target Column")

    target_column = st.selectbox(
        "Select Target Column",
        numeric_df.columns
    )

    feature_columns = [
        col for col in numeric_df.columns
        if col != target_column
    ]

    X = numeric_df[feature_columns]

    median_value = numeric_df[target_column].median()

    y = (
        numeric_df[target_column] > median_value
    ).astype(int)

    st.subheader("Features Used")

    st.write(feature_columns)

    st.subheader("Target Classes")

    st.write(y.value_counts())

    # =====================================
    # TRAIN TEST SPLIT
    # =====================================

    st.header("Step 4️⃣ - Train Test Split")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    st.write("Training Shape:", X_train.shape)
    st.write("Testing Shape:", X_test.shape)

    # =====================================
    # PIPELINE
    # =====================================

    st.header("Step 5️⃣ - Build Pipeline")

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier())
    ])

    st.code(str(pipeline))

    # =====================================
    # HYPERPARAMETER TUNING
    # =====================================

    st.header("Step 6️⃣ - Hyperparameter Tuning")

    param_grid = {
        'knn__n_neighbors': [3, 5, 7, 9],
        'knn__weights': ['uniform', 'distance'],
        'knn__metric': ['euclidean', 'manhattan']
    }

    st.write(param_grid)

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='accuracy'
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    st.success("Best Hyperparameters Found")

    st.write(grid_search.best_params_)

    # =====================================
    # PREDICTIONS
    # =====================================

    st.header("Step 7️⃣ - Predictions")

    predictions = best_model.predict(X_test)

    result_df = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions
    })

    st.dataframe(result_df)

    # =====================================
    # ACCURACY
    # =====================================

    st.header("Step 8️⃣ - Model Evaluation")

    accuracy = accuracy_score(y_test, predictions)

    st.metric("Accuracy Score", f"{accuracy:.3f}")

    # =====================================
    # CONFUSION MATRIX
    # =====================================

    st.subheader("📌 Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale='Blues',
        title='Confusion Matrix'
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    # =====================================
    # CLASSIFICATION REPORT
    # =====================================

    st.subheader("📌 Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)

    # =====================================
    # ACTUAL VS PREDICTED
    # =====================================

    st.subheader("📌 Actual vs Predicted Visualization")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=list(range(len(y_test))),
            y=y_test,
            mode='lines+markers',
            name='Actual'
        )
    )

    fig.add_trace(
        go.Scatter(
            x=list(range(len(predictions))),
            y=predictions,
            mode='lines+markers',
            name='Predicted'
        )
    )

    fig.update_layout(
        title='Actual vs Predicted Values',
        xaxis_title='Sample Index',
        yaxis_title='Class',
        template='plotly_dark'
    )

    st.plotly_chart(fig, use_container_width=True)
