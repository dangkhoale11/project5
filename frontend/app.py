import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# API URL
API_URL = "http://127.0.0.1:8000"

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        color: #155724;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #28a745;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #17a2b8;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3cd;
        color: #856404;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #ffc107;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'training_results' not in st.session_state:
    st.session_state.training_results = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = []

def get_backend_status():
    try:
        response = requests.get(f"{API_URL}/status")
        if response.status_code == 200:
            return response.json()
        return {"status": "error"}
    except requests.ConnectionError:
        return {"status": "backend_down"}

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/home.png", width=80)
    st.title("🏠 Navigation")

    page = st.radio(
        "Select Page",
        ["🏡 Home", "🎯 Train Models", "🔮 Make Predictions", "📊 Model Analysis"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    backend_status = get_backend_status()
    if backend_status['status'] == 'trained':
        st.success(f"Backend Status: Ready ({len(backend_status['models'])} models trained)")
    elif backend_status['status'] == 'not_trained':
        st.warning("Backend Status: Ready (No models trained)")
    else:
        st.error("Backend Status: Not connected")

# ============================================================================
# HOME PAGE
# ============================================================================
if page == "🏡 Home":
    st.markdown('<div class="main-header">🏠 House Price Prediction System</div>', unsafe_allow_html=True)
    # ... (rest of the home page is the same)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### 🎯 Train")
        st.write("Train multiple ML models with automatic hyperparameter tuning")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### 🔮 Predict")
        st.write("Make accurate house price predictions using trained models")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Analyze")
        st.write("Compare model performance and visualize results")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    st.markdown('<div class="sub-header">🚀 Quick Start Guide</div>', unsafe_allow_html=True)

    st.markdown("""
    ### Step 1: Train Models
    1. Go to **🎯 Train Models** page
    2. Upload your training data (CSV file)
    3. Configure training parameters
    4. Select models to train
    5. Click "Start Training"

    ### Step 2: Make Predictions
    1. Go to **🔮 Make Predictions** page
    2. Upload new data or use saved models
    3. Get instant price predictions

    ### Step 3: Analyze Results
    1. Go to **📊 Model Analysis** page
    2. Compare model performance
    3. View detailed metrics and visualizations
    """)

    st.markdown('<div class="info-box">💡 <b>Tip:</b> Start by training models with your data, then use them for predictions!</div>', unsafe_allow_html=True)

# ============================================================================
# TRAIN MODELS PAGE
# ============================================================================
elif page == "🎯 Train Models":
    st.markdown('<div class="main-header">🎯 Train Models</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.markdown('<div class="success-box">✅ Data loaded successfully!</div>', unsafe_allow_html=True)
        with st.expander("📊 View Data Preview"):
            st.dataframe(df.head(10))

        st.markdown('<div class="sub-header">⚙️ Training Configuration</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Set Size (%)", 10, 40, 25) / 100
            random_state = st.number_input("Random State", 0, 100, 42)
            outlier_method = st.selectbox("Outlier Method", ['both', 'winsorize_only', 'hybrid', 'none'])
            if outlier_method != 'none':
                skew_threshold = st.slider("Skewness Threshold", 0.5, 2.0, 1.0, 0.1)

        with col2:
            use_polynomial = st.checkbox("Use Polynomial Features", value=False)
            if use_polynomial:
                poly_degree = st.slider("Polynomial Degree", 2, 4, 2)
                top_n_features = st.slider("Top N Features", 5, 20, 10)
            n_trials = st.slider("Number of Trials per Model", 5, 50, 20)

        st.markdown('<div class="sub-header">🤖 Select Models to Train</div>', unsafe_allow_html=True)
        available_models = ['Ridge', 'Lasso', 'ElasticNet', 'RandomForest', 'GradientBoosting', 'XGBoost', 'LightGBM', 'CatBoost']
        selected_models = st.multiselect("Select models", available_models, default=['Ridge', 'RandomForest'])

        if st.button("🚀 Start Training", type="primary", use_container_width=True):
            if not selected_models:
                st.error("❌ Please select at least one model to train!")
            else:
                with st.spinner("🔄 Sending data to backend for training..."):
                    files = {'file': (uploaded_file.name, uploaded_file.getvalue(), 'text/csv')}
                    data = {
                        "test_size": test_size,
                        "random_state": random_state,
                        "outlier_method": outlier_method,
                        "skew_threshold": skew_threshold if outlier_method != 'none' else 1.0,
                        "use_polynomial": use_polynomial,
                        "poly_degree": poly_degree if use_polynomial else 2,
                        "top_n_features": top_n_features if use_polynomial else 10,
                        "n_trials": n_trials,
                        "selected_models": ",".join(selected_models),
                    }
                    response = requests.post(f"{API_URL}/upload-and-train", files=files, data=data)

                    if response.status_code == 200:
                        st.success("🎉 Training completed successfully!")
                        st.balloons()
                        st.session_state.training_results = response.json()['results']
                        st.session_state.trained_models = selected_models
                    else:
                        st.error(f"❌ Error during training: {response.text}")

# ============================================================================
# MAKE PREDICTIONS PAGE
# ============================================================================
elif page == "🔮 Make Predictions":
    st.markdown('<div class="main-header">🔮 Make Predictions</div>', unsafe_allow_html=True)

    status = get_backend_status()
    if status['status'] != 'trained':
        st.warning("⚠️ No trained models available on the backend. Please train models first.")
    else:
        available_models = status['models']

        # Prediction method tabs
        pred_method = st.radio(
            "Select Prediction Method",
            ["📁 Batch Prediction (CSV)", "✍️ Manual Prediction"],
            horizontal=True,
            label_visibility='collapsed'
        )

        st.markdown("---")

        if pred_method == "📁 Batch Prediction (CSV)":
            st.markdown('<div class="sub-header">📝 Upload Data for Batch Prediction</div>', unsafe_allow_html=True)
            uploaded_pred_file = st.file_uploader("Upload CSV file with house features", type=['csv'])

            if uploaded_pred_file:
                pred_df = pd.read_csv(uploaded_pred_file)
                st.success(f"✅ File uploaded: {pred_df.shape[0]} houses to predict")
                with st.expander("📊 View data"):
                    st.dataframe(pred_df.head())

                selected_model_batch = st.selectbox("Select model for prediction:", available_models)

                if st.button("🔮 Predict Prices (Batch)", type="primary"):
                    # Batch prediction logic...
                    with st.spinner("Making batch predictions..."):
                        files = {'file': (uploaded_pred_file.name, uploaded_pred_file.getvalue(), 'text/csv')}
                        data = {"model_name": selected_model_batch}
                        response = requests.post(f"{API_URL}/predict", files=files, data=data)

                        if response.status_code == 200:
                            predictions_data = response.json()
                            result_df = pd.DataFrame(predictions_data)
                            st.success("✅ Batch predictions completed!")
                            st.markdown('<div class="sub-header">📊 Prediction Results</div>', unsafe_allow_html=True)
                            st.dataframe(result_df, use_container_width=True)
                            csv = result_df.to_csv(index=False).encode('utf-8')
                            st.download_button("📥 Download Predictions (CSV)", csv, "predictions.csv", "text/csv")
                        else:
                            st.error(f"❌ Error during prediction: {response.text}")

        elif pred_method == "✍️ Manual Prediction":
            st.markdown('<div class="sub-header">📝 Input Features for Manual Prediction</div>', unsafe_allow_html=True)

            # Get preprocessed sample from backend
            try:
                response = requests.get(f"{API_URL}/preprocessed-sample")
                if response.status_code == 200:
                    data = response.json()
                    sample = data['sample']
                    num_cols = data['numeric_columns']
                    cat_cols = data['categorical_columns']

                    st.info("💡 Fill in the features below to get a single house price prediction. Default values are from a sample record.")

                    # Create form for manual input
                    with st.form("manual_prediction_form"):
                        features = {}

                        # Display inputs in two columns
                        col1, col2 = st.columns(2)

                        all_cols = num_cols + cat_cols

                        for i, col in enumerate(sorted(all_cols)):
                            target_col = col1 if i % 2 == 0 else col2
                            with target_col:
                                if col in num_cols:
                                    # Use number_input for numerical features
                                    default_val = float(sample.get(col, 0))
                                    features[col] = st.number_input(
                                        label=col,
                                        value=default_val,
                                        step=1.0 if default_val > 10 else 0.1
                                    )
                                else:
                                    # Use text_input for categorical features
                                    features[col] = st.text_input(
                                        label=col,
                                        value=str(sample.get(col, ''))
                                    )

                        selected_model_manual = st.selectbox("Select model for prediction:", available_models, key="manual_model_select")

                        submitted = st.form_submit_button("🔮 Predict Price (Manual)", type="primary")

                        if submitted:
                            # Manual prediction logic...
                            with st.spinner("Making manual prediction..."):
                                data_payload = {
                                    "features": features,
                                }
                                headers = {
                                    "Content-Type": "application/json"
                                }
                                params = {
                                    "model_name": selected_model_manual
                                }

                                response = requests.post(f"{API_URL}/predict-manual", json=data_payload, params=params)

                                if response.status_code == 200:
                                    prediction = response.json()
                                    predicted_price = prediction['predicted_price']
                                    st.success(f"**Predicted House Price:** `${predicted_price:,.2f}`")
                                else:
                                    st.error(f"❌ Error during prediction: {response.text}")

                else:
                    st.error("Failed to fetch preprocessed sample from the backend.")
            except requests.ConnectionError:
                st.error("Could not connect to the backend.")

# ============================================================================
# MODEL ANALYSIS PAGE
# ============================================================================
elif page == "📊 Model Analysis":
    st.markdown('<div class="main-header">📊 Model Analysis</div>', unsafe_allow_html=True)

    if st.session_state.training_results is None:
        st.warning("⚠️ No training results available. Please train models first.")
    else:
        results_df = pd.DataFrame(st.session_state.training_results)

        st.markdown('<div class="sub-header">📈 Performance Overview</div>', unsafe_allow_html=True)
        # ... (rest of the analysis page is the same)
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            best_r2 = results_df['Test_R2'].max()
            st.metric("Best R² Score", f"{best_r2:.4f}")

        with col2:
            best_rmse = results_df['Test_RMSE'].min()
            st.metric("Best RMSE", f"${best_rmse:,.2f}")

        with col3:
            best_mae = results_df['Test_MAE'].min()
            st.metric("Best MAE", f"${best_mae:,.2f}")

        with col4:
            avg_r2 = results_df['Test_R2'].mean()
            st.metric("Average R²", f"{avg_r2:.4f}")

        # Results table
        st.markdown('<div class="sub-header">📋 Detailed Results</div>', unsafe_allow_html=True)
        st.dataframe(
            results_df.style.highlight_max(subset=['Train_R2', 'Test_R2'], color='lightgreen')
                          .highlight_min(subset=['Test_RMSE', 'Test_MAE'], color='lightgreen'),
            use_container_width=True
        )

        # Visualizations
        st.markdown('<div class="sub-header">📊 Performance Visualizations</div>', unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["📊 R² Comparison", "📉 Error Metrics", "🎯 Train vs Test"])

        with tab1:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Test R²',
                x=results_df['Model'],
                y=results_df['Test_R2'],
                marker_color='lightblue'
            ))
            fig.update_layout(
                title="Model R² Score Comparison",
                xaxis_title="Model",
                yaxis_title="R² Score",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("RMSE Comparison", "MAE Comparison")
            )

            fig.add_trace(
                go.Bar(x=results_df['Model'], y=results_df['Test_RMSE'], name='RMSE'),
                row=1, col=1
            )
            fig.add_trace(
                go.Bar(x=results_df['Model'], y=results_df['Test_MAE'], name='MAE'),
                row=1, col=2
            )

            fig.update_layout(height=500, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=results_df['Model'],
                y=results_df['Train_R2'],
                mode='lines+markers',
                name='Train R²',
                line=dict(color='blue', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=results_df['Model'],
                y=results_df['Test_R2'],
                mode='lines+markers',
                name='Test R²',
                line=dict(color='red', width=2)
            ))
            fig.update_layout(
                title="Train vs Test R² Score",
                xaxis_title="Model",
                yaxis_title="R² Score",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
