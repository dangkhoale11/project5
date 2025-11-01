"""
House Price Prediction - Streamlit App
Complete ML pipeline with training and prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import json
from pathlib import Path
import sys

# Import our custom trainer
from model_trainer import HousePriceModelTrainer, ModelPredictor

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
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = []
if 'training_complete' not in st.session_state:
    st.session_state.training_complete = False
if 'predictor' not in st.session_state:
    st.session_state.predictor = None

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/home.png", width=80)
    st.title("🏠 Navigation")
    
    page = st.radio(
        "Select Page",
        ["🏡 Home", "🎯 Train Models", "🔮 Make Predictions", "📊 Model Analysis", "💾 Load Saved Model"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    This app allows you to:
    - Train multiple ML models
    - Compare model performance
    - Make house price predictions
    - Save and load trained models
    """)

# ============================================================================
# HOME PAGE
# ============================================================================
if page == "🏡 Home":
    st.markdown('<div class="main-header">🏠 House Price Prediction System</div>', unsafe_allow_html=True)
    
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
    
    # File upload
    st.markdown('<div class="sub-header">📁 Upload Training Data</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            st.markdown('<div class="success-box">✅ Data loaded successfully!</div>', unsafe_allow_html=True)
            
            # Show data preview
            with st.expander("📊 View Data Preview"):
                st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
                st.dataframe(df.head(10))
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Rows", df.shape[0])
                with col2:
                    st.metric("Total Columns", df.shape[1])
                with col3:
                    st.metric("Missing Values", df.isnull().sum().sum())
            
            # Training configuration
            st.markdown('<div class="sub-header">⚙️ Training Configuration</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Basic Settings")
                test_size = st.slider("Test Set Size (%)", 10, 40, 25) / 100
                random_state = st.number_input("Random State", 0, 100, 42)
                
                st.markdown("#### Outlier Handling")
                outlier_method = st.selectbox(
                    "Outlier Method",
                    ['both', 'winsorize_only', 'hybrid', 'none']
                )
                
                if outlier_method != 'none':
                    skew_threshold = st.slider("Skewness Threshold", 0.5, 2.0, 1.0, 0.1)
            
            with col2:
                st.markdown("#### Feature Engineering")
                use_polynomial = st.checkbox("Use Polynomial Features", value=False)
                
                if use_polynomial:
                    poly_degree = st.slider("Polynomial Degree", 2, 4, 2)
                    top_n_features = st.slider("Top N Features", 5, 20, 10)
                
                st.markdown("#### Optimization")
                n_trials = st.slider("Number of Trials per Model", 5, 50, 20)
            
            # Model selection
            st.markdown('<div class="sub-header">🤖 Select Models to Train</div>', unsafe_allow_html=True)
            
            available_models = ['Ridge', 'Lasso', 'ElasticNet', 'RandomForest', 
                              'GradientBoosting', 'XGBoost', 'LightGBM', 'CatBoost']
            
            col1, col2, col3, col4 = st.columns(4)
            selected_models = []
            
            with col1:
                if st.checkbox("Ridge", value=True):
                    selected_models.append("Ridge")
                if st.checkbox("Lasso", value=True):
                    selected_models.append("Lasso")
            
            with col2:
                if st.checkbox("ElasticNet", value=True):
                    selected_models.append("ElasticNet")
                if st.checkbox("RandomForest", value=True):
                    selected_models.append("RandomForest")
            
            with col3:
                if st.checkbox("GradientBoosting", value=True):
                    selected_models.append("GradientBoosting")
                if st.checkbox("XGBoost"):
                    selected_models.append("XGBoost")
            
            with col4:
                if st.checkbox("LightGBM"):
                    selected_models.append("LightGBM")
                if st.checkbox("CatBoost"):
                    selected_models.append("CatBoost")
            
            st.info(f"📌 **{len(selected_models)} models selected**")
            
            # Training button
            st.markdown("---")
            
            if st.button("🚀 Start Training", type="primary", use_container_width=True):
                if len(selected_models) == 0:
                    st.error("❌ Please select at least one model to train!")
                else:
                    with st.spinner("🔄 Training models... This may take a few minutes..."):
                        # Initialize trainer
                        trainer = HousePriceModelTrainer(random_state=random_state)
                        
                        # Progress tracking
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        # Step 1: Load data
                        status_text.text("📂 Loading data...")
                        trainer.load_data(df)
                        progress_bar.progress(20)
                        
                        # Step 2: Handle outliers
                        if outlier_method != 'none':
                            status_text.text("🔍 Handling outliers...")
                            trainer.handle_outliers(method=outlier_method, skew_threshold=skew_threshold)
                        progress_bar.progress(40)
                        
                        # Step 3: Split data
                        status_text.text("✂️ Splitting data...")
                        trainer.split_data(test_size=test_size)
                        progress_bar.progress(50)
                        
                        # Step 4: Prepare features
                        status_text.text("🔧 Preparing features...")
                        if use_polynomial:
                            trainer.prepare_features(
                                use_polynomial=True,
                                poly_degree=poly_degree,
                                top_n_features=top_n_features
                            )
                        else:
                            trainer.prepare_features(use_polynomial=False)
                        progress_bar.progress(60)
                        
                        # Step 5: Train models
                        status_text.text("🎯 Training models...")
                        trainer.train_models(
                            model_names=selected_models,
                            n_trials=n_trials,
                            show_progress=False
                        )
                        progress_bar.progress(100)
                        status_text.text("✅ Training complete!")
                        
                        # Store in session state
                        st.session_state.trainer = trainer
                        st.session_state.trained_models = selected_models
                        st.session_state.training_complete = True
                        
                        st.success("🎉 Training completed successfully!")
                        st.balloons()
                        
                        # Show results
                        st.markdown('<div class="sub-header">📊 Training Results</div>', unsafe_allow_html=True)
                        results_df = trainer.get_results_summary()
                        
                        # Display results table
                        st.dataframe(
                            results_df.style.highlight_max(subset=['Train_R2', 'Test_R2'], color='lightgreen')
                                          .highlight_min(subset=['Test_RMSE', 'Test_MAE'], color='lightgreen'),
                            use_container_width=True
                        )
                        
                        # Best model
                        best_name, _, best_results = trainer.get_best_model()
                        st.markdown(f'<div class="success-box">🏆 <b>Best Model:</b> {best_name} (R² = {best_results["test_r2"]:.4f})</div>', unsafe_allow_html=True)
                        
                        # Save models option
                        if st.button("💾 Save All Models", type="secondary"):
                            saved_paths = trainer.save_all_models()
                            st.success(f"✅ Models saved successfully in 'saved_models' directory!")
                            with st.expander("📁 View saved files"):
                                st.json(saved_paths)
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)

# ============================================================================
# MAKE PREDICTIONS PAGE
# ============================================================================
elif page == "🔮 Make Predictions":
    st.markdown('<div class="main-header">🔮 Make Predictions</div>', unsafe_allow_html=True)
    
    if not st.session_state.training_complete and st.session_state.predictor is None:
        st.markdown('<div class="warning-box">⚠️ No trained models available. Please train models first or load a saved model.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sub-header">📝 Input Data for Prediction</div>', unsafe_allow_html=True)
        
        input_method = st.radio(
            "Choose input method:",
            ["Upload CSV File", "Manual Input (Single Prediction)"]
        )
        
        if input_method == "Upload CSV File":
            uploaded_pred_file = st.file_uploader("Upload CSV file with house features", type=['csv'])
            
            if uploaded_pred_file is not None:
                try:
                    pred_df = pd.read_csv(uploaded_pred_file)
                    
                    st.success(f"✅ File uploaded: {pred_df.shape[0]} houses to predict")
                    
                    with st.expander("📊 View data"):
                        st.dataframe(pred_df.head())
                    
                    # Select model
                    if st.session_state.trainer is not None:
                        available_models = list(st.session_state.trainer.models.keys())
                        selected_model = st.selectbox("Select model for prediction:", available_models)
                        
                        if st.button("🔮 Predict Prices", type="primary"):
                            with st.spinner("Making predictions..."):
                                predictions = st.session_state.trainer.predict(pred_df, selected_model)
                                
                                # Add predictions to dataframe
                                result_df = pred_df.copy()
                                result_df['Predicted_Price'] = predictions
                                
                                st.success("✅ Predictions completed!")
                                
                                # Show results
                                st.markdown('<div class="sub-header">📊 Prediction Results</div>', unsafe_allow_html=True)
                                
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Average Price", f"${predictions.mean():,.2f}")
                                with col2:
                                    st.metric("Min Price", f"${predictions.min():,.2f}")
                                with col3:
                                    st.metric("Max Price", f"${predictions.max():,.2f}")
                                
                                # Show results table
                                st.dataframe(result_df, use_container_width=True)
                                
                                # Download button
                                csv = result_df.to_csv(index=False)
                                st.download_button(
                                    label="📥 Download Predictions (CSV)",
                                    data=csv,
                                    file_name="house_price_predictions.csv",
                                    mime="text/csv"
                                )
                                
                                # Visualization
                                fig = px.histogram(
                                    predictions,
                                    nbins=30,
                                    title="Distribution of Predicted Prices",
                                    labels={'value': 'Price', 'count': 'Frequency'}
                                )
                                st.plotly_chart(fig, use_container_width=True)
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        else:  # Manual Input
            st.info("🏗️ Manual input feature coming soon! For now, please use CSV upload.")

# ============================================================================
# MODEL ANALYSIS PAGE
# ============================================================================
elif page == "📊 Model Analysis":
    st.markdown('<div class="main-header">📊 Model Analysis</div>', unsafe_allow_html=True)
    
    if not st.session_state.training_complete:
        st.markdown('<div class="warning-box">⚠️ No training results available. Please train models first.</div>', unsafe_allow_html=True)
    else:
        trainer = st.session_state.trainer
        results_df = trainer.get_results_summary()
        
        # Overview metrics
        st.markdown('<div class="sub-header">📈 Performance Overview</div>', unsafe_allow_html=True)
        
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
        
        # Best parameters
        st.markdown('<div class="sub-header">⚙️ Best Hyperparameters</div>', unsafe_allow_html=True)
        
        selected_model_for_params = st.selectbox(
            "Select model to view parameters:",
            results_df['Model'].tolist()
        )
        
        if selected_model_for_params:
            params = trainer.best_params[selected_model_for_params]
            st.json(params)

# ============================================================================
# LOAD SAVED MODEL PAGE
# ============================================================================
elif page == "💾 Load Saved Model":
    st.markdown('<div class="main-header">💾 Load Saved Model</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-box">📌 Load previously saved models to make predictions without retraining.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_file = st.file_uploader("Upload Model File (.pkl)", type=['pkl'])
    
    with col2:
        preprocessor_file = st.file_uploader("Upload Preprocessor File (.pkl)", type=['pkl'])
    
    config_file = st.file_uploader("Upload Configuration File (.json)", type=['json'])
    
    if model_file and preprocessor_file and config_file:
        if st.button("📂 Load Model", type="primary"):
            try:
                with st.spinner("Loading model..."):
                    # Save uploaded files temporarily
                    import tempfile
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as tmp_model:
                        tmp_model.write(model_file.read())
                        model_path = tmp_model.name
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as tmp_prep:
                        tmp_prep.write(preprocessor_file.read())
                        prep_path = tmp_prep.name
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp_config:
                        tmp_config.write(config_file.read())
                        config_path = tmp_config.name
                    
                    # Load model
                    predictor = ModelPredictor(
                        model_path=model_path,
                        preprocessor_path=prep_path,
                        config_path=config_path
                    )
                    
                    st.session_state.predictor = predictor
                    
                    st.success("✅ Model loaded successfully!")
                    
                    # Show model info
                    with st.expander("📋 Model Information"):
                        st.json(predictor.config)
            
            except Exception as e:
                st.error(f"❌ Error loading model: {str(e)}")
