# -*- coding: utf-8 -*-
"""
Model Trainer Class for House Price Prediction
Handles complete training pipeline and model persistence
"""

import numpy as np
import pandas as pd
import pickle
import json
from datetime import datetime
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from category_encoders import TargetEncoder
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import optuna
import warnings
warnings.filterwarnings('ignore')


class OutlierHandler:
    """Handles outlier detection and removal"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state

    def detect_heavy_skew(self, df, numeric_cols, threshold=1.0):
        """Detect columns with high skewness"""
        valid_cols = [col for col in numeric_cols if col in df.columns]
        if not valid_cols:
            return [], {}

        skewed = df[valid_cols].skew().abs().sort_values(ascending=False)
        heavy_skew = skewed[skewed > threshold].index.tolist()
        return heavy_skew, skewed[skewed > threshold].to_dict()

    def winsorize_columns(self, df, columns, lower_pct=0.01, upper_pct=0.99):
        """Apply winsorization to specified columns"""
        df_wins = df.copy()
        for col in columns:
            if col not in df_wins.columns:
                continue
            arr = df_wins[col].astype(float)
            low_val, high_val = arr.quantile(lower_pct), arr.quantile(upper_pct)
            df_wins[col] = arr.clip(lower=low_val, upper=high_val)
        return df_wins

    def hybrid_outlier_detection(self, df, numeric_cols, contamination='auto'):
        """Detect outliers using hybrid method"""
        valid_cols = [col for col in numeric_cols if col in df.columns]
        if not valid_cols or len(df) < 100:
            return np.ones(len(df), dtype=bool), {}

        X = df[valid_cols].copy()

        if contamination == 'auto':
            iqr_outliers = []
            for col in valid_cols:
                Q1, Q3 = df[col].quantile([0.25, 0.75])
                IQR = Q3 - Q1
                iqr_outliers.append(((df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)).sum())
            contamination = min(0.05, max(0.01, np.mean(iqr_outliers) / len(df)))

        Xf = SimpleImputer(strategy='median').fit_transform(X)
        iso = IsolationForest(contamination=contamination, random_state=self.random_state, n_estimators=100)
        iso_mask = iso.fit_predict(Xf) == -1

        try:
            Xs = StandardScaler().fit_transform(Xf)
            pca = PCA(n_components=0.90, random_state=self.random_state)
            pcs = pca.fit_transform(Xs)
            cov = np.cov(pcs, rowvar=False)
            inv_cov = np.linalg.pinv(cov)
            mean_vec = pcs.mean(axis=0)
            dists = np.sqrt(np.sum((pcs - mean_vec) @ inv_cov * (pcs - mean_vec), axis=1))
            mahal_mask = dists > np.percentile(dists, 100*(1-contamination))
        except:
            mahal_mask = np.zeros(len(X), dtype=bool)

        outlier_mask = iso_mask & mahal_mask
        keep_mask = ~outlier_mask
        return keep_mask, {'consensus_outliers': outlier_mask.sum(), 'contamination': contamination}

    def process_outliers(self, df, numeric_cols, method='both', skew_threshold=1.0,
                        contamination='auto', action='remove'):
        """Main outlier processing pipeline"""
        df_clean = df.copy()

        if method in ['winsorize_only', 'both']:
            heavy_skew_cols, _ = self.detect_heavy_skew(df_clean, numeric_cols, skew_threshold)
            if heavy_skew_cols:
                df_clean = self.winsorize_columns(df_clean, heavy_skew_cols)

        if method in ['hybrid', 'both']:
            keep_mask, details = self.hybrid_outlier_detection(df_clean, numeric_cols, contamination)
            if action == 'remove':
                df_clean = df_clean[keep_mask].reset_index(drop=True)

        return df_clean


class HousePriceModelTrainer:
    """
    Complete training pipeline for house price prediction models
    Handles data preprocessing, model training, and persistence
    """
    
    def __init__(self, random_state=42):
        """
        Initialize ModelTrainer
        
        Parameters:
        -----------
        random_state : int
            Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.training_results = {}
        self.preprocessors = {}
        self.feature_names = None
        self.target_name = 'SalePrice'
        self.use_polynomial = False
        self.training_history = []
        self.X_train_preprocessed_df = None
        
    def load_data(self, filepath_or_df, drop_columns=None):
        """
        Load and prepare initial dataset
        
        Parameters:
        -----------
        filepath_or_df : str or DataFrame
            Path to CSV file or DataFrame
        drop_columns : list or None
            Columns to drop
        
        Returns:
        --------
        self
        """
        if isinstance(filepath_or_df, str):
            self.raw_data = pd.read_csv(filepath_or_df)
        else:
            self.raw_data = filepath_or_df.copy()
        
        if drop_columns is None:
            drop_columns = ["Id", "Alley", "PoolQC", "Fence", "MiscFeature"]
        
        # Drop columns if they exist
        drop_columns = [col for col in drop_columns if col in self.raw_data.columns]
        self.raw_data = self.raw_data.drop(drop_columns, axis=1)
        
        print(f"✓ Data loaded: {self.raw_data.shape}")
        return self
    
    def handle_outliers(self, method='both', skew_threshold=1.0, contamination='auto'):
        """
        Handle outliers in the dataset
        
        Parameters:
        -----------
        method : str
            Outlier handling method ('both', 'winsorize_only', 'hybrid')
        skew_threshold : float
            Threshold for skewness detection
        contamination : str or float
            Contamination parameter for outlier detection
        
        Returns:
        --------
        self
        """
        print(f"\n{'='*60}")
        print("OUTLIER PROCESSING")
        print(f"{'='*60}")
        print(f"Original shape: {self.raw_data.shape}")
        
        num_cols = [col for col in self.raw_data.columns 
                   if self.raw_data[col].dtype in ["float64", "int64"]]
        
        handler = OutlierHandler(random_state=self.random_state)
        self.clean_data = handler.process_outliers(
            self.raw_data,
            num_cols,
            method=method,
            skew_threshold=skew_threshold,
            contamination=contamination,
            action='remove'
        )
        
        print(f"Final shape: {self.clean_data.shape}")
        print(f"Removed: {len(self.raw_data) - len(self.clean_data)} rows")
        print(f"{'='*60}")
        
        return self
    
    def split_data(self, test_size=0.25):
        """
        Split data into train and test sets
        
        Parameters:
        -----------
        test_size : float
            Proportion of test set
        
        Returns:
        --------
        self
        """
        self.train_df, self.test_df = train_test_split(
            self.clean_data,
            test_size=test_size,
            random_state=self.random_state
        )
        
        print(f"\n✓ Data split: Train={len(self.train_df)}, Test={len(self.test_df)}")
        return self
    
    def prepare_features(self, use_polynomial=False, poly_degree=2, top_n_features=10):
        """
        Prepare features for modeling
        
        Parameters:
        -----------
        use_polynomial : bool
            Whether to use polynomial features
        poly_degree : int
            Degree of polynomial features
        top_n_features : int
            Number of top features for polynomial transformation
        
        Returns:
        --------
        self
        """
        self.use_polynomial = use_polynomial
        
        # Extract target
        self.y_train = self.train_df[self.target_name].values
        self.y_test = self.test_df[self.target_name].values
        x_train = self.train_df.drop([self.target_name], axis=1)
        x_test = self.test_df.drop([self.target_name], axis=1)
        
        # Identify column types
        self.num_cols = [col for col in x_train.columns 
                        if x_train[col].dtype in ["float64", "int64"]]
        self.cat_cols = [col for col in x_train.columns 
                        if x_train[col].dtype not in ["float64", "int64"]]
        
        # Fill missing categorical values
        x_train[self.cat_cols] = x_train[self.cat_cols].fillna("none")
        x_test[self.cat_cols] = x_test[self.cat_cols].fillna("none")
        
        # Target encoding
        self.preprocessors['target_encoder'] = TargetEncoder(
            cols=self.cat_cols,
            smoothing=1.0,
            min_samples_leaf=1,
            handle_unknown='value',
            handle_missing='value'
        )
        X_train_encoded = self.preprocessors['target_encoder'].fit_transform(x_train, self.y_train)
        X_test_encoded = self.preprocessors['target_encoder'].transform(x_test)
        
        # Impute numerical values
        self.preprocessors['imputer'] = SimpleImputer()
        X_train_encoded[self.num_cols] = self.preprocessors['imputer'].fit_transform(x_train[self.num_cols])
        X_test_encoded[self.num_cols] = self.preprocessors['imputer'].transform(x_test[self.num_cols])
        
        # Apply polynomial features if requested
        if use_polynomial:
            print(f"\n{'='*60}")
            print(f"APPLYING POLYNOMIAL FEATURES (degree={poly_degree})")
            print(f"{'='*60}")
            
            # Select top correlated features
            correlations = x_train[self.num_cols].corrwith(
                pd.Series(self.y_train, index=x_train.index)
            ).abs()
            top_features = correlations.nlargest(top_n_features).index.tolist()
            self.poly_features = top_features
            
            print(f"Top {top_n_features} features for polynomial:")
            print(top_features)
            
            # Apply polynomial transformation
            self.preprocessors['poly'] = PolynomialFeatures(degree=poly_degree, include_bias=False)
            X_train_poly = self.preprocessors['poly'].fit_transform(x_train[top_features])
            X_test_poly = self.preprocessors['poly'].transform(x_test[top_features])
            
            # Combine with categorical features
            X_train_cat = X_train_encoded[self.cat_cols].values
            X_test_cat = X_test_encoded[self.cat_cols].values
            
            X_train_final = np.hstack([X_train_poly, X_train_cat])
            X_test_final = np.hstack([X_test_poly, X_test_cat])
            
            print(f"Shape after polynomial: {X_train_final.shape}")
        else:
            X_train_final = X_train_encoded.values
            X_test_final = X_test_encoded.values
        
        # Scale features
        self.preprocessors['scaler'] = StandardScaler()
        self.X_train = self.preprocessors['scaler'].fit_transform(X_train_final)
        self.X_test = self.preprocessors['scaler'].transform(X_test_final)

        # Store a sample of preprocessed data
        self.X_train_preprocessed_df = X_train_encoded.copy()
        
        print(f"\n✓ Features prepared: {self.X_train.shape}")
        return self

    def get_preprocessed_sample(self):
        """Returns a single sample of the preprocessed data"""
        if self.X_train_preprocessed_df is None:
            return None

        sample = self.X_train_preprocessed_df.iloc[0].to_dict()

        # JSON does not support NumPy data types.
        for key, value in sample.items():
            if hasattr(value, 'item'):
                sample[key] = value.item()

        return {
            "sample": sample,
            "numeric_columns": self.num_cols,
            "categorical_columns": self.cat_cols
        }
    
    def get_model_configs(self):
        """Get model configurations for Optuna optimization"""
        return {
            'Ridge': {
                'model_class': Ridge,
                'params': lambda trial: {
                    'alpha': trial.suggest_float('alpha', 1e-3, 10.0, log=True)
                }
            },
            'Lasso': {
                'model_class': Lasso,
                'params': lambda trial: {
                    'alpha': trial.suggest_float('alpha', 1e-3, 10.0, log=True)
                }
            },
            'ElasticNet': {
                'model_class': ElasticNet,
                'params': lambda trial: {
                    'alpha': trial.suggest_float('alpha', 1e-3, 10.0, log=True),
                    'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0)
                }
            },
            'RandomForest': {
                'model_class': RandomForestRegressor,
                'params': lambda trial: {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 600),
                    'max_depth': trial.suggest_int('max_depth', 3, 30),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
                    'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 1.0]),
                    'random_state': 42,
                    'n_jobs': -1
                }
            },
            'GradientBoosting': {
                'model_class': GradientBoostingRegressor,
                'params': lambda trial: {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'max_depth': trial.suggest_int('max_depth', 2, 8),
                    'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                    'random_state': 42
                }
            },
            'XGBoost': {
                'model_class': XGBRegressor,
                'params': lambda trial: {
                    'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
                    'max_depth': trial.suggest_int('max_depth', 3, 12),
                    'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
                    'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
                    'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
                    'random_state': 42,
                    'n_jobs': -1,
                    'tree_method': "hist"
                }
            },
            'LightGBM': {
                'model_class': LGBMRegressor,
                'params': lambda trial: {
                    'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
                    'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.2, log=True),
                    'num_leaves': trial.suggest_int('num_leaves', 15, 127),
                    'max_depth': trial.suggest_int('max_depth', -1, 10),
                    'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
                    'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
                    'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
                    'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
                    'random_state': 42,
                    'n_jobs': -1,
                    'verbose': -1
                }
            },
            'CatBoost': {
                'model_class': CatBoostRegressor,
                'params': lambda trial: {
                    'iterations': trial.suggest_int('iterations', 300, 1000),
                    'depth': trial.suggest_int('depth', 4, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
                    'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10, log=True),
                    'random_seed': 42,
                    'verbose': False
                }
            }
        }
    
    def train_models(self, model_names=None, n_trials=30, show_progress=True):
        """
        Train and optimize multiple models
        
        Parameters:
        -----------
        model_names : list or None
            List of model names to train. If None, train all models.
        n_trials : int
            Number of optimization trials per model
        show_progress : bool
            Whether to show progress bar
        
        Returns:
        --------
        self
        """
        model_configs = self.get_model_configs()
        
        if model_names is None:
            model_names = list(model_configs.keys())
        
        print(f"\n{'='*60}")
        print(f"TRAINING {len(model_names)} MODELS")
        print(f"{'='*60}")
        
        for model_name in model_names:
            if model_name not in model_configs:
                print(f"Warning: {model_name} not found. Skipping.")
                continue
            
            print(f"\n[{model_names.index(model_name)+1}/{len(model_names)}] Training {model_name}...")
            
            model_config = model_configs[model_name]
            
            # Define objective function
            def objective(trial):
                params = model_config['params'](trial)
                model = model_config['model_class'](**params)
                model.fit(self.X_train, self.y_train)
                y_pred = model.predict(self.X_test)
                r2 = r2_score(self.y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
                mae = mean_absolute_error(self.y_test, y_pred)
                trial.set_user_attr("rmse", rmse)
                trial.set_user_attr("mae", mae)
                return r2
            
            # Optimize
            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, show_progress_bar=show_progress)
            
            # Train final model with best parameters
            best_params = study.best_params
            best_model = model_config['model_class'](**best_params)
            best_model.fit(self.X_train, self.y_train)
            
            # Evaluate
            y_pred_train = best_model.predict(self.X_train)
            y_pred_test = best_model.predict(self.X_test)
            
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            # Store results
            self.models[model_name] = best_model
            self.best_params[model_name] = best_params
            self.training_results[model_name] = {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'best_params': best_params
            }
            
            print(f"  ✓ R²: {test_r2:.4f} | RMSE: {test_rmse:.2f} | MAE: {test_mae:.2f}")
        
        print(f"\n{'='*60}")
        print(f"✓ ALL MODELS TRAINED")
        print(f"{'='*60}")
        
        return self
    
    def get_results_summary(self):
        """
        Get summary of training results
        
        Returns:
        --------
        DataFrame with results for all models
        """
        results_list = []
        for model_name, results in self.training_results.items():
            results_list.append({
                'Model': model_name,
                'Train_R2': results['train_r2'],
                'Test_R2': results['test_r2'],
                'Test_RMSE': results['test_rmse'],
                'Test_MAE': results['test_mae']
            })
        
        df = pd.DataFrame(results_list)
        df = df.sort_values('Test_R2', ascending=False).reset_index(drop=True)
        return df
    
    def get_best_model(self, metric='Test_R2'):
        """
        Get the best model based on specified metric
        
        Parameters:
        -----------
        metric : str
            Metric to use for comparison ('Test_R2', 'Test_RMSE', 'Test_MAE')
        
        Returns:
        --------
        tuple: (model_name, model, results)
        """
        df = self.get_results_summary()
        
        if metric in ['Test_RMSE', 'Test_MAE']:
            best_idx = df[metric].idxmin()
        else:
            best_idx = df[metric].idxmax()
        
        best_model_name = df.loc[best_idx, 'Model']
        best_model = self.models[best_model_name]
        best_results = self.training_results[best_model_name]
        
        return best_model_name, best_model, best_results
    
    def save_model(self, model_name, save_dir='saved_models'):
        """
        Save a specific model and its artifacts
        
        Parameters:
        -----------
        model_name : str
            Name of the model to save
        save_dir : str
            Directory to save the model
        
        Returns:
        --------
        str: Path to saved model
        """
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = f"{model_name}_{timestamp}.pkl"
        config_filename = f"{model_name}_{timestamp}_config.json"
        
        # Save model
        model_path = save_path / model_filename
        with open(model_path, 'wb') as f:
            pickle.dump(self.models[model_name], f)
        
        # Save configuration
        config = {
            'model_name': model_name,
            'timestamp': timestamp,
            'use_polynomial': self.use_polynomial,
            'poly_features': self.poly_features if self.use_polynomial else None,
            'num_cols': self.num_cols,
            'cat_cols': self.cat_cols,
            'best_params': self.best_params[model_name],
            'results': self.training_results[model_name],
            'random_state': self.random_state
        }
        
        config_path = save_path / config_filename
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4, default=str)
        
        print(f"✓ Model saved: {model_path}")
        print(f"✓ Config saved: {config_path}")
        
        return str(model_path)
    
    def save_all_models(self, save_dir='saved_models'):
        """
        Save all trained models and preprocessors
        
        Parameters:
        -----------
        save_dir : str
            Directory to save models
        
        Returns:
        --------
        dict: Paths to saved models
        """
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        saved_paths = {}
        
        # Save all models
        for model_name in self.models.keys():
            path = self.save_model(model_name, save_dir)
            saved_paths[model_name] = path
        
        # Save preprocessors
        preprocessor_path = save_path / f"preprocessors_{timestamp}.pkl"
        with open(preprocessor_path, 'wb') as f:
            pickle.dump(self.preprocessors, f)
        
        saved_paths['preprocessors'] = str(preprocessor_path)
        
        # Save complete configuration
        complete_config = {
            'timestamp': timestamp,
            'use_polynomial': self.use_polynomial,
            'poly_features': self.poly_features if self.use_polynomial else None,
            'num_cols': self.num_cols,
            'cat_cols': self.cat_cols,
            'models': list(self.models.keys()),
            'best_params': self.best_params,
            'training_results': self.training_results,
            'random_state': self.random_state
        }
        
        config_path = save_path / f"complete_config_{timestamp}.json"
        with open(config_path, 'w') as f:
            json.dump(complete_config, f, indent=4, default=str)
        
        saved_paths['config'] = str(config_path)
        
        print(f"\n{'='*60}")
        print(f"✓ ALL MODELS AND ARTIFACTS SAVED")
        print(f"{'='*60}")
        print(f"Directory: {save_dir}")
        print(f"Preprocessors: {preprocessor_path}")
        print(f"Configuration: {config_path}")
        
        return saved_paths
    
    def predict(self, X_new, model_name=None):
        """
        Make predictions using a trained model
        
        Parameters:
        -----------
        X_new : DataFrame or array
            New data to predict
        model_name : str or None
            Name of model to use. If None, use best model.
        
        Returns:
        --------
        array: Predictions
        """
        if model_name is None:
            model_name, _, _ = self.get_best_model()
            print(f"Using best model: {model_name}")
        
        if isinstance(X_new, pd.DataFrame):
            X_processed = self._preprocess_new_data(X_new)
        else:
            X_processed = X_new
        
        predictions = self.models[model_name].predict(X_processed)
        return predictions
    
    def _preprocess_new_data(self, X_new):
        """Preprocess new data for prediction"""
        # Apply same preprocessing as training data
        X_new = X_new.copy()
        
        # Handle categorical columns
        X_new[self.cat_cols] = X_new[self.cat_cols].fillna("none")
        X_encoded = self.preprocessors['target_encoder'].transform(X_new)
        
        # Impute numerical values
        X_encoded[self.num_cols] = self.preprocessors['imputer'].transform(X_new[self.num_cols])
        
        # Apply polynomial if used during training
        if self.use_polynomial:
            X_poly = self.preprocessors['poly'].transform(X_new[self.poly_features])
            X_cat = X_encoded[self.cat_cols].values
            X_final = np.hstack([X_poly, X_cat])
        else:
            X_final = X_encoded.values
        
        # Scale
        X_scaled = self.preprocessors['scaler'].transform(X_final)
        
        return X_scaled
    
    def get_model_artifacts(self):
        """
        Get all model artifacts for saving/loading
        
        Returns:
        --------
        dict: Dictionary containing all models, preprocessors, and configurations
        """
        return {
            'models': self.models,
            'preprocessors': self.preprocessors,
            'best_params': self.best_params,
            'training_results': self.training_results,
            'use_polynomial': self.use_polynomial,
            'poly_features': self.poly_features if self.use_polynomial else None,
            'num_cols': self.num_cols,
            'cat_cols': self.cat_cols,
            'random_state': self.random_state
        }


class ModelPredictor:
    """
    Class for loading saved models and making predictions
    """
    
    def __init__(self, model_path=None, preprocessor_path=None, config_path=None):
        """
        Initialize predictor
        
        Parameters:
        -----------
        model_path : str
            Path to saved model file
        preprocessor_path : str
            Path to saved preprocessors
        config_path : str
            Path to configuration file
        """
        self.model = None
        self.preprocessors = None
        self.config = None
        
        if model_path:
            self.load_model(model_path)
        if preprocessor_path:
            self.load_preprocessors(preprocessor_path)
        if config_path:
            self.load_config(config_path)
    
    def load_model(self, model_path):
        """Load a saved model"""
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"✓ Model loaded from: {model_path}")
        return self
    
    def load_preprocessors(self, preprocessor_path):
        """Load saved preprocessors"""
        with open(preprocessor_path, 'rb') as f:
            self.preprocessors = pickle.load(f)
        print(f"✓ Preprocessors loaded from: {preprocessor_path}")
        return self
    
    def load_config(self, config_path):
        """Load configuration"""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        print(f"✓ Configuration loaded from: {config_path}")
        return self
    
    def preprocess_data(self, X_new):
        """Preprocess new data"""
        X_new = X_new.copy()
        
        # Handle categorical columns
        cat_cols = self.config['cat_cols']
        num_cols = self.config['num_cols']
        
        X_new[cat_cols] = X_new[cat_cols].fillna("none")
        X_encoded = self.preprocessors['target_encoder'].transform(X_new)
        
        # Impute numerical values
        X_encoded[num_cols] = self.preprocessors['imputer'].transform(X_new[num_cols])
        
        # Apply polynomial if used
        if self.config['use_polynomial']:
            poly_features = self.config['poly_features']
            X_poly = self.preprocessors['poly'].transform(X_new[poly_features])
            X_cat = X_encoded[cat_cols].values
            X_final = np.hstack([X_poly, X_cat])
        else:
            X_final = X_encoded.values
        
        # Scale
        X_scaled = self.preprocessors['scaler'].transform(X_final)
        
        return X_scaled
    
    def predict(self, X_new):
        """Make predictions"""
        if self.model is None:
            raise ValueError("No model loaded. Use load_model() first.")
        
        if isinstance(X_new, pd.DataFrame):
            X_processed = self.preprocess_data(X_new)
        else:
            X_processed = X_new
        
        predictions = self.model.predict(X_processed)
        return predictions


# ============================================================================
# USAGE EXAMPLE
# ============================================================================
if __name__ == "__main__":
    # Initialize trainer
    trainer = HousePriceModelTrainer(random_state=42)
    
    # Complete training pipeline
    trainer.load_data("train-house-prices-advanced-regression-techniques.csv") \
           .handle_outliers(method='both') \
           .split_data(test_size=0.25) \
           .prepare_features(use_polynomial=False) \
           .train_models(model_names=['Ridge', 'RandomForest'], n_trials=10)
    
    # Get results
    results_df = trainer.get_results_summary()
    print("\n", results_df)
    
    # Get best model
    best_name, best_model, best_results = trainer.get_best_model()
    print(f"\nBest model: {best_name}")
    print(f"Results: {best_results}")
    
    # Save all models
    saved_paths = trainer.save_all_models()
    
    # Get model artifacts for direct use
    artifacts = trainer.get_model_artifacts()
