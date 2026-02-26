import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
import io
import base64
import matplotlib.pyplot as plt

def preprocess_data(df, target_column=None, problem_type='Classification'):
    """Handles missing values, encoding, and scaling."""
    # 1. Handle Missing Values
    # Fill numerical with mean, categorical with mode
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
        else:
            df[col] = df[col].fillna(df[col].mean())
            
    # 2. Encode Categorical Variables
    le = LabelEncoder()
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))
        
    if problem_type == 'Clustering':
        # Just scale all data
        scaler = StandardScaler()
        X = scaler.fit_transform(df)
        return X, None, None, None, df.columns.tolist()
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
        
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Scaling (for non-tree models)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()

def train_model(X_train, y_train, X_test, y_test, model_name, problem_type):
    """Trains selected model and returns performance metrics."""
    models = {
        # Classification
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(),
        'Random Forest': RandomForestClassifier(n_estimators=100),
        # Regression
        'Linear Regression': LinearRegression(),
        'Decision Tree Regressor': DecisionTreeRegressor(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100),
        # Clustering
        'KMeans': KMeans(n_clusters=3, n_init=10)
    }
    
    model = models.get(model_name)
    if not model:
        raise ValueError(f"Model '{model_name}' not supported.")
        
    if problem_type == 'Clustering':
        model.fit(X_train) # X_train is the whole scaled dataset in clustering mode
        inertia = model.inertia_
        return model, {"inertia": f"{inertia:.2f}"}
        
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = {}
    if problem_type == 'Classification':
        acc = accuracy_score(y_test, y_pred)
        metrics = {"accuracy": f"{acc:.2f}"}
    elif problem_type == 'Regression':
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        metrics = {"mse": f"{mse:.2f}", "r2": f"{r2:.2f}"}
        
    return model, metrics

def get_feature_importance(model, feature_names):
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            if len(importances) != len(feature_names):
                # Handle cases where feature names don't match (e.g. if some were dropped)
                return None
                
            importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
            importance_df = importance_df.sort_values(by='importance', ascending=False)
            
            plt.figure(figsize=(10, 6))
            top_n = min(10, len(importance_df))
            plt.barh(importance_df['feature'][:top_n], importance_df['importance'][:top_n])
            plt.xlabel("Importance")
            plt.title("Top Feature Importances")
            plt.gca().invert_yaxis()
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            img_str = base64.b64encode(buf.read()).decode('utf-8')
            plt.close()
            return img_str
    except Exception as e:
        print(f"Error extracting feature importance: {e}")
        return None
    return None
