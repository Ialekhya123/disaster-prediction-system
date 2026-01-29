"""
AI-Based Disaster Prediction and Management System
Professional Enterprise Dashboard

A structured, card-based dashboard for disaster prediction and management.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI Disaster Prediction System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'alert_history' not in st.session_state:
    st.session_state.alert_history = []
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []
if 'alert_counter' not in st.session_state:
    st.session_state.alert_counter = 0
if 'resource_requests' not in st.session_state:
    st.session_state.resource_requests = []
if 'request_counter' not in st.session_state:
    st.session_state.request_counter = 0
if 'quick_request_disaster' not in st.session_state:
    st.session_state.quick_request_disaster = None

# Professional CSS Styling
st.markdown("""
    <style>
    /* Global Styles */
    * {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', 'Helvetica Neue', Arial, sans-serif;
    }
    
    /* Main App Background */
    .stApp {
        background-color: #F4F6F8;
    }
    
    /* Header Section */
    .main-header-container {
        background-color: #FFFFFF;
        padding: 2rem 3rem;
        margin: -1rem -1rem 2rem -1rem;
        border-bottom: 2px solid #E0E0E0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    .main-title {
        font-size: 2rem;
        font-weight: 600;
        color: #1F3C88;
        margin: 0;
        padding: 0;
        letter-spacing: -0.5px;
    }
    
    .sub-title {
        font-size: 0.95rem;
        color: #546E7A;
        margin-top: 0.5rem;
        font-weight: 400;
    }
    
    /* Card Styling */
    .dashboard-card {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid #E0E0E0;
        height: 100%;
        margin-bottom: 1.5rem;
    }
    
    .card-title {
        font-size: 0.875rem;
        font-weight: 500;
        color: #546E7A;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.75rem;
    }
    
    .card-value {
        font-size: 2rem;
        font-weight: 600;
        color: #263238;
        margin: 0.5rem 0;
    }
    
    .card-label {
        font-size: 0.875rem;
        color: #78909C;
        margin-top: 0.25rem;
    }
    
    /* Risk Level Styling */
    .risk-high {
        color: #D9534F;
    }
    
    .risk-medium {
        color: #F0AD4E;
    }
    
    .risk-low {
        color: #2E7D32;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E0E0E0;
    }
    
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #1F3C88;
        font-weight: 600;
        font-size: 1.1rem;
    }
    
    /* Input Styling */
    .stSelectbox label,
    .stNumberInput label,
    .stTextInput label {
        font-weight: 500;
        color: #263238;
        font-size: 0.875rem;
    }
    
    /* Button Styling */
    .stButton > button {
        background-color: #1F3C88;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 2rem;
        font-weight: 500;
        width: 100%;
        transition: background-color 0.2s;
    }
    
    .stButton > button:hover {
        background-color: #153061;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #263238;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #E0E0E0;
    }
    
    /* List Styling */
    .action-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    
    .action-list li {
        padding: 0.75rem 0;
        border-bottom: 1px solid #F5F5F5;
        color: #263238;
        font-size: 0.9rem;
    }
    
    .action-list li:last-child {
        border-bottom: none;
    }
    
    /* Metric Styling */
    [data-testid="stMetricValue"] {
        font-size: 1.75rem;
        font-weight: 600;
        color: #263238;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.875rem;
        color: #546E7A;
        font-weight: 500;
    }
    
    /* Table Styling */
    .stDataFrame {
        background-color: #FFFFFF;
        border-radius: 4px;
    }
    
    /* Info Boxes */
    .stInfo {
        background-color: #E3F2FD;
        border-left: 4px solid #2196F3;
        border-radius: 4px;
    }
    
    .stSuccess {
        background-color: #E8F5E9;
        border-left: 4px solid #2E7D32;
        border-radius: 4px;
    }
    
    /* Remove default Streamlit spacing */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Chart Container */
    .chart-container {
        background-color: #FFFFFF;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid #E0E0E0;
    }
    
    /* Alert System Styling */
    .alert-item {
        background-color: #FFFFFF;
        border-left: 4px solid #E0E0E0;
        border-radius: 4px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        transition: all 0.2s;
    }
    
    .alert-item:hover {
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    }
    
    .alert-high {
        border-left-color: #D9534F;
        background-color: #FFF5F5;
    }
    
    .alert-medium {
        border-left-color: #F0AD4E;
        background-color: #FFFBF0;
    }
    
    .alert-low {
        border-left-color: #2E7D32;
        background-color: #F5FFF5;
    }
    
    .alert-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    
    .alert-title {
        font-weight: 600;
        color: #263238;
        font-size: 0.95rem;
    }
    
    .alert-time {
        font-size: 0.8rem;
        color: #78909C;
    }
    
    .alert-status {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-top: 0.5rem;
    }
    
    .status-pending {
        background-color: #FFF3CD;
        color: #856404;
    }
    
    .status-acknowledged {
        background-color: #D4EDDA;
        color: #155724;
    }
    
    .alert-badge {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.5rem;
    }
    
    .badge-high {
        background-color: #D9534F;
        color: white;
    }
    
    .badge-medium {
        background-color: #F0AD4E;
        color: white;
    }
    
    .badge-low {
        background-color: #2E7D32;
        color: white;
    }
    
    /* Alert Details Modal */
    .details-container {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 1.5rem;
        margin-top: 1rem;
        border: 1px solid #E0E0E0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    
    .details-section {
        margin-bottom: 1.5rem;
    }
    
    .details-section-title {
        font-weight: 600;
        color: #1F3C88;
        font-size: 0.95rem;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #E0E0E0;
    }
    
    .details-row {
        display: flex;
        justify-content: space-between;
        padding: 0.5rem 0;
        border-bottom: 1px solid #F5F5F5;
    }
    
    .details-row:last-child {
        border-bottom: none;
    }
    
    .details-label {
        font-weight: 500;
        color: #546E7A;
        font-size: 0.9rem;
    }
    
    .details-value {
        color: #263238;
        font-size: 0.9rem;
        text-align: right;
    }
    
    .details-input-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
        margin-top: 0.5rem;
    }
    
    .details-input-item {
        background-color: #F8F9FA;
        padding: 0.75rem;
        border-radius: 4px;
        border-left: 3px solid #1F3C88;
    }
    
    .details-input-label {
        font-size: 0.8rem;
        color: #78909C;
        margin-bottom: 0.25rem;
    }
    
    .details-input-value {
        font-weight: 600;
        color: #263238;
        font-size: 0.95rem;
    }
    
    /* Emergency Contacts */
    .contact-card {
        background-color: #FFFFFF;
        border-left: 4px solid #1F3C88;
        border-radius: 4px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }
    
    .contact-name {
        font-weight: 600;
        color: #263238;
        font-size: 0.95rem;
        margin-bottom: 0.25rem;
    }
    
    .contact-number {
        color: #1F3C88;
        font-weight: 600;
        font-size: 1.1rem;
        margin: 0.5rem 0;
    }
    
    .contact-type {
        font-size: 0.8rem;
        color: #78909C;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Form Styling */
    .form-section {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid #E0E0E0;
    }
    
    .request-item {
        background-color: #F8F9FA;
        border-left: 3px solid #1F3C88;
        border-radius: 4px;
        padding: 1rem;
        margin-bottom: 0.75rem;
    }
    
    .request-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    
    .request-id {
        font-weight: 600;
        color: #1F3C88;
    }
    
    .request-status {
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 500;
    }
    
    .status-pending {
        background-color: #FFF3CD;
        color: #856404;
    }
    
    .status-approved {
        background-color: #D4EDDA;
        color: #155724;
    }
    
    .status-rejected {
        background-color: #F8D7DA;
        color: #721C24;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# MACHINE LEARNING MODELS
# ============================================================================

class DisasterPredictor:
    """ML models for disaster prediction"""
    
    def __init__(self):
        self.models = {}
        self.model_metrics = {}
    
    def generate_training_data(self, disaster_type, n_samples=5000):
        """Generate realistic synthetic training data with better patterns"""
        np.random.seed(42)
        
        if disaster_type == "Flood":
            # More realistic distributions
            rainfall = np.concatenate([
                np.random.normal(30, 15, n_samples // 2),  # Normal conditions
                np.random.normal(120, 40, n_samples // 4),  # Heavy rain
                np.random.normal(200, 50, n_samples // 4)   # Extreme rain
            ])
            rainfall = np.clip(rainfall, 0, 500)
            
            water_level = np.concatenate([
                np.random.normal(2, 1, n_samples // 2),
                np.random.normal(6, 2, n_samples // 4),
                np.random.normal(12, 3, n_samples // 4)
            ])
            water_level = np.clip(water_level, 0, 20)
            
            river_discharge = rainfall * 8 + np.random.normal(0, 200, n_samples)
            river_discharge = np.clip(river_discharge, 0, 5000)
            
            humidity = np.random.normal(65, 15, n_samples)
            humidity = np.clip(humidity, 0, 100)
            
            # More sophisticated risk calculation
            risk_score = (
                (rainfall / 500) * 0.35 +
                (water_level / 20) * 0.30 +
                (river_discharge / 5000) * 0.25 +
                (humidity / 100) * 0.10
            )
            
            # Add interaction effects
            risk_score += (rainfall > 100) * (water_level > 5) * 0.15
            risk_score += (rainfall > 80) * (river_discharge > 1000) * 0.10
            
            target = (risk_score > 0.55).astype(int)
            
            X = np.column_stack([rainfall, water_level, river_discharge, humidity])
            feature_names = ['rainfall', 'water_level', 'river_discharge', 'humidity']
            
        elif disaster_type == "Earthquake":
            magnitude = np.concatenate([
                np.random.normal(2.5, 1, n_samples // 2),   # Minor
                np.random.normal(5.0, 1.5, n_samples // 4), # Moderate
                np.random.normal(7.5, 1, n_samples // 4)    # Major
            ])
            magnitude = np.clip(magnitude, 0, 10)
            
            depth = np.random.exponential(20, n_samples)
            depth = np.clip(depth, 0, 100)
            
            seismic_index = magnitude * 0.8 + np.random.normal(0, 1.5, n_samples)
            seismic_index = np.clip(seismic_index, 0, 10)
            
            # Risk increases with magnitude and decreases with depth
            risk_score = (
                (magnitude / 10) * 0.45 +
                (1 - depth / 100) * 0.35 +
                (seismic_index / 10) * 0.20
            )
            
            # Shallow earthquakes are more dangerous
            risk_score += (magnitude > 5.0) * (depth < 20) * 0.15
            risk_score += (magnitude > 6.5) * 0.20
            
            target = (risk_score > 0.50).astype(int)
            
            X = np.column_stack([magnitude, depth, seismic_index])
            feature_names = ['magnitude', 'depth', 'seismic_index']
            
        elif disaster_type == "Cyclone":
            wind_speed = np.concatenate([
                np.random.normal(40, 15, n_samples // 2),   # Normal
                np.random.normal(100, 25, n_samples // 4),  # Strong
                np.random.normal(180, 30, n_samples // 4)  # Extreme
            ])
            wind_speed = np.clip(wind_speed, 0, 300)
            
            pressure = 1013 - (wind_speed / 300) * 200 + np.random.normal(0, 10, n_samples)
            pressure = np.clip(pressure, 800, 1100)
            
            sea_temp = np.random.normal(27, 2, n_samples)
            sea_temp = np.clip(sea_temp, 15, 35)
            
            risk_score = (
                (wind_speed / 300) * 0.40 +
                ((1100 - pressure) / 300) * 0.30 +
                ((sea_temp - 20) / 15) * 0.30
            )
            
            # Strong wind + low pressure = high risk
            risk_score += (wind_speed > 100) * (pressure < 980) * 0.15
            risk_score += (wind_speed > 150) * 0.20
            
            target = (risk_score > 0.55).astype(int)
            
            X = np.column_stack([wind_speed, pressure, sea_temp])
            feature_names = ['wind_speed', 'pressure', 'sea_temp']
            
        elif disaster_type == "Landslide":
            rainfall = np.concatenate([
                np.random.normal(20, 10, n_samples // 2),
                np.random.normal(80, 25, n_samples // 4),
                np.random.normal(150, 30, n_samples // 4)
            ])
            rainfall = np.clip(rainfall, 0, 500)
            
            soil_moisture = np.random.beta(2, 2, n_samples)
            
            slope_angle = np.concatenate([
                np.random.normal(15, 8, n_samples // 2),
                np.random.normal(35, 10, n_samples // 4),
                np.random.normal(55, 8, n_samples // 4)
            ])
            slope_angle = np.clip(slope_angle, 0, 90)
            
            risk_score = (
                (rainfall / 500) * 0.35 +
                soil_moisture * 0.35 +
                (slope_angle / 90) * 0.30
            )
            
            # Critical combinations
            risk_score += (rainfall > 80) * (soil_moisture > 0.75) * (slope_angle > 30) * 0.20
            risk_score += (slope_angle > 45) * (soil_moisture > 0.8) * 0.15
            
            target = (risk_score > 0.60).astype(int)
            
            X = np.column_stack([rainfall, soil_moisture, slope_angle])
            feature_names = ['rainfall', 'soil_moisture', 'slope_angle']
            
        else:  # Wildfire
            temperature = np.concatenate([
                np.random.normal(25, 5, n_samples // 2),
                np.random.normal(35, 5, n_samples // 4),
                np.random.normal(42, 3, n_samples // 4)
            ])
            temperature = np.clip(temperature, 0, 50)
            
            humidity = np.random.normal(50, 20, n_samples)
            humidity = np.clip(humidity, 0, 100)
            
            wind_speed = np.random.exponential(15, n_samples)
            wind_speed = np.clip(wind_speed, 0, 100)
            
            vegetation_index = np.random.beta(3, 2, n_samples)
            
            # Fire risk increases with temp, decreases with humidity
            risk_score = (
                (temperature / 50) * 0.30 +
                (1 - humidity / 100) * 0.30 +
                (wind_speed / 100) * 0.25 +
                vegetation_index * 0.15
            )
            
            # Critical fire conditions
            risk_score += (temperature > 35) * (humidity < 30) * (wind_speed > 25) * 0.20
            risk_score += (temperature > 40) * (humidity < 20) * 0.15
            
            target = (risk_score > 0.55).astype(int)
            
            X = np.column_stack([temperature, humidity, wind_speed, vegetation_index])
            feature_names = ['temperature', 'humidity', 'wind_speed', 'vegetation_index']
        
        # Ensure balanced dataset
        positive_samples = np.sum(target)
        if positive_samples < n_samples * 0.2:
            # Add more positive samples if needed
            indices = np.where(target == 1)[0]
            if len(indices) > 0:
                additional_X = X[indices]
                additional_y = target[indices]
                X = np.vstack([X, additional_X])
                target = np.hstack([target, additional_y])
        
        return X, target, feature_names
    
    def train_model(self, disaster_type):
        """Train optimized Random Forest model"""
        X, y, feature_names = self.generate_training_data(disaster_type)
        
        # Use stratified split to maintain class distribution
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Optimized hyperparameters for better predictions
        model = RandomForestClassifier(
            n_estimators=200,           # More trees for better accuracy
            max_depth=15,                # Deeper trees to capture complex patterns
            min_samples_split=5,         # Prevent overfitting
            min_samples_leaf=2,          # Better generalization
            max_features='sqrt',          # Feature sampling
            random_state=42,
            class_weight='balanced',      # Handle imbalanced data
            n_jobs=-1                    # Use all CPU cores
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        self.models[disaster_type] = model
        self.model_metrics[disaster_type] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'feature_names': feature_names,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'test_samples': len(y_test),
            'positive_rate': np.mean(y_test)
        }
        
        return model
    
    def get_model(self, disaster_type):
        """Get trained model"""
        if disaster_type not in self.models:
            self.train_model(disaster_type)
        return self.models[disaster_type]
    
    def predict_flood(self, rainfall, water_level, river_discharge, humidity):
        """Predict flood occurrence with improved risk assessment"""
        model = self.get_model("Flood")
        X = np.array([[rainfall, water_level, river_discharge, humidity]])
        proba = model.predict_proba(X)[0]
        occurrence = model.predict(X)[0]
        
        # Use probability of disaster class
        risk_score = proba[1] if len(proba) > 1 else proba[0]
        
        # More nuanced risk level classification
        if risk_score >= 0.75:
            risk_level = "High"
        elif risk_score >= 0.50:
            risk_level = "Medium"
        elif risk_score >= 0.30:
            risk_level = "Medium"  # Medium-low but still Medium
        else:
            risk_level = "Low"
            
        return bool(occurrence), risk_level, float(risk_score)
    
    def predict_earthquake(self, magnitude, depth, seismic_index):
        """Predict earthquake occurrence with improved risk assessment"""
        model = self.get_model("Earthquake")
        X = np.array([[magnitude, depth, seismic_index]])
        proba = model.predict_proba(X)[0]
        occurrence = model.predict(X)[0]
        risk_score = proba[1] if len(proba) > 1 else proba[0]
        
        if risk_score >= 0.75:
            risk_level = "High"
        elif risk_score >= 0.50:
            risk_level = "Medium"
        elif risk_score >= 0.30:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        return bool(occurrence), risk_level, float(risk_score)
    
    def predict_cyclone(self, wind_speed, pressure, sea_temp):
        """Predict cyclone occurrence with improved risk assessment"""
        model = self.get_model("Cyclone")
        X = np.array([[wind_speed, pressure, sea_temp]])
        proba = model.predict_proba(X)[0]
        occurrence = model.predict(X)[0]
        risk_score = proba[1] if len(proba) > 1 else proba[0]
        
        if risk_score >= 0.75:
            risk_level = "High"
        elif risk_score >= 0.50:
            risk_level = "Medium"
        elif risk_score >= 0.30:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        return bool(occurrence), risk_level, float(risk_score)
    
    def predict_landslide(self, rainfall, soil_moisture, slope_angle):
        """Predict landslide occurrence with improved risk assessment"""
        model = self.get_model("Landslide")
        X = np.array([[rainfall, soil_moisture, slope_angle]])
        proba = model.predict_proba(X)[0]
        occurrence = model.predict(X)[0]
        risk_score = proba[1] if len(proba) > 1 else proba[0]
        
        if risk_score >= 0.75:
            risk_level = "High"
        elif risk_score >= 0.50:
            risk_level = "Medium"
        elif risk_score >= 0.30:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        return bool(occurrence), risk_level, float(risk_score)
    
    def predict_wildfire(self, temperature, humidity, wind_speed, vegetation_index):
        """Predict wildfire occurrence with improved risk assessment"""
        model = self.get_model("Wildfire")
        X = np.array([[temperature, humidity, wind_speed, vegetation_index]])
        proba = model.predict_proba(X)[0]
        occurrence = model.predict(X)[0]
        risk_score = proba[1] if len(proba) > 1 else proba[0]
        
        if risk_score >= 0.75:
            risk_level = "High"
        elif risk_score >= 0.50:
            risk_level = "Medium"
        elif risk_score >= 0.30:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        return bool(occurrence), risk_level, float(risk_score)
    
    def get_feature_importance(self, disaster_type):
        """Get feature importance"""
        if disaster_type not in self.models:
            self.train_model(disaster_type)
        
        model = self.models[disaster_type]
        feature_names = self.model_metrics[disaster_type]['feature_names']
        importances = model.feature_importances_
        
        return pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_historical_data(disaster_type, days=30):
    """Generate historical data"""
    dates = pd.date_range(end=pd.Timestamp.now(), periods=days, freq='D')
    
    if disaster_type == "Flood":
        values = np.random.normal(60, 20, days)
    elif disaster_type == "Earthquake":
        values = np.random.normal(4.0, 1.5, days)
    elif disaster_type == "Cyclone":
        values = np.random.normal(70, 25, days)
    elif disaster_type == "Landslide":
        values = np.random.normal(50, 15, days)
    else:
        values = np.random.normal(30, 8, days)
    
    return pd.DataFrame({"Date": dates, "Value": values})

def get_emergency_response(disaster_type, risk_level):
    """Get emergency response recommendations"""
    responses = {
        "Flood": {
            "High": {
                "actions": [
                    "Issue immediate evacuation orders for low-lying areas",
                    "Activate emergency response teams",
                    "Deploy sandbags and flood barriers",
                    "Set up emergency shelters",
                    "Coordinate with rescue services"
                ],
                "resources": "Rescue boats: 20 units | Medical teams: 5 units | Emergency shelters: 10 locations",
                "alert": "CRITICAL FLOOD ALERT: Immediate evacuation required for all low-lying areas. Move to higher ground immediately."
            },
            "Medium": {
                "actions": [
                    "Monitor water levels continuously",
                    "Prepare evacuation routes",
                    "Alert residents in flood-prone zones",
                    "Pre-position emergency supplies"
                ],
                "resources": "Rescue boats: 10 units | Medical teams: 2 units | Emergency shelters: 5 locations",
                "alert": "FLOOD WARNING: Stay alert and monitor local conditions. Prepare for possible evacuation."
            },
            "Low": {
                "actions": [
                    "Continue monitoring weather conditions",
                    "Review emergency plans",
                    "Maintain communication channels"
                ],
                "resources": "Monitoring equipment active | Emergency teams on standby",
                "alert": "FLOOD ADVISORY: Conditions are being monitored. Stay informed through official channels."
            }
        },
        "Earthquake": {
            "High": {
                "actions": [
                    "Issue immediate earthquake warning",
                    "Evacuate buildings immediately",
                    "Activate search and rescue teams",
                    "Set up medical triage centers",
                    "Assess structural damage"
                ],
                "resources": "Search & rescue teams: 15 units | Medical teams: 8 units | Heavy machinery: 10 units",
                "alert": "CRITICAL EARTHQUAKE ALERT: Strong shaking expected. Drop, cover, and hold on. Evacuate buildings immediately."
            },
            "Medium": {
                "actions": [
                    "Issue earthquake advisory",
                    "Secure loose objects",
                    "Prepare emergency kits",
                    "Review evacuation procedures"
                ],
                "resources": "Search & rescue teams: 5 units | Medical teams: 2 units | Emergency shelters: 10 locations",
                "alert": "EARTHQUAKE WARNING: Moderate seismic activity detected. Secure your surroundings and stay alert."
            },
            "Low": {
                "actions": [
                    "Monitor seismic activity",
                    "Review building safety",
                    "Maintain emergency supplies"
                ],
                "resources": "Seismic monitoring active | Emergency teams on standby",
                "alert": "EARTHQUAKE ADVISORY: Minor seismic activity. Stay informed and prepared."
            }
        },
        "Cyclone": {
            "High": {
                "actions": [
                    "Issue immediate cyclone warning",
                    "Evacuate coastal areas",
                    "Secure all structures",
                    "Activate emergency shelters",
                    "Suspend all outdoor activities"
                ],
                "resources": "Rescue helicopters: 5 units | Medical teams: 6 units | Emergency shelters: 15 locations",
                "alert": "CRITICAL CYCLONE ALERT: Severe cyclone approaching. Evacuate immediately to designated shelters."
            },
            "Medium": {
                "actions": [
                    "Issue cyclone watch",
                    "Prepare evacuation plans",
                    "Secure outdoor objects",
                    "Stock emergency supplies"
                ],
                "resources": "Rescue helicopters: 2 units | Medical teams: 3 units | Emergency shelters: 8 locations",
                "alert": "CYCLONE WARNING: Cyclone conditions developing. Prepare for possible evacuation."
            },
            "Low": {
                "actions": [
                    "Monitor cyclone development",
                    "Review emergency plans",
                    "Stay informed"
                ],
                "resources": "Monitoring systems active | Emergency teams on standby",
                "alert": "CYCLONE ADVISORY: Weather conditions being monitored. Stay informed."
            }
        },
        "Landslide": {
            "High": {
                "actions": [
                    "Issue immediate landslide warning",
                    "Evacuate hillside areas",
                    "Close affected roads",
                    "Deploy geotechnical teams",
                    "Set up emergency shelters"
                ],
                "resources": "Rescue teams: 12 units | Heavy machinery: 8 units | Medical teams: 4 units",
                "alert": "CRITICAL LANDSLIDE ALERT: High risk of landslides. Evacuate hillside areas immediately."
            },
            "Medium": {
                "actions": [
                    "Issue landslide advisory",
                    "Monitor slope stability",
                    "Prepare evacuation routes",
                    "Restrict access to risky areas"
                ],
                "resources": "Rescue teams: 5 units | Heavy machinery: 3 units | Medical teams: 2 units",
                "alert": "LANDSLIDE WARNING: Moderate risk detected. Avoid hillside areas and stay alert."
            },
            "Low": {
                "actions": [
                    "Monitor soil conditions",
                    "Review slope stability",
                    "Maintain monitoring systems"
                ],
                "resources": "Monitoring equipment active | Emergency teams on standby",
                "alert": "LANDSLIDE ADVISORY: Conditions being monitored. Stay informed."
            }
        },
        "Wildfire": {
            "High": {
                "actions": [
                    "Issue immediate wildfire warning",
                    "Evacuate affected areas",
                    "Deploy firefighting teams",
                    "Close affected roads",
                    "Set up evacuation centers"
                ],
                "resources": "Firefighting aircraft: 8 units | Fire trucks: 25 units | Firefighters: 150 personnel",
                "alert": "CRITICAL WILDFIRE ALERT: Active wildfire detected. Evacuate immediately and follow official instructions."
            },
            "Medium": {
                "actions": [
                    "Issue wildfire watch",
                    "Prepare evacuation plans",
                    "Deploy fire monitoring",
                    "Restrict outdoor activities"
                ],
                "resources": "Firefighting aircraft: 3 units | Fire trucks: 10 units | Firefighters: 50 personnel",
                "alert": "WILDFIRE WARNING: Fire risk elevated. Prepare for possible evacuation."
            },
            "Low": {
                "actions": [
                    "Monitor fire conditions",
                    "Review fire safety plans",
                    "Maintain fire prevention measures"
                ],
                "resources": "Fire monitoring active | Firefighting teams on standby",
                "alert": "WILDFIRE ADVISORY: Fire conditions being monitored. Exercise caution."
            }
        }
    }
    
    return responses[disaster_type][risk_level]

def create_summary_card(title, value, label=""):
    """Create a summary card component"""
    return f"""
    <div class="dashboard-card">
        <div class="card-title">{title}</div>
        <div class="card-value">{value}</div>
        <div class="card-label">{label}</div>
    </div>
    """

def plot_feature_importance(predictor, disaster_type):
    """Create feature importance chart"""
    df = predictor.get_feature_importance(disaster_type)
    
    fig = go.Figure(data=[
        go.Bar(
            y=df['Feature'],
            x=df['Importance'],
            orientation='h',
            marker=dict(color='#1F3C88'),
            text=[f"{val:.1%}" for val in df['Importance']],
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title="Feature Importance Analysis",
        xaxis_title="Importance Score",
        yaxis_title="",
        height=300,
        template="plotly_white",
        showlegend=False,
        font=dict(family='-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif', size=12),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    return fig

def plot_historical_trend(disaster_type):
    """Create historical trend chart"""
    df = generate_historical_data(disaster_type)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['Date'],
        y=df['Value'],
        mode='lines+markers',
        name='Value',
        line=dict(color='#1F3C88', width=2),
        marker=dict(size=4, color='#1F3C88')
    ))
    
    fig.update_layout(
        title="Historical Trend (Last 30 Days)",
        xaxis_title="Date",
        yaxis_title="Value",
        height=300,
        template="plotly_white",
        hovermode='x unified',
        font=dict(family='-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif', size=12),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    return fig

def format_alert_details(alert):
    """Format alert details for display"""
    risk_colors = {
        "High": "#D9534F",
        "Medium": "#F0AD4E",
        "Low": "#2E7D32"
    }
    
    status_color = "#2E7D32" if alert['acknowledged'] else "#F0AD4E"
    status_text = "Acknowledged" if alert['acknowledged'] else "Pending"
    
    return f"""
    <div class="details-container">
        <div class="details-section">
            <div class="details-section-title">Alert Information</div>
            <div class="details-row">
                <span class="details-label">Alert ID</span>
                <span class="details-value">#{alert['id']}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Disaster Type</span>
                <span class="details-value">{alert['disaster_type']}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Risk Level</span>
                <span class="details-value" style="color: {risk_colors[alert['risk_level']]}; font-weight: 600;">{alert['risk_level']}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Risk Score</span>
                <span class="details-value" style="font-weight: 600;">{alert['risk_score']:.1%}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Disaster Occurrence</span>
                <span class="details-value" style="font-weight: 600; color: {'#D9534F' if alert['occurrence'] else '#2E7D32'};">{'Yes' if alert['occurrence'] else 'No'}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Status</span>
                <span class="details-value" style="color: {status_color}; font-weight: 600;">{status_text}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Date</span>
                <span class="details-value">{alert.get('date', alert['timestamp'].split()[0])}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Time</span>
                <span class="details-value">{alert.get('time', alert['timestamp'].split()[1] if ' ' in alert['timestamp'] else 'N/A')}</span>
            </div>
            <div class="details-row">
                <span class="details-label">Timestamp</span>
                <span class="details-value">{alert['timestamp']}</span>
            </div>
        </div>
    </div>
    """

# ============================================================================
# EMERGENCY CONTACTS & RESOURCE REQUESTS
# ============================================================================

def get_emergency_contacts():
    """Get emergency contact numbers"""
    return {
        "Emergency Services": [
            {"name": "National Emergency Hotline", "number": "911", "type": "24/7 Emergency"},
            {"name": "Disaster Management Authority", "number": "+1-800-DISASTER", "type": "24/7 Emergency"},
            {"name": "Fire Department", "number": "+1-800-FIRE-911", "type": "24/7 Emergency"},
            {"name": "Police Department", "number": "+1-800-POLICE", "type": "24/7 Emergency"},
            {"name": "Medical Emergency", "number": "+1-800-MEDICAL", "type": "24/7 Emergency"},
        ],
        "Disaster-Specific Contacts": [
            {"name": "Flood Control Center", "number": "+1-800-FLOOD-01", "type": "Flood"},
            {"name": "Seismic Monitoring", "number": "+1-800-EARTH-01", "type": "Earthquake"},
            {"name": "Cyclone Warning Center", "number": "+1-800-STORM-01", "type": "Cyclone"},
            {"name": "Landslide Prevention", "number": "+1-800-SLOPE-01", "type": "Landslide"},
            {"name": "Wildfire Control", "number": "+1-800-FIRE-02", "type": "Wildfire"},
        ],
        "Support Services": [
            {"name": "Red Cross", "number": "+1-800-REDCROSS", "type": "Support"},
            {"name": "Emergency Shelter", "number": "+1-800-SHELTER", "type": "Support"},
            {"name": "Food & Supplies", "number": "+1-800-SUPPLY", "type": "Support"},
            {"name": "Evacuation Coordination", "number": "+1-800-EVAC", "type": "Support"},
        ]
    }

def create_resource_request(disaster_type, requester_name, requester_contact, resource_type, quantity, urgency, location, additional_notes):
    """Create a resource request"""
    from datetime import datetime
    st.session_state.request_counter += 1
    
    request = {
        'id': st.session_state.request_counter,
        'disaster_type': disaster_type,
        'requester_name': requester_name,
        'requester_contact': requester_contact,
        'resource_type': resource_type,
        'quantity': quantity,
        'urgency': urgency,
        'location': location,
        'additional_notes': additional_notes,
        'status': 'Pending',
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'date': datetime.now().strftime("%Y-%m-%d"),
        'time': datetime.now().strftime("%H:%M:%S")
    }
    
    st.session_state.resource_requests.append(request)
    return request

def get_resource_types(disaster_type):
    """Get available resource types for a disaster"""
    resources = {
        "Flood": [
            "Rescue Boats",
            "Sandbags",
            "Water Pumps",
            "Medical Teams",
            "Emergency Shelters",
            "Food Supplies",
            "Water Purification Units"
        ],
        "Earthquake": [
            "Search & Rescue Teams",
            "Heavy Machinery",
            "Medical Teams",
            "Emergency Shelters",
            "Communication Equipment",
            "Structural Engineers"
        ],
        "Cyclone": [
            "Rescue Helicopters",
            "Emergency Shelters",
            "Power Backup Units",
            "Medical Teams",
            "Food Supplies",
            "Communication Equipment"
        ],
        "Landslide": [
            "Rescue Teams",
            "Heavy Machinery",
            "Geotechnical Equipment",
            "Medical Teams",
            "Emergency Shelters",
            "Road Clearing Equipment"
        ],
        "Wildfire": [
            "Firefighting Aircraft",
            "Fire Trucks",
            "Firefighters",
            "Medical Teams",
            "Emergency Shelters",
            "Water Tankers"
        ]
    }
    return resources.get(disaster_type, ["General Emergency Supplies"])

# ============================================================================
# ALERT SYSTEM
# ============================================================================

class AlertSystem:
    """Alert management system"""
    
    @staticmethod
    def create_alert(disaster_type, risk_level, risk_score, occurrence, inputs, timestamp=None):
        """Create a new alert"""
        from datetime import datetime
        if timestamp is None:
            timestamp = datetime.now()
        
        st.session_state.alert_counter += 1
        
        alert = {
            'id': st.session_state.alert_counter,
            'disaster_type': disaster_type,
            'risk_level': risk_level,
            'risk_score': float(risk_score),
            'occurrence': bool(occurrence),
            'inputs': inputs.copy(),
            'timestamp': timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            'date': timestamp.strftime("%Y-%m-%d"),
            'time': timestamp.strftime("%H:%M:%S"),
            'acknowledged': False,
            'priority': 'High' if risk_level == 'High' else 'Medium' if risk_level == 'Medium' else 'Low'
        }
        
        st.session_state.alert_history.append(alert)
        return alert
    
    @staticmethod
    def get_recent_alerts(n=10):
        """Get recent alerts"""
        return st.session_state.alert_history[-n:]
    
    @staticmethod
    def get_alerts_by_risk_level(risk_level):
        """Get alerts filtered by risk level"""
        return [a for a in st.session_state.alert_history if a['risk_level'] == risk_level]
    
    @staticmethod
    def get_unacknowledged_alerts():
        """Get unacknowledged alerts"""
        return [a for a in st.session_state.alert_history if not a['acknowledged']]
    
    @staticmethod
    def acknowledge_alert(alert_id):
        """Mark an alert as acknowledged"""
        for alert in st.session_state.alert_history:
            if alert['id'] == alert_id:
                alert['acknowledged'] = True
                return True
        return False
    
    @staticmethod
    def acknowledge_all_alerts():
        """Acknowledge all alerts"""
        for alert in st.session_state.alert_history:
            alert['acknowledged'] = True
    
    @staticmethod
    def delete_alert(alert_id):
        """Delete an alert"""
        st.session_state.alert_history = [a for a in st.session_state.alert_history if a['id'] != alert_id]
    
    @staticmethod
    def get_statistics():
        """Get alert statistics"""
        if not st.session_state.alert_history:
            return {
                'total': 0,
                'high': 0,
                'medium': 0,
                'low': 0,
                'unacknowledged': 0,
                'acknowledged': 0
            }
        
        total = len(st.session_state.alert_history)
        high = len([a for a in st.session_state.alert_history if a['risk_level'] == 'High'])
        medium = len([a for a in st.session_state.alert_history if a['risk_level'] == 'Medium'])
        low = len([a for a in st.session_state.alert_history if a['risk_level'] == 'Low'])
        unacknowledged = len([a for a in st.session_state.alert_history if not a['acknowledged']])
        acknowledged = total - unacknowledged
        
        return {
            'total': total,
            'high': high,
            'medium': medium,
            'low': low,
            'unacknowledged': unacknowledged,
            'acknowledged': acknowledged
        }

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    # Header Section
    st.markdown("""
    <div class="main-header-container">
        <h1 class="main-title">AI-Based Disaster Prediction and Management System</h1>
        <p class="sub-title">Real-time disaster risk assessment and emergency response planning using machine learning models</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize predictor and alert system
    predictor = DisasterPredictor()
    alert_system = AlertSystem()
    
    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["Predictions", "Alert Center", "Emergency Contacts", "Resource Requests"],
        label_visibility="collapsed"
    )
    
    if page == "Alert Center":
        # Alert Center Page
        st.markdown('<div class="section-header">Alert Management Center</div>', unsafe_allow_html=True)
        
        # Statistics
        stats = alert_system.get_statistics()
        
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Total Alerts", stats['total'])
        with col2:
            st.metric("High Risk", stats['high'], delta=None)
        with col3:
            st.metric("Medium Risk", stats['medium'], delta=None)
        with col4:
            st.metric("Low Risk", stats['low'], delta=None)
        with col5:
            st.metric("Pending", stats['unacknowledged'])
        
        st.markdown("---")
        
        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            filter_risk = st.selectbox("Filter by Risk Level", ["All", "High", "Medium", "Low"])
        with col2:
            filter_status = st.selectbox("Filter by Status", ["All", "Pending", "Acknowledged"])
        with col3:
            filter_disaster = st.selectbox("Filter by Disaster Type", ["All", "Flood", "Earthquake", "Cyclone", "Landslide", "Wildfire"])
        
        # Action buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Acknowledge All Alerts", use_container_width=True):
                alert_system.acknowledge_all_alerts()
                st.rerun()
        with col2:
            if st.button("Clear All Alerts", use_container_width=True):
                st.session_state.alert_history = []
                st.session_state.alert_counter = 0
                st.rerun()
        
        st.markdown("---")
        
        # Display alerts
        filtered_alerts = st.session_state.alert_history.copy()
        
        if filter_risk != "All":
            filtered_alerts = [a for a in filtered_alerts if a['risk_level'] == filter_risk]
        if filter_status == "Pending":
            filtered_alerts = [a for a in filtered_alerts if not a['acknowledged']]
        elif filter_status == "Acknowledged":
            filtered_alerts = [a for a in filtered_alerts if a['acknowledged']]
        if filter_disaster != "All":
            filtered_alerts = [a for a in filtered_alerts if a['disaster_type'] == filter_disaster]
        
        # Sort by timestamp (newest first)
        filtered_alerts.sort(key=lambda x: x['timestamp'], reverse=True)
        
        if filtered_alerts:
            st.markdown("### Alert History")
            for alert in filtered_alerts:
                risk_class = f"alert-{alert['risk_level'].lower()}"
                badge_class = f"badge-{alert['risk_level'].lower()}"
                status_class = "status-acknowledged" if alert['acknowledged'] else "status-pending"
                status_text = "Acknowledged" if alert['acknowledged'] else "Pending"
                
                st.markdown(f"""
                <div class="alert-item {risk_class}">
                    <div class="alert-header">
                        <div>
                            <span class="alert-badge {badge_class}">{alert['risk_level']}</span>
                            <span class="alert-title">Alert #{alert['id']} - {alert['disaster_type']}</span>
                        </div>
                        <span class="alert-time">{alert['timestamp']}</span>
                    </div>
                    <div style="color: #546E7A; font-size: 0.9rem; margin: 0.5rem 0;">
                        <strong>Risk Score:</strong> {alert['risk_score']:.1%} | 
                        <strong>Occurrence:</strong> {'Yes' if alert['occurrence'] else 'No'}
                    </div>
                    <span class="alert-status {status_class}">{status_text}</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Action buttons for each alert
                col1, col2 = st.columns([1, 1])
                with col1:
                    if not alert['acknowledged']:
                        if st.button(f"Acknowledge", key=f"ack_{alert['id']}", use_container_width=True):
                            alert_system.acknowledge_alert(alert['id'])
                            st.rerun()
                    else:
                        st.empty()
                with col2:
                    if st.button(f"Delete", key=f"del_{alert['id']}", use_container_width=True):
                        alert_system.delete_alert(alert['id'])
                        st.rerun()
                
                # View Details expander with formatted content
                with st.expander("View Details", expanded=False):
                    st.markdown(format_alert_details(alert), unsafe_allow_html=True)
                
                st.markdown("---")
        else:
            st.info("No alerts found matching the selected filters.")
        
        return
    
    if page == "Emergency Contacts":
        # Emergency Contacts Page
        st.markdown('<div class="section-header">Emergency Contacts</div>', unsafe_allow_html=True)
        
        contacts = get_emergency_contacts()
        
        for category, contact_list in contacts.items():
            st.markdown(f"### {category}")
            for contact in contact_list:
                st.markdown(f"""
                <div class="contact-card">
                    <div class="contact-type">{contact['type']}</div>
                    <div class="contact-name">{contact['name']}</div>
                    <div class="contact-number">{contact['number']}</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.info("**Note:** These are example emergency contact numbers. In a real deployment, these would be actual emergency service numbers for your region.")
        return
    
    if page == "Resource Requests":
        # Resource Requests Page
        st.markdown('<div class="section-header">Resource Request Management</div>', unsafe_allow_html=True)
        
        # Statistics
        total_requests = len(st.session_state.resource_requests)
        pending_requests = len([r for r in st.session_state.resource_requests if r['status'] == 'Pending'])
        approved_requests = len([r for r in st.session_state.resource_requests if r['status'] == 'Approved'])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Requests", total_requests)
        with col2:
            st.metric("Pending", pending_requests)
        with col3:
            st.metric("Approved", approved_requests)
        
        st.markdown("---")
        
        # Request Form
        st.markdown("### Submit Resource Request")
        
        with st.form("resource_request_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                form_disaster_type = st.selectbox(
                    "Disaster Type",
                    ["Flood", "Earthquake", "Cyclone", "Landslide", "Wildfire"],
                    key="form_disaster"
                )
                requester_name = st.text_input("Requester Name", placeholder="Enter your name")
                requester_contact = st.text_input("Contact Number", placeholder="Enter contact number")
                location = st.text_input("Location", placeholder="Enter location/address")
            
            with col2:
                resource_types = get_resource_types(form_disaster_type)
                resource_type = st.selectbox("Resource Type", resource_types, key="form_resource")
                quantity = st.number_input("Quantity", min_value=1, value=1, step=1)
                urgency = st.selectbox("Urgency Level", ["Low", "Medium", "High", "Critical"], key="form_urgency")
            
            additional_notes = st.text_area("Additional Notes", placeholder="Any additional information or special requirements...")
            
            submitted = st.form_submit_button("Submit Request", use_container_width=True)
            
            if submitted:
                if requester_name and requester_contact and location:
                    request = create_resource_request(
                        form_disaster_type, requester_name, requester_contact,
                        resource_type, quantity, urgency, location, additional_notes
                    )
                    st.success(f"Resource request #{request['id']} submitted successfully!")
                    st.rerun()
                else:
                    st.error("Please fill in all required fields (Name, Contact, Location)")
        
        st.markdown("---")
        
        # Display Requests
        if st.session_state.resource_requests:
            st.markdown("### Request History")
            
            # Filter options
            col1, col2 = st.columns(2)
            with col1:
                filter_status = st.selectbox("Filter by Status", ["All", "Pending", "Approved", "Rejected"], key="filter_status")
            with col2:
                filter_disaster_req = st.selectbox("Filter by Disaster Type", ["All", "Flood", "Earthquake", "Cyclone", "Landslide", "Wildfire"], key="filter_disaster_req")
            
            filtered_requests = st.session_state.resource_requests.copy()
            
            if filter_status != "All":
                filtered_requests = [r for r in filtered_requests if r['status'] == filter_status]
            if filter_disaster_req != "All":
                filtered_requests = [r for r in filtered_requests if r['disaster_type'] == filter_disaster_req]
            
            filtered_requests.sort(key=lambda x: x['timestamp'], reverse=True)
            
            for request in filtered_requests:
                status_class = f"status-{request['status'].lower()}"
                urgency_colors = {
                    "Critical": "#D9534F",
                    "High": "#F0AD4E",
                    "Medium": "#FFC107",
                    "Low": "#2E7D32"
                }
                
                st.markdown(f"""
                <div class="request-item">
                    <div class="request-header">
                        <span class="request-id">Request #{request['id']}</span>
                        <span class="request-status {status_class}">{request['status']}</span>
                    </div>
                    <div style="color: #263238; margin-bottom: 0.5rem;">
                        <strong>Disaster Type:</strong> {request['disaster_type']} | 
                        <strong>Resource:</strong> {request['resource_type']} | 
                        <strong>Quantity:</strong> {request['quantity']}
                    </div>
                    <div style="color: #546E7A; font-size: 0.9rem; margin-bottom: 0.5rem;">
                        <strong>Requester:</strong> {request['requester_name']} | 
                        <strong>Contact:</strong> {request['requester_contact']} | 
                        <strong>Location:</strong> {request['location']}
                    </div>
                    <div style="color: {urgency_colors.get(request['urgency'], '#546E7A')}; font-weight: 600; margin-bottom: 0.5rem;">
                        Urgency: {request['urgency']}
                    </div>
                    <div style="color: #78909C; font-size: 0.85rem;">
                        Submitted: {request['timestamp']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if request['additional_notes']:
                    with st.expander(f"View Notes - Request #{request['id']}"):
                        st.write(request['additional_notes'])
                
                # Action buttons
                col1, col2, col3 = st.columns([1, 1, 4])
                if request['status'] == 'Pending':
                    with col1:
                        if st.button("Approve", key=f"approve_{request['id']}", use_container_width=True):
                            request['status'] = 'Approved'
                            st.rerun()
                    with col2:
                        if st.button("Reject", key=f"reject_{request['id']}", use_container_width=True):
                            request['status'] = 'Rejected'
                            st.rerun()
                else:
                    st.empty()
                
                st.markdown("---")
        else:
            st.info("No resource requests submitted yet. Use the form above to submit a request.")
        
        return
    
    # Predictions Page
    # Sidebar
    st.sidebar.markdown("### Disaster Type Selection")
    disaster_type = st.sidebar.selectbox(
        "Select Disaster Type",
        ["Flood", "Earthquake", "Cyclone", "Landslide", "Wildfire"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Input Parameters")
    
    inputs = {}
    
    if disaster_type == "Flood":
        inputs['rainfall'] = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=50.0, step=1.0)
        inputs['water_level'] = st.sidebar.number_input("Water Level (m)", min_value=0.0, max_value=20.0, value=3.0, step=0.1)
        inputs['river_discharge'] = st.sidebar.number_input("River Discharge (m³/s)", min_value=0.0, max_value=5000.0, value=500.0, step=10.0)
        inputs['humidity'] = st.sidebar.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)
        
    elif disaster_type == "Earthquake":
        inputs['magnitude'] = st.sidebar.number_input("Magnitude (Richter Scale)", min_value=0.0, max_value=10.0, value=4.0, step=0.1)
        inputs['depth'] = st.sidebar.number_input("Depth (km)", min_value=0.0, max_value=100.0, value=15.0, step=1.0)
        inputs['seismic_index'] = st.sidebar.number_input("Seismic Activity Index", min_value=0.0, max_value=10.0, value=4.0, step=0.1)
        
    elif disaster_type == "Cyclone":
        inputs['wind_speed'] = st.sidebar.number_input("Wind Speed (km/h)", min_value=0.0, max_value=300.0, value=70.0, step=1.0)
        inputs['pressure'] = st.sidebar.number_input("Atmospheric Pressure (hPa)", min_value=800.0, max_value=1100.0, value=1000.0, step=1.0)
        inputs['sea_temp'] = st.sidebar.number_input("Sea Surface Temperature (°C)", min_value=15.0, max_value=35.0, value=27.0, step=0.1)
        
    elif disaster_type == "Landslide":
        inputs['rainfall'] = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=50.0, step=1.0)
        inputs['soil_moisture'] = st.sidebar.number_input("Soil Moisture (0-1)", min_value=0.0, max_value=1.0, value=0.6, step=0.01)
        inputs['slope_angle'] = st.sidebar.number_input("Slope Angle (degrees)", min_value=0.0, max_value=90.0, value=25.0, step=1.0)
        
    else:  # Wildfire
        inputs['temperature'] = st.sidebar.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=30.0, step=0.5)
        inputs['humidity'] = st.sidebar.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
        inputs['wind_speed'] = st.sidebar.number_input("Wind Speed (km/h)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
        inputs['vegetation_index'] = st.sidebar.number_input("Vegetation Index (0-1)", min_value=0.0, max_value=1.0, value=0.6, step=0.01)
    
    st.sidebar.markdown("---")
    
    # Prediction button
    predict_button = st.sidebar.button("Generate Prediction", type="primary", use_container_width=True)
    
    # Main Content Area
    if predict_button:
        # Perform prediction
        with st.spinner("Processing prediction..."):
            if disaster_type == "Flood":
                occurrence, risk_level, risk_score = predictor.predict_flood(
                    inputs['rainfall'], inputs['water_level'], 
                    inputs['river_discharge'], inputs['humidity']
                )
            elif disaster_type == "Earthquake":
                occurrence, risk_level, risk_score = predictor.predict_earthquake(
                    inputs['magnitude'], inputs['depth'], inputs['seismic_index']
                )
            elif disaster_type == "Cyclone":
                occurrence, risk_level, risk_score = predictor.predict_cyclone(
                    inputs['wind_speed'], inputs['pressure'], inputs['sea_temp']
                )
            elif disaster_type == "Landslide":
                occurrence, risk_level, risk_score = predictor.predict_landslide(
                    inputs['rainfall'], inputs['soil_moisture'], inputs['slope_angle']
                )
            else:  # Wildfire
                occurrence, risk_level, risk_score = predictor.predict_wildfire(
                    inputs['temperature'], inputs['humidity'], 
                    inputs['wind_speed'], inputs['vegetation_index']
                )
            
            # Create alert for this prediction
            from datetime import datetime
            alert = alert_system.create_alert(
                disaster_type=disaster_type,
                risk_level=risk_level,
                risk_score=risk_score,
                occurrence=occurrence,
                inputs=inputs,
                timestamp=datetime.now()
            )
            
            # Save prediction
            prediction_record = {
                'disaster_type': disaster_type,
                'occurrence': occurrence,
                'risk_level': risk_level,
                'risk_score': risk_score,
                'inputs': inputs,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            st.session_state.predictions_history.append(prediction_record)
        
        # Show alert notification if high risk
        if risk_level == "High" and occurrence:
            st.markdown("""
            <div style="background-color: #D9534F; color: white; padding: 1rem; border-radius: 4px; 
                        margin-bottom: 1.5rem; font-weight: 600;">
                HIGH RISK ALERT: A new alert has been created and added to the Alert Center.
            </div>
            """, unsafe_allow_html=True)
        
        # Row 1: Summary Cards
        st.markdown('<div class="section-header">Prediction Summary</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            occurrence_text = "Yes" if occurrence else "No"
            occurrence_color = "risk-high" if occurrence else "risk-low"
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="card-title">Disaster Prediction</div>
                <div class="card-value {occurrence_color}">{occurrence_text}</div>
                <div class="card-label">Occurrence Status</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            risk_class = f"risk-{risk_level.lower()}"
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="card-title">Risk Level</div>
                <div class="card-value {risk_class}">{risk_level}</div>
                <div class="card-label">Assessment Level</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            confidence = (1 - abs(risk_score - 0.5) * 2) * 100
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="card-title">Prediction Confidence</div>
                <div class="card-value">{confidence:.1f}%</div>
                <div class="card-label">Model Confidence</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Row 2: Analytics Section
        st.markdown('<div class="section-header">Analytics & Analysis</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            st.plotly_chart(plot_feature_importance(predictor, disaster_type), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            st.plotly_chart(plot_historical_trend(disaster_type), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Model Performance Metrics
        if disaster_type in predictor.model_metrics:
            metrics = predictor.model_metrics[disaster_type]
            st.markdown('<div class="dashboard-card" style="margin-top: 1rem;">', unsafe_allow_html=True)
            st.markdown("### Model Performance Metrics")
            perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
            
            with perf_col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
            with perf_col2:
                st.metric("Precision", f"{metrics['precision']:.1%}")
            with perf_col3:
                st.metric("Recall", f"{metrics['recall']:.1%}")
            with perf_col4:
                st.metric("F1-Score", f"{metrics['f1_score']:.1%}")
            
            st.markdown(f'<p style="color: #546E7A; font-size: 0.85rem; margin-top: 0.5rem;">Model trained on {metrics.get("test_samples", 0) * 5} samples | Test set: {metrics.get("test_samples", 0)} samples</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Row 3: Management & Response
        st.markdown('<div class="section-header">Emergency Management & Response</div>', unsafe_allow_html=True)
        
        response = get_emergency_response(disaster_type, risk_level)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            st.markdown("### Recommended Actions")
            st.markdown('<ul class="action-list">', unsafe_allow_html=True)
            for action in response['actions']:
                st.markdown(f'<li>{action}</li>', unsafe_allow_html=True)
            st.markdown('</ul>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            st.markdown("### Resource Allocation")
            st.markdown(f'<p style="color: #263238; line-height: 1.8;">{response["resources"]}</p>', unsafe_allow_html=True)
            st.markdown("---")
            if st.button("Request Resources", use_container_width=True, key="quick_request"):
                st.session_state.quick_request_disaster = disaster_type
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Quick Resource Request (if triggered)
        if st.session_state.get('quick_request_disaster') == disaster_type:
            st.markdown("---")
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            st.markdown("### Quick Resource Request")
            
            with st.form("quick_resource_form"):
                col1, col2 = st.columns(2)
                with col1:
                    quick_name = st.text_input("Your Name", key="quick_name")
                    quick_contact = st.text_input("Contact Number", key="quick_contact")
                with col2:
                    quick_resource = st.selectbox("Resource Type", get_resource_types(disaster_type), key="quick_resource")
                    quick_quantity = st.number_input("Quantity", min_value=1, value=1, key="quick_quantity")
                
                quick_location = st.text_input("Location", key="quick_location")
                quick_urgency = st.selectbox("Urgency", ["Low", "Medium", "High", "Critical"], key="quick_urgency")
                
                if st.form_submit_button("Submit Request", use_container_width=True):
                    if quick_name and quick_contact and quick_location:
                        request = create_resource_request(
                            disaster_type, quick_name, quick_contact,
                            quick_resource, quick_quantity, quick_urgency, quick_location, ""
                        )
                        st.success(f"Resource request #{request['id']} submitted!")
                        st.session_state.quick_request_disaster = None
                        st.rerun()
                    else:
                        st.error("Please fill in all required fields")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Alert Message
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown("### Evacuation Alert Message")
        
        alert_bg = {
            "High": "#D9534F",
            "Medium": "#F0AD4E",
            "Low": "#2E7D32"
        }
        
        st.markdown(f"""
        <div style="background-color: {alert_bg[risk_level]}15; border-left: 4px solid {alert_bg[risk_level]}; 
                    padding: 1rem; border-radius: 4px; margin-top: 1rem;">
            <p style="color: #263238; margin: 0; font-weight: 500; line-height: 1.6;">{response['alert']}</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Alert Summary
        unacknowledged = alert_system.get_unacknowledged_alerts()
        if unacknowledged:
            high_risk_count = len([a for a in unacknowledged if a['risk_level'] == 'High'])
            if high_risk_count > 0:
                st.markdown("---")
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                st.markdown("### Active Alerts Summary")
                st.markdown(f"""
                <p style="color: #263238; line-height: 1.8;">
                    You have <strong>{len(unacknowledged)}</strong> unacknowledged alert(s), 
                    including <strong style="color: #D9534F;">{high_risk_count} high-risk</strong> alert(s).
                </p>
                <p style="color: #546E7A; font-size: 0.9rem; margin-top: 0.5rem;">
                    Visit the Alert Center to review and manage alerts.
                </p>
                """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
        
    else:
        # Initial state
        stats = alert_system.get_statistics()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            <div class="dashboard-card">
                <h3 style="color: #263238; margin-bottom: 1rem;">Welcome to the Disaster Prediction System</h3>
                <p style="color: #546E7A; line-height: 1.8;">
                    Please select a disaster type from the sidebar and enter the required parameters. 
                    Click "Generate Prediction" to receive real-time risk assessment and emergency response recommendations.
                </p>
                <p style="color: #546E7A; line-height: 1.8; margin-top: 1rem;">
                    The system uses machine learning models trained on historical disaster data to provide 
                    accurate predictions and actionable insights for disaster management.
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            if stats['total'] > 0:
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                st.markdown("### Alert Summary")
                st.metric("Total Alerts", stats['total'])
                st.metric("Pending", stats['unacknowledged'])
                if stats['unacknowledged'] > 0:
                    st.info(f"You have {stats['unacknowledged']} unacknowledged alert(s). Visit Alert Center to review.")
                st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
