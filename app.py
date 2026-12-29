import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="Blood Cell Anomaly Detection",
    page_icon="🩸",
    layout="wide"
)

# Custom CSS for a clean look
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stMetric {background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);}
    </style>
""", unsafe_allow_html=True)

# 1. Load & Preprocess Data (Cached)
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv('blood_cell_anomaly_detection.csv')
    # Drop target leakage & metadata columns (same as notebook)
    cols_to_drop = [
        'cell_id', 'disease_category', 'cell_type', 'dataset_source',
        'microscope_model', 'staining_protocol', 'cytodiffusion_anomaly_score',
        'cytodiffusion_classification_confidence', 'labeller_confidence_score'
    ]
    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # Encode categorical features
    df_clean['patient_sex'] = df_clean['patient_sex'].map({'M': 0, 'F': 1})
    df_clean['patient_age_group'] = df_clean['patient_age_group'].map({'Pediatric': 0, 'Adult': 1, 'Elderly': 2})
    return df, df_clean

# 2. Train Models (Cached)
@st.cache_resource
def train_models(df_clean):
    X = df_clean.drop(columns=['anomaly_label'])
    y = df_clean['anomaly_label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
        trained_models[name] = model
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "Confusion Matrix": confusion_matrix(y_test, y_pred)
        })
        
    return trained_models, scaler, pd.DataFrame(results), X.columns, X.describe()

# Load Data & Models
try:
    raw_df, df_clean = load_and_clean_data()
    trained_models, scaler, metrics_df, feature_names, stats = train_models(df_clean)
except FileNotFoundError:
    st.error("⚠️ ملف `blood_cell_anomaly_detection.csv` مش موجود جنب `app.py`. ارفعوه على GitHub الأول!")
    st.stop()

# Header
st.title("🩸 Blood Cell Anomaly Detection")
st.markdown("**Machine Learning Classification Project** — Classifying blood cells as **Normal (0)** or **Abnormal (1)**[cite: 1].")

# Sidebar - Team Info
with st.sidebar:
    st.header("👥 Project Team")
    st.markdown("""
    - **Member 1:** [اكتبي اسمك هنا]
    - **Member 2:** [اسم زميلتك/زميلك]
    - **Member 3:** [اسم زميلتك/زميلك]
    """)
    st.divider()
    st.info("Dataset Source: [Kaggle - Blood Cell Anomaly Detection 2025](https://www.kaggle.com/datasets/alitaqishah/blood-cell-anomaly-detection-2025)[cite: 1]")

# Tabs
tab1, tab2, tab3 = st.tabs(["📊 Data & EDA", "🤖 Model Comparison", "🔍 Live Prediction"])

# ================= TAB 1: EDA =================
with tab1:
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples", f"{df_clean.shape[0]:,}")
    c2.metric("Features Used", f"{df_clean.shape[1] - 1}")
    c3.metric("Normal Cells (0)", f"{(df_clean['anomaly_label']==0).sum():,}")
    c4.metric("Abnormal Cells (1)", f"{(df_clean['anomaly_label']==1).sum():,}")
    
    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.markdown("#### Target Distribution")
        target_counts = df_clean['anomaly_label'].value_counts().reset_index()
        target_counts.columns = ['Class', 'Count']
        target_counts['Label'] = target_counts['Class'].map({0: 'Normal (0)', 1: 'Abnormal (1)'})
        fig_bar = px.bar(target_counts, x='Label', y='Count', color='Label', 
                         color_discrete_map={'Normal (0)': '#2ecc71', 'Abnormal (1)': '#e74c3c'})
        st.plotly_chart(fig_bar, use_container_width=True)
        
    with col_b:
        st.markdown("#### Sample Cleaned Data")
        st.dataframe(df_clean.head(8), use_container_width=True)
        
    st.markdown("#### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(df_clean.corr(), cmap='coolwarm', annot=False, ax=ax)
    st.pyplot(fig)

# ================= TAB 2: MODEL COMPARISON =================
with tab2:
    st.subheader("Performance Metrics Comparison")
    display_df = metrics_df.drop(columns=['Confusion Matrix']).style.format({
        "Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1-Score": "{:.2%}"
    })
    st.dataframe(display_df, use_container_width=True)
    
    # Bar chart comparison
    melted = metrics_df.drop(columns=['Confusion Matrix']).melt(id_vars='Model', var_name='Metric', value_name='Score')
    fig_comp = px.bar(melted, x='Model', y='Score', color='Metric', barmode='group', range_y=[0, 1.05])
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.markdown("#### Confusion Matrices")
    cm_cols = st.columns(3)
    for idx, row in metrics_df.iterrows():
        with cm_cols[idx]:
            fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
            sns.heatmap(row['Confusion Matrix'], annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                        xticklabels=['Normal', 'Abnormal'], yticklabels=['Normal', 'Abnormal'])
            ax_cm.set_title(row['Model'])
            ax_cm.set_xlabel('Predicted')
            ax_cm.set_ylabel('Actual')
            st.pyplot(fig_cm)

# ================= TAB 3: LIVE PREDICTION =================
with tab3:
    st.subheader("Predict a Single Blood Cell")
    selected_model_name = st.selectbox("Choose Model:", list(trained_models.keys()))
    
    st.markdown("Adjust the cell & patient parameters below:")
    input_data = {}
    cols = st.columns(3)
    
    for i, feat in enumerate(feature_names):
        with cols[i % 3]:
            if feat == 'patient_sex':
                val = st.selectbox("Patient Sex", options=[("Male", 0), ("Female", 1)], format_func=lambda x: x[0])
                input_data[feat] = val[1]
            elif feat == 'patient_age_group':
                val = st.selectbox("Age Group", options=[("Pediatric", 0), ("Adult", 1), ("Elderly", 2)], format_func=lambda x: x[0])
                input_data[feat] = val[1]
            else:
                min_v = float(stats.loc['min', feat])
                max_v = float(stats.loc['max', feat])
                mean_v = float(stats.loc['mean', feat])
                input_data[feat] = st.number_input(feat, min_value=min_v, max_value=max_v, value=mean_v)
                
    if st.button("🚀 Predict Anomaly", type="primary", use_container_width=True):
        input_df = pd.DataFrame([input_data])
        model = trained_models[selected_model_name]
        
        if selected_model_name == "Logistic Regression":
            input_scaled = scaler.transform(input_df)
            pred = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0]
        else:
            pred = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0]
            
        st.divider()
        if pred == 0:
            st.success(f"### ✅ Result: **Normal Cell (0)** — Confidence: **{prob[0]*100:.1f}%**")
        else:
            st.error(f"### ⚠️ Result: **Abnormal Cell (1)** — Confidence: **{prob[1]*100:.1f}%**")
