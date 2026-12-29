# 🩸 Blood Cell Anomaly Detection

A Machine Learning classification project built to classify blood cells into **Normal (0)** or **Abnormal (1)** based on morphological and blood-count features[cite: 1].

## 📌 Project Workflow
1. **Data Quality Check:** Verified missing values and duplicates (0 found)[cite: 1].
2. **Feature Selection:** Dropped ID, metadata, and target-leakage columns (`disease_category`, `cytodiffusion_anomaly_score`, etc.)[cite: 1].
3. **Encoding:** Ordinal encoding for `patient_age_group` and binary mapping for `patient_sex`[cite: 1].
4. **Model Training & Evaluation:** Compared **Random Forest**, **Decision Tree**, and **Logistic Regression**[cite: 1].
5. **Deployment:** Interactive web app built with **Streamlit**.

## 📊 Dataset
- Source: [Kaggle - Blood Cell Anomaly Detection 2025](https://www.kaggle.com/datasets/alitaqishah/blood-cell-anomaly-detection-2025)[cite: 1]
- Shape: 5,880 rows × 36 columns[cite: 1]

## 🚀 Live App
https://unimachine-teammm.streamlit.app/

## 👥 Team Members
- AlZahraa Mohamed Aldeeb
- Menna Allah Youssef
- Ahmed Tharwat
- Mohamed Hamed
