# 🩺 Breast Cancer Prediction Using Machine Learning

A machine learning project that predicts whether a breast tumor is **Benign** or **Malignant** using the Breast Cancer Wisconsin dataset.

This project covers the complete machine learning workflow, including **data preprocessing, exploratory data analysis, feature selection, model training, model comparison, evaluation, and deployment using Streamlit**.

---

## 📸 Project Demo

### 🏠 Home Page

![Home Page](images/home.png)

### 📝 Filled Input Form

![Filled Form 1](images/filled_form%281%29.png)

![Filled Form 2](images/filled_form%282%29.png)

### 🔍 Prediction Results

![Result 1](images/result%281%29.png)

![Result 2](images/result%282%29.png)

---

## 📌 Project Overview

The objective of this project is to develop a machine learning model that classifies breast tumors as **Benign** or **Malignant** based on diagnostic measurements.

The dataset contains **569 tumor samples** with multiple diagnostic features. After preprocessing and feature analysis, the most important features were selected for the final prediction system.

Multiple classification algorithms were trained and evaluated, and **Logistic Regression achieved the highest test accuracy of 97.37%**.

---

## 🎯 Objectives

* Perform data cleaning and preprocessing
* Perform Exploratory Data Analysis (EDA)
* Analyze feature relationships
* Identify important features
* Train multiple classification models
* Compare model performance
* Select the best-performing model
* Build a prediction system using Streamlit

---

## 📊 Dataset

The project uses the **Breast Cancer Wisconsin dataset**.

The dataset contains diagnostic measurements related to:

* Radius
* Texture
* Perimeter
* Area
* Smoothness
* Compactness
* Concavity
* Concave Points
* Symmetry
* Fractal Dimension

### Target Variable

| Value | Diagnosis |
| ----- | --------- |
| `0`   | Benign    |
| `1`   | Malignant |

---

## 🧹 Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the dataset using Pandas
2. Removed unnecessary columns
3. Checked for missing values
4. Encoded the target variable
5. Split the data into training and testing sets
6. Applied feature scaling using `StandardScaler`
7. Selected important features

The final prediction system uses **10 selected features**.

---

## ⭐ Selected Features

The final model uses the following 10 features:

```text
texture_worst
radius_se
symmetry_worst
concave points_mean
concavity_worst
area_se
radius_worst
area_worst
concavity_mean
concave points_worst
```

These features were selected based on the feature-importance analysis performed using Logistic Regression.

---

## 🤖 Machine Learning Models

The following classification algorithms were trained and evaluated:

* Logistic Regression
* Decision Tree
* Random Forest
* Support Vector Machine (SVM)
* XGBoost

### 📈 Model Performance

| Model                   |   Accuracy |
| ----------------------- | ---------: |
| **Logistic Regression** | **97.37%** |
| Random Forest           |     96.49% |
| XGBoost                 |     96.49% |
| SVM                     |     95.61% |
| Decision Tree           |     93.86% |

### 🏆 Best Model

**Logistic Regression — 97.37% Test Accuracy**

Logistic Regression was selected as the final model because it achieved the highest test accuracy among the evaluated models.

---

## 🌐 Streamlit Application

The trained model was integrated into a **Streamlit web application**.

The application allows users to enter the required tumor measurements and generates a prediction along with the corresponding probabilities.

### Application Flow

```text
User Input
    ↓
Feature Scaling
    ↓
Trained Logistic Regression Model
    ↓
Prediction
    ↓
Benign / Malignant
```

---

## 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Seaborn**
* **Scikit-learn**
* **Joblib**
* **Streamlit**
* **Jupyter Notebook**

---

## 🗂️ Project Structure

```text
Breast_Cancer_Prediction/
│
├── images/
│   ├── home.png
│   ├── filled_form(1).png
│   ├── filled_form(2).png
│   ├── result(1).png
│   └── result(2).png
│
├── Breast Cancer Prediction.ipynb
├── Breast_Cancer.xls
├── app.py
├── breast_cancer_model_10features.pkl
├── scaler_10features.pkl
├── requirements.txt
└── README.md
```

---

## ▶️ Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/hariramagopalchavakula2006-max/Breast_Cancer_Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Breast_Cancer_Prediction
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

---

## 📈 Project Results

* **Dataset Samples:** 569
* **Selected Features:** 10
* **Models Evaluated:** 5
* **Best Model:** Logistic Regression
* **Test Accuracy:** **97.37%**

---

## 🚀 Future Improvements

* Hyperparameter tuning
* Cross-validation
* Advanced feature selection
* Model explainability
* Improved Streamlit interface
* Interactive visualizations
* Cloud deployment

---

## 👨‍💻 Author

**Hari Rama Gopal Chavakula**

This project demonstrates an end-to-end machine learning workflow from **data preprocessing and exploratory analysis to model development and Streamlit deployment**.
