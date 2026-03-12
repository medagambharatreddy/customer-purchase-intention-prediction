# Customer Purchase Intention Prediction

## Project Overview
This project predicts whether a customer will make a purchase based on their online browsing session behavior. The goal is to help businesses improve marketing strategies and target potential buyers more effectively.

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- SMOTE
- Streamlit

## Dataset
The dataset contains information about customer browsing sessions such as:
- Administrative pages visited
- Product related pages
- Bounce rate
- Exit rate
- Page value
- Visitor type
- Month of visit

Target variable:
- Revenue (Purchase or No Purchase)

## Machine Learning Pipeline

### 1 Data Preprocessing
- Handled categorical features
- One-Hot Encoding applied to Month feature

### 2 Feature Engineering
Created a binary feature:
- ReturningVisitor (1 if returning visitor, else 0)

### 3 Handling Class Imbalance
Applied **SMOTE** to balance the dataset.

### 4 Feature Selection
Used **SelectKBest with Chi-Square test** to select the top 10 most important features.

### 5 Model Training
Trained multiple machine learning models:
- Support Vector Machine (SVM)
- Random Forest
- Decision Tree
- K-Nearest Neighbors
- Ridge Classifier
- Naive Bayes

### 6 Model Evaluation
Models were evaluated using **ROC-AUC score with cross-validation**.

### Best Model
Random Forest performed best.

Best Parameters:
- n_estimators = 300
- max_depth = 20
- min_samples_split = 2
- min_samples_leaf = 1

Test ROC-AUC Score:
0.90+

## Deployment
The trained model is deployed using **Streamlit** for real-time prediction.

Users can input session details and get a prediction on whether the customer is likely to make a purchase.

## Project Structure
