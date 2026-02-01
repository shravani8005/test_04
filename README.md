## Project Title
Diabetes Prediction Using Supervised Machine Learning Algorithms

## Problem Statement
The objective of this project is to predict whether a patient has diabetes based on various medical attributes. This is a supervised machine learning classification problem.

## Dataset Description
The dataset used in this project is a diabetes dataset containing medical information of patients.  
The dataset consists of 768 records and 9 attributes.

### Features:
- Pregnancies  
- Glucose  
- BloodPressure  
- SkinThickness  
- Insulin  
- BMI  
- DiabetesPedigreeFunction  
- Age  

### Target Variable:
- Outcome  
  - 0 → No Diabetes  
  - 1 → Diabetes  

## Data Cleaning and Preprocessing
The following preprocessing steps were performed before applying machine learning models:

- Handled missing and invalid values by replacing medically invalid zero values with the median.
- Removed duplicate records from the dataset.
- Detected outliers using boxplot visualization.
- Applied feature scaling using StandardScaler.
- Split the dataset into training and testing sets (80% training, 20% testing).

## Algorithms Used and Accuracy Results
The following supervised machine learning algorithms were implemented along with their accuracy scores:

1. **Logistic Regression**  
   - Accuracy: **75.32%**

2. **Decision Tree**  
   - Accuracy: **71.43%**

3. **Random Forest**  
   - Accuracy: **75.97%**

4. **K-Nearest Neighbors (KNN)**  
   - Accuracy: **73.38%**

5. **Support Vector Machine (SVM)**  
   - Accuracy: **74.68%**

## Evaluation Metrics and Results
Since this is a classification problem, the models were evaluated using the following metrics:

- Accuracy  
- Precision  
- Recall  
- F1-Score  

### Model Performance Comparison

| Model               | Accuracy | Precision | Recall | F1 Score |
|--------------------|----------|-----------|--------|----------|
| Logistic Regression | 0.7532 | 0.6667 | 0.6182 | 0.6415 |
| Decision Tree       | 0.7143 | 0.5902 | 0.6545 | 0.6207 |
| Random Forest       | 0.7597 | 0.6607 | 0.6727 | 0.6667 |
| KNN                 | 0.7338 | 0.6129 | 0.6909 | 0.6496 |
| SVM                 | 0.7468 | 0.6667 | 0.5818 | 0.6214 |

## Conclusion
Among all the implemented models, Random Forest achieved the highest accuracy and F1-score. This shows that ensemble learning methods perform better for this dataset. Proper data preprocessing and feature scaling significantly improved the overall model performance.
