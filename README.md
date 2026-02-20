# Breast Cancer Prediction System

A comprehensive machine learning system for predicting breast cancer diagnosis using structured medical data. This project includes both a Jupyter Notebook for analysis and a Streamlit web application for interactive predictions.

## Overview

This system predicts whether a breast cancer tumor is **benign** (non-cancerous) or **malignant** (cancerous) using 4 different classification algorithms:

- **Logistic Regression** (Best: 98.25% accuracy)
- **Support Vector Machine** (98.25% accuracy)
- **Random Forest** (95.61% accuracy)
- **XGBoost** (95.61% accuracy)

## Dataset

- **Source**: UCI Machine Learning Repository (Breast Cancer Wisconsin Dataset)
- **Total Samples**: 569 patients
- **Features**: 30 computed from digitized images of fine needle aspirate (FNA)
- **Class Distribution**: 62.7% Benign, 37.3% Malignant
- **Train-Test Split**: 80-20 (stratified)

### Feature Categories

1. **Mean Features** (10): mean radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension

2. **Standard Error Features** (10): radius error, texture error, perimeter error, area error, smoothness error, compactness error, concavity error, concave points error, symmetry error, fractal dimension error

3. **Worst Features** (10): worst radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension

## Quick Start

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

1. **Clone/Navigate to the project directory**:
```bash
cd "c:\projects\Disease Prediction system"
```

2. **Create a virtual environment (optional but recommended)**:
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Applications

#### Option 1: Streamlit Web Interface (Recommended for Predictions)

```bash
streamlit run streamlit_app.py
```

This will open a web browser at `http://localhost:8501` with the interactive dashboard.

#### Option 2: Jupyter Notebook (For Analysis & Training)

```bash
jupyter notebook Breast_Cancer_Prediction.ipynb
```

## Streamlit App Features

### 1. Home Page
- System overview and introduction
- Model performance summary
- Dataset information
- Feature categories

### 2. Single Prediction
- **Input patient data** through an intuitive interface
- **3 tabs for different feature groups**:
  - Mean Features
  - Standard Error Features
  - Worst Features
- **Quick Input tab**: Load random samples from the dataset
- **Real-time predictions** with confidence scores
- **Visual representations**: Gauge chart and probability pie chart
- **Clinical recommendations** based on predictions

### 3. Batch Predictions
- Upload CSV files with multiple patient records
- Get predictions for entire datasets
- Download results as CSV
- Visualization of prediction distributions
- Confidence analysis

### 4. Model Analytics
- Compare model performance metrics
- View detailed performance statistics
- Model recommendations
- Feature importance insights
- Dataset summary

## Model Performance

| Model | Accuracy | ROC-AUC | Sensitivity | Specificity |
|-------|----------|---------|-------------|------------|
| Logistic Regression | **98.25%** | **0.9954** | 98.61% | 97.62% |
| SVM | **98.25%** | 0.9950 | 98.61% | 97.62% |
| Random Forest | 95.61% | 0.9937 | 92.86% | 92.86% |
| XGBoost | 95.61% | 0.9901 | 97.22% | 90.48% |

## Usage Examples

### Making Single Predictions

1. Open the Streamlit app
2. Navigate to "Single Prediction"
3. Select desired model (default: Logistic Regression)
4. Enter patient data across the tabs
5. Click "Make Prediction"
6. View results with confidence scores and clinical recommendations

### Batch Processing

1. Prepare a CSV file with 30 columns (matching feature names)
2. Navigate to "Batch Predictions"
3. Upload your CSV file
4. Select model for batch prediction
5. View results and download predictions

### Accessing Analysis Notebook

The Jupyter notebook provides:
- Data exploration and visualization
- Model training and evaluation
- Confusion matrices
- ROC curves
- Feature importance analysis
- Cross-validation results

## Key Findings

1. **High Model Performance**: All models exceed 95% accuracy
2. **Low False Negatives**: Critical for medical diagnosis (>92% sensitivity)
3. **Strong Discrimination**: ROC-AUC scores > 0.99
4. **Important Features**: 
   - Worst radius
   - Worst area
   - Worst concave points
   - Mean concave points

## Important Disclaimers

- **Educational Purpose**: This system is built for research and educational purposes
- **Not a Medical Device**: Not approved for clinical diagnosis
- **Professional Consultation**: Medical decisions must involve qualified healthcare professionals
- **Data Privacy**: Always handle patient data in compliance with HIPAA and other regulations

## Project Structure

```
Disease Prediction system/
├── Breast_Cancer_Prediction.ipynb    # Jupyter notebook with full analysis
├── streamlit_app.py                   # Streamlit web application
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Configuration

### Streamlit Configuration

You can customize the Streamlit app by creating a `.streamlit/config.toml` file:

```toml
[theme]
primaryColor = "#FF6B6B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"

[client]
showErrorDetails = true
```

## Technologies Used

- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn, XGBoost
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Web Framework**: Streamlit
- **Analysis**: Jupyter Notebook

## Contributing

Feel free to fork, modify, and improve this project. Some potential enhancements:

- Add more disease datasets
- Implement ensemble methods
- Add SHAP explainability
- Deploy as production API
- Add user authentication

## Support

For questions or issues, please refer to:
- Streamlit documentation: https://docs.streamlit.io
- Scikit-learn documentation: https://scikit-learn.org
- XGBoost documentation: https://xgboost.readthedocs.io

## License

This project uses publicly available data from the UCI Machine Learning Repository.

---

**Built with Streamlit and Machine Learning**

*Last Updated: February 2026*
