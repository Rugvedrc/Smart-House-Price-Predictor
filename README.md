# Smart House Price Predictor: XGBoost, SHAP and Flask

<!-- overview -->
**An explainable house price prediction web app** for an Indian housing dataset. XGBoost reaches R² 0.876 and SHAP waterfall charts explain each estimate. [Live demo](https://smart-house-price-predictor.onrender.com/)

<!-- /overview -->

An end-to-end machine learning web application that predicts house prices with intelligent explanations using SHAP (SHapley Additive exPlanations). Built with Flask, XGBoost, and interactive visualizations.

## 🌟 Key Features

### 🧠 **Intelligent Prediction Engine**
- **Multiple ML Models**: Comparative analysis of 5 different algorithms (Linear Regression, Ridge, Lasso, Random Forest, XGBoost)
- **Best Model Selection**: XGBoost chosen based on rigorous performance metrics
- **Explainable AI**: SHAP-powered explanations for every prediction
- **Feature Engineering**: 18 carefully crafted features including location, condition, and derived metrics

### 🎯 **Interactive Web Interface**
- **Real-time Predictions**: Instant price estimates with comprehensive input validation
- **Visual Explanations**: Dynamic waterfall charts showing how each feature impacts the final price
- **User-friendly Design**: Clean, responsive interface with intuitive form inputs
- **Model Performance Dashboard**: Detailed metrics comparison with interactive charts

### 📊 **Advanced Analytics**
- **SHAP Integration**: Understand exactly why the model made each prediction
- **Feature Impact Analysis**: See which property characteristics drive price changes
- **Outlier Detection**: Robust IQR-based data cleaning for reliable predictions
- **Comprehensive Metrics**: R², RMSE, MAE evaluation across all models

## 🚀 Live Demo

**Try it now**: [House Price Predictor](https://smart-house-price-predictor.onrender.com/)

## 📋 Technical Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Backend** | Flask, Python 3.8+ | Web framework & API |
| **ML Models** | XGBoost, Scikit-learn | Prediction algorithms |
| **Explainability** | SHAP | Model interpretability |
| **Data Processing** | Pandas, NumPy | Data manipulation |
| **Visualization** | Matplotlib, Seaborn | Charts & plots |
| **Frontend** | HTML5, CSS3, Bootstrap | User interface |
| **Deployment** | Render | Cloud hosting |

## 🎯 Model Performance

| Model | R² | RMSE | MAE |
|---|---|---|---|
| **XGBoost (selected)** | **0.8761** | **72,014** | **50,470** |
| Random Forest | 0.8680 | 74,325 | 51,649 |
| Linear Regression | 0.7181 | 108,627 | 82,911 |
| Lasso Regression | 0.7181 | 108,627 | 82,911 |
| Ridge Regression | 0.7181 | 108,627 | 82,912 |

Source: [model_metrics.csv](model_metrics.csv).

## 🏗️ Project Architecture

```
house-price-predictor/
├── 📊 data_preprocessing.ipynb    # Complete ML pipeline
├── 🧠 predictor.py               # Prediction engine with SHAP
├── 🌐 app.py                     # Flask web application
├── 📁 models/
│   ├── best_model.pkl           # Trained XGBoost model
│   └── scaler.pkl               # Feature scaler
├── 📁 templates/
│   ├── index.html               # Main prediction interface
│   └── metrics.html             # Model performance dashboard
├── 📁 static/
│   └── images/                  # Generated visualizations
├── 📄 model_metrics.csv         # Performance comparison
└── 📖 README.md                 # This file
```

## 🚀 Quick Start

### 1. **Clone & Setup**
```bash
git clone https://github.com/Rugvedrc/Smart-House-Price-Predictor.git
cd Smart-House-Price-Predictor
pip install -r requirements.txt
```

### 2. **Run the Application**
```bash
python app.py
```
Navigate to `http://localhost:5000` 🎉

### 3. **Make Predictions**
Fill in the property details and get instant predictions with explanations!

## 🔧 Installation & Dependencies

```bash
pip install pandas numpy scikit-learn xgboost flask shap matplotlib seaborn joblib
```

## 💡 How It Works

### 1. **Data Preprocessing**
- **Feature Engineering**: Created house age, renovation status, and total area
- **Outlier Removal**: IQR method for robust data cleaning
- **Scaling**: StandardScaler for optimal model performance

### 2. **Model Training**
- **Cross-validation**: Rigorous model comparison
- **Hyperparameter Tuning**: Optimized XGBoost parameters
- **Feature Selection**: 18 most predictive features

### 3. **Prediction Pipeline**
- **Input Validation**: Comprehensive error handling
- **SHAP Analysis**: Generate feature importance explanations
- **Visualization**: Dynamic waterfall charts

## 📈 Key Features Explained

### 🏡 **Property Features**
- **Physical**: Bedrooms, bathrooms, floors, living area
- **Location**: Latitude, longitude, airport distance
- **Quality**: Construction grade, house condition
- **Amenities**: Waterfront, views, nearby schools

### 🎯 **Derived Features**
- **House Age**: Current year - built year
- **Renovation Status**: Binary flag for recent updates
- **Total Area**: Living area + basement area

## 🎨 Visualization Highlights

### 📊 **Model Comparison Dashboard**
- Interactive R² score comparison
- RMSE and MAE error metrics
- Performance visualization charts

### 🌊 **SHAP Waterfall Charts**
- Feature contribution breakdown
- Visual explanation of predictions
- User-friendly impact descriptions

## 🛠️ Advanced Features

### 🔍 **Explainable AI**
```python
# Generate human-readable explanations
def get_impact_explanation(feature_name, impact_value, feature_value):
    # Convert technical features to user-friendly explanations
    return explanations[feature_name]['positive' if impact_value > 0 else 'negative']
```

### 📈 **Model Metrics Tracking**
```python
# Comprehensive model evaluation
def evaluate_model(model, name):
    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    return {"Model": name, "R2 Score": r2, "RMSE": rmse, "MAE": mae}
```

## 📊 Sample Prediction

```python
sample_input = {
    'number of bedrooms': 4.0,
    'number of bathrooms': 2.5,
    'lot area': 5000.0,
    'house_age': 25,
    'was_renovated': 1,
    'total_area': 2200.0
    # ... more features
}

predicted_price, explanation, chart = predict_with_explain(sample_input)
```

## 🚀 Deployment

### **Production Ready**
- Environment variable configuration
- Error handling and logging
- Scalable architecture
- Cloud deployment ready (Render/Heroku)

### **Performance Optimized**
- Efficient model loading
- Caching mechanisms
- Optimized static assets

## 📜 Future Enhancements

### 🎯 **Technical Roadmap**
- [ ] **Deep Learning Models**: Neural network integration
- [ ] **Real-time Data**: Live market data feeds
- [ ] **API Development**: RESTful API for third-party integration
- [ ] **Mobile App**: React Native companion app

### 📊 **Business Features**
- [ ] **Market Trends**: Historical price analysis
- [ ] **Investment ROI**: Return on investment calculator
- [ ] **Comparison Tool**: Multiple property comparison
- [ ] **Alerts System**: Price change notifications

## FAQ

### Which model performs best?

XGBoost (R² 0.8761, RMSE 72,014, MAE 50,470), according to [model_metrics.csv](model_metrics.csv).

### How are predictions explained?

SHAP values show how each feature raises or lowers the price.

## Author

Built by **[Rugved Rajesh Chandekar](https://rugved.me/)** ([@Rugvedrc](https://github.com/Rugvedrc)), AI/ML and backend engineer in Bengaluru, India.

[Website](https://rugved.me/) · [LinkedIn](https://linkedin.com/in/rugvedchandekar) · [Google Scholar](https://scholar.google.co.in/citations?user=ujRXbHoAAAAJ&hl=en) · [ORCID](https://orcid.org/0009-0009-4584-0541)
