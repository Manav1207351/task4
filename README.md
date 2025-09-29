# Decision Trees & Random Forests - Heart Disease Analysis

A comprehensive machine learning implementation for classification and regression tasks using Decision Trees and Random Forests.

## Features

✅ **Decision Tree Implementation**: Both Classification and Regression  
✅ **Random Forest Implementation**: Ensemble learning with comparison metrics  
✅ **Overfitting Analysis**: Validation curves with depth control  
✅ **Cross-Validation**: 5-fold CV for robust model evaluation  
✅ **Tree Visualization**: Graphviz integration with matplotlib fallback  
✅ **Feature Importance**: Automated feature analysis  
✅ **Comprehensive Metrics**: Accuracy, F1, Precision, R², MAE, RMSE  

## Dataset

- **File**: `heart.csv`
- **Task**: Regression analysis on heart disease data
- **Target**: `target` column
- **Features**: Multiple numerical and categorical features

## Results

### Model Performance
- **Decision Tree R²**: 0.941
- **Random Forest R²**: 0.935
- **Cross-Validation**: ~90.2% accuracy

### Generated Outputs
- `metrics.json`: Complete performance metrics
- `residuals.png`: Residual analysis plots
- `tree.dot`: Decision tree visualization
- `validation_curve.png`: Overfitting analysis

## Usage

```bash
python main.py
```

### Optional Parameters
```bash
python main.py --task classification --target your_column --cv 10
```

## Requirements

- Python 3.8+
- scikit-learn
- pandas
- numpy
- matplotlib
- graphviz (optional, for tree visualization)

## Project Structure

```
Task5/
├── main.py           # Main implementation
├── heart.csv         # Dataset
├── outputs/          # Generated results
│   └── run_*/
│       ├── metrics.json
│       ├── residuals.png
│       └── tree.dot
└── README.md         # This file
```

## Implementation Highlights

1. **Automated Task Detection**: Automatically detects classification vs regression
2. **Robust Preprocessing**: Handles numerical and categorical features
3. **Overfitting Prevention**: Validation curves for optimal depth selection
4. **Comprehensive Evaluation**: Multiple metrics and visualization
5. **Error Handling**: Graceful fallbacks for optional dependencies

## Author

Manav Mule - Machine Learning Implementation