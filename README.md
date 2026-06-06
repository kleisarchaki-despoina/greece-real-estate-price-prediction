# Real Estate Price Analysis and Prediction in Greece

This repository features a production-grade **Supervised Machine Learning** pipeline designed to analyze and predict real estate transaction values in Greece using property market data. 

The project implements a complete data science workflow, utilizing **Linear Regression** for continuous price estimation and **Logistic Regression** for binary property value classification (High vs. Low Value).

## Advanced Technical Implementations

- **Data Engineering & Preprocessing:** Engineered a clean robust pipeline handling missing values (`NaN`), structural pricing outliers, and temporal features (converting building production years into accurate property age profiles).
- **Feature Preprocessing Pipeline:** Applied **One-Hot Encoding** to categorical property classifications and structured scaling configurations using numerical standardizers (`StandardScaler`).
- **Parametric Regression Modeling:** Trained and optimized a multi-variable **Linear Regression** model utilizing an 80/20 train/test split setup.
- **Statistical Metric Evaluation:** Validated performance using strict regression metrics: Mean Absolute Error (**MAE**), Mean Squared Error (**MSE**), and the **$R^2$ Coefficient of Determination**.
- **Economic Coefficient Analysis:** Extracted and mapped model coefficients to evaluate the financial weight and elasticity of underlying features (e.g., Living Area, Zone Price) on real estate valuation.
- **Binary Classification Extension:** Formulated a binary value threshold to train, test, and map transaction categorization boundaries via **Logistic Regression**, evaluated thoroughly via **Confusion Matrix** analytics.

## Strategic Business & Data Insights

- **Primary Valuation Drivers:** Coefficient evaluation mathematically proves that **Living Area (Square Meters)** and **Zone Price (Τιμή Ζώνης)** dominate the pricing mechanics, showing the strongest positive correlation with the final transaction values.
- **Classification Performance:** The Logistic Regression classifier achieved symmetric and balanced generalization across both valuation thresholds, yielding a **73% Recall for Low-Value** properties and a **71% Recall for High-Value** properties. This confirms a highly reliable linear decision boundary for threshold segmentation.

## Repository Structure

- `greece_real_estate_predictive_modeling.ipynb` - The primary production Jupyter Notebook containing the full data engineering, statistical modeling, and evaluation loops.

## Tech Stack & Libraries
- **Language:** Python
- **Machine Learning Framework:** Scikit-Learn
- **Data Engineering & Analytics:** Pandas, NumPy
- **Data Visualization Frameworks:** Seaborn, Matplotlib

## License
This project is licensed under the MIT License - see the LICENSE file for details.
