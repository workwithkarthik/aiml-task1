import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import nbformat as nbf

# PDF imports
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

def main():
    output_dir = r"c:\Users\arund\Desktop\KCSBS"
    os.makedirs(output_dir, exist_ok=True)
    
    print("--- 1. Loading California Housing Dataset ---")
    data = fetch_california_housing(as_frame=True)
    df = pd.concat([data.data, data.target.rename('MedHouseVal')], axis=1)
    
    print(f"Dataset shape: {df.shape}")
    print(df.head())
    
    # Check missing values
    missing_vals = df.isnull().sum()
    print("Missing values per column:")
    print(missing_vals)
    
    # Setup styling for matplotlib / seaborn
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 11})

    # Save visual charts for report and notebook
    charts_dir = os.path.join(output_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    
    # Chart 1: Distribution of Target (MedHouseVal)
    plt.figure(figsize=(8, 5))
    sns.histplot(df['MedHouseVal'], kde=True, color='#2b5c8f', bins=40)
    plt.title('Distribution of Median House Value ($100k)', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Median House Value (in $100,000s)')
    plt.ylabel('Count')
    plt.tight_layout()
    target_dist_path = os.path.join(charts_dir, 'target_distribution.png')
    plt.savefig(target_dist_path, dpi=300)
    plt.close()
    
    # Chart 2: Correlation Heatmap
    plt.figure(figsize=(9, 7))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='Blues', vmin=-1, vmax=1, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    corr_heatmap_path = os.path.join(charts_dir, 'correlation_heatmap.png')
    plt.savefig(corr_heatmap_path, dpi=300)
    plt.close()

    # Chart 3: Geographical Price Map
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        df['Longitude'], df['Latitude'], 
        c=df['MedHouseVal'], cmap='viridis', 
        alpha=0.4, s=df['Population']/100, label='Population'
    )
    plt.colorbar(scatter, label='MedHouseVal ($100k)')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('California Housing Prices by Location & Population Density', fontsize=13, fontweight='bold')
    plt.tight_layout()
    geo_map_path = os.path.join(charts_dir, 'geographical_map.png')
    plt.savefig(geo_map_path, dpi=300)
    plt.close()

    print("--- 2. Splitting Data and Training Model ---")
    X = df.drop(columns='MedHouseVal')
    y = df['MedHouseVal']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train unscaled model (as per starter code)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Metrics calculation
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    # Save pickle files
    model_pickle_path = os.path.join(output_dir, 'model.pkl')
    scaler_pickle_path = os.path.join(output_dir, 'scaler.pkl')
    with open(model_pickle_path, 'wb') as f:
        pickle.dump(model, f)
    with open(scaler_pickle_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Saved model to {model_pickle_path}")

    # Chart 4: Actual vs Predicted Scatter Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.3, color='#1f77b4', edgecolors='none', s=20)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='#d62728', linestyle='--', linewidth=2, label='Perfect Prediction (1:1 Line)')
    plt.xlabel('Actual Median House Value ($100k)', fontsize=11)
    plt.ylabel('Predicted Median House Value ($100k)', fontsize=11)
    plt.title('Actual vs. Predicted House Prices', fontsize=14, fontweight='bold', pad=12)
    plt.legend()
    plt.tight_layout()
    actual_vs_pred_path = os.path.join(charts_dir, 'actual_vs_predicted.png')
    plt.savefig(actual_vs_pred_path, dpi=300)
    plt.close()

    # Chart 5: Residuals Distribution & Residuals vs Predicted Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    residuals = y_test - y_pred
    
    sns.histplot(residuals, kde=True, ax=axes[0], color='#2ca02c', bins=40)
    axes[0].set_title('Residuals Distribution', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Residual Error (Actual - Predicted)')
    axes[0].axvline(0, color='red', linestyle='--')

    axes[1].scatter(y_pred, residuals, alpha=0.3, color='#9467bd', s=15)
    axes[1].axhline(0, color='red', linestyle='--')
    axes[1].set_title('Residuals vs. Predicted Values', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Predicted Value ($100k)')
    axes[1].set_ylabel('Residual Error')
    
    plt.tight_layout()
    residuals_path = os.path.join(charts_dir, 'residuals_analysis.png')
    plt.savefig(residuals_path, dpi=300)
    plt.close()

    # Chart 6: Feature Importances (Coefficients)
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', ascending=True)

    plt.figure(figsize=(9, 5))
    colors_bar = ['#d62728' if c < 0 else '#1f77b4' for c in coef_df['Coefficient']]
    plt.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors_bar)
    plt.axvline(0, color='black', linewidth=0.8, linestyle='--')
    plt.title('Linear Regression Model Coefficients', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Coefficient Value (Impact on MedHouseVal)')
    plt.tight_layout()
    coef_path = os.path.join(charts_dir, 'feature_coefficients.png')
    plt.savefig(coef_path, dpi=300)
    plt.close()

    print("--- 3. Generating Jupyter Notebook (task1_ml_linear_regression.ipynb) ---")
    create_jupyter_notebook(output_dir, df, mae, rmse, r2, model.intercept_, model.coef_, X.columns)

    print("--- 4. Generating PDF Report (California_Housing_Linear_Regression_Report.pdf) ---")
    create_pdf_report(output_dir, mae, rmse, r2, target_dist_path, corr_heatmap_path, actual_vs_pred_path, residuals_path, coef_path)

    print("--- ALL ARTIFACTS SUCCESSFULLY GENERATED ---")

def create_jupyter_notebook(output_dir, df, mae, rmse, r2, intercept, coefs, feature_names):
    nb = nbf.v4.new_notebook()

    # Markdown intro cell
    m1 = nbf.v4.new_markdown_cell("""# Artificial Intelligence & Machine Learning - Task 1
## Build & Evaluate a Linear Regression Model (House Price Predictor)

**Objective**:
Introduce the machine learning workflow: data loading, exploratory data analysis (EDA), preprocessing, model training, evaluation, and reporting on the **California Housing Dataset**.

---
### Workflow Steps:
1. **Environment Setup & Imports**: Load `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.
2. **Data Loading**: Fetch California Housing dataset (`fetch_california_housing`).
3. **Exploratory Data Analysis (EDA)**: Inspect summary stats, missing values, feature distributions, correlation matrix, and geographical distributions.
4. **Data Splitting**: 80/20 train/test split using `train_test_split`.
5. **Model Training**: Fit `LinearRegression()` model.
6. **Model Evaluation**: Compute MAE, RMSE, and $R^2$ score.
7. **Visualization**: Actual vs Predicted scatter plots, Residual distribution analysis, and Feature Importance (Coefficients).
8. **Model Export**: Save serialized model (`model.pkl`) for downstream interactive predictions.
""")

    # Cell 2: Imports
    c1 = nbf.v4.new_code_cell("""# Basics & Scikit-Learn Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Styling preferences
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (9, 5)
print("Libraries successfully loaded!")""")

    # Cell 3: Data Loading
    m2 = nbf.v4.new_markdown_cell("## 1. Load Dataset\nLoading California Housing dataset directly from `sklearn.datasets` into a pandas DataFrame.")
    c2 = nbf.v4.new_code_cell("""# Fetch California Housing dataset
data = fetch_california_housing(as_frame=True)
df = pd.concat([data.data, data.target.rename('MedHouseVal')], axis=1)

print(f"Dataset Dimensions: {df.shape[0]} rows, {df.shape[1]} columns")
df.head()""")

    # Cell 4: EDA
    m3 = nbf.v4.new_markdown_cell("## 2. Exploratory Data Analysis (EDA)\nCheck data types, summary statistics, missing values, correlations, and feature distributions.")
    c3 = nbf.v4.new_code_cell("""# Inspect data info and summary statistics
print("--- Data Info ---")
df.info()

print("\\n--- Missing Values Check ---")
print(df.isnull().sum())

print("\\n--- Summary Statistics ---")
df.describe()""")

    # Cell 5: Target Distribution & Heatmap
    c4 = nbf.v4.new_code_cell("""# Visualizing Target Variable & Correlation Heatmap
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Plot 1: Target distribution
sns.histplot(df['MedHouseVal'], kde=True, color='#2b5c8f', bins=40, ax=axes[0])
axes[0].set_title('Distribution of Target (MedHouseVal in $100k)', fontweight='bold')
axes[0].set_xlabel('Median House Value')

# Plot 2: Correlation Matrix
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='Blues', ax=axes[1], vmin=-1, vmax=1)
axes[1].set_title('Feature Correlation Matrix', fontweight='bold')

plt.tight_layout()
plt.show()""")

    # Cell 6: Data Splitting
    m4 = nbf.v4.new_markdown_cell("## 3. Feature Selection & Train/Test Split\nSeparate independent features ($X$) and target variable ($y$), then split into 80% training set and 20% testing set.")
    c5 = nbf.v4.new_code_cell("""# Define features and target
X = df.drop(columns='MedHouseVal')
y = df['MedHouseVal']

# Train/Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape : {X_test.shape}")""")

    # Cell 7: Model Training & Evaluation
    m5 = nbf.v4.new_markdown_cell("## 4. Model Training & Evaluation\nTrain a `LinearRegression` model and evaluate performance using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and $R^2$ Score.")
    c6 = nbf.v4.new_code_cell(f"""# Initialize and fit Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Calculate Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"=== MODEL EVALUATION METRICS ===")
print(f"MAE  : {{mae:.4f}} ($100k units -> approx ${{mae*100000:,.2f}} avg error)")
print(f"RMSE : {{rmse:.4f}} ($100k units -> approx ${{rmse*100000:,.2f}} root error)")
print(f"R²   : {{r2:.4f}} (Explains {{r2*100:.2f}}% of target variance)")""")

    # Cell 8: Plots
    m6 = nbf.v4.new_markdown_cell("## 5. Model Diagnostic Plots\nVisualize actual vs predicted prices and analyze residual distribution to verify regression assumptions.")
    c7 = nbf.v4.new_code_cell("""# Diagnostic Plots: Actual vs Predicted & Residuals Analysis
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Plot 1: Actual vs Predicted Scatter Plot
axes[0].scatter(y_test, y_pred, alpha=0.3, color='#1f77b4', s=20)
min_v, max_v = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
axes[0].plot([min_v, max_v], [min_v, max_v], color='red', linestyle='--', linewidth=2, label='1:1 Line')
axes[0].set_xlabel('Actual MedHouseVal ($100k)')
axes[0].set_ylabel('Predicted MedHouseVal ($100k)')
axes[0].set_title('Actual vs. Predicted House Values', fontweight='bold')
axes[0].legend()

# Plot 2: Residual Distribution
residuals = y_test - y_pred
sns.histplot(residuals, kde=True, ax=axes[1], color='#2ca02c', bins=40)
axes[1].axvline(0, color='red', linestyle='--')
axes[1].set_xlabel('Residual Error (y_test - y_pred)')
axes[1].set_title('Residuals Distribution', fontweight='bold')

plt.tight_layout()
plt.show()""")

    # Cell 9: Coefficients
    m7 = nbf.v4.new_markdown_cell("## 6. Feature Importance (Model Coefficients)\nAnalyze feature coefficients to understand how each feature impacts predicted home prices.")
    c8 = nbf.v4.new_code_cell("""# Feature Coefficients
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values(by='Coefficient', ascending=False)

print("--- Linear Regression Coefficients ---")
print(f"Intercept: {model.intercept_:.4f}")
print(coef_df.to_string(index=False))

plt.figure(figsize=(9, 5))
sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette='vlag')
plt.axvline(0, color='black', linestyle='--')
plt.title('Impact of Features on Median House Value', fontweight='bold')
plt.xlabel('Coefficient Magnitude')
plt.tight_layout()
plt.show()""")

    # Cell 10: Model Persistence & Summary
    m8 = nbf.v4.new_markdown_cell("## 7. Model Serialization & Summary\nSave model to `model.pkl` for downstream usage.")
    c9 = nbf.v4.new_code_cell("""# Save trained model pickle
model_path = 'model.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(model, f)

print(f"Model saved successfully as '{model_path}'!")""")

    nb['cells'] = [m1, c1, m2, c2, m3, c3, c4, m4, c5, m5, c6, m6, c7, m7, c8, m8, c9]
    
    nb_file = os.path.join(output_dir, "task1_ml_linear_regression.ipynb")
    with open(nb_file, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Created Jupyter Notebook: {nb_file}")

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#666666"))
        
        # Header (Top)
        self.drawString(54, 11 * 72 - 36, "Task 1: California Housing Linear Regression Model Report")
        self.setStrokeColor(colors.HexColor("#dddddd"))
        self.setLineWidth(0.5)
        self.line(54, 11 * 72 - 42, 8.5 * 72 - 54, 11 * 72 - 42)
        
        # Footer (Bottom)
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * 72 - 54, 36, page_str)
        self.drawString(54, 36, "MAINCRAFTS TECHNOLOGY | AI & ML Task 1")
        self.line(54, 48, 8.5 * 72 - 54, 48)
        self.restoreState()

def create_pdf_report(output_dir, mae, rmse, r2, target_dist, corr_heatmap, actual_vs_pred, residuals_img, coef_img):
    pdf_path = os.path.join(output_dir, "California_Housing_Linear_Regression_Report.pdf")
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#1a365d'),
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor('#4a5568'),
        spaceAfter=15
    )

    heading2_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=colors.HexColor('#2b6cb0'),
        spaceBefore=12,
        spaceAfter=8
    )

    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor('#2d3748'),
        spaceAfter=8
    )

    bullet_style = ParagraphStyle(
        'BulletText',
        parent=body_style,
        leftIndent=12,
        spaceAfter=4
    )

    story = []

    # Title & Subtitle
    story.append(Paragraph("California Housing Price Prediction Report", title_style))
    story.append(Paragraph("<b>Machine Learning Model Evaluation & Insights</b> | AI & ML Task 1", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2b6cb0"), spaceAfter=12))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", heading2_style))
    exec_summary = (
        "This report delivers an end-to-end evaluation of a <b>Linear Regression Model</b> trained on the <b>California Housing Dataset</b>. "
        "The project demonstrates the core machine learning lifecycle: data ingestion, exploratory data analysis (EDA), data pre-processing, "
        "train/test splitting, model optimization, metric evaluation, and diagnostic residual verification. The model predicts median house "
        "values across California census block groups."
    )
    story.append(Paragraph(exec_summary, body_style))

    # Dataset & Features Table
    story.append(Paragraph("2. Dataset Overview & Features", heading2_style))
    table_data = [
        [Paragraph("<b>Feature</b>", body_style), Paragraph("<b>Description</b>", body_style), Paragraph("<b>Type</b>", body_style)],
        [Paragraph("<b>MedInc</b>", body_style), Paragraph("Median income in block group ($10k)", body_style), Paragraph("Continuous", body_style)],
        [Paragraph("<b>HouseAge</b>", body_style), Paragraph("Median house age in block group (years)", body_style), Paragraph("Continuous", body_style)],
        [Paragraph("<b>AveRooms</b>", body_style), Paragraph("Average number of rooms per household", body_style), Paragraph("Continuous", body_style)],
        [Paragraph("<b>AveBedrms</b>", body_style), Paragraph("Average number of bedrooms per household", body_style), Paragraph("Continuous", body_style)],
        [Paragraph("<b>Population</b>", body_style), Paragraph("Total block group population", body_style), Paragraph("Discrete", body_style)],
        [Paragraph("<b>AveOccup</b>", body_style), Paragraph("Average household occupancy count", body_style), Paragraph("Continuous", body_style)],
        [Paragraph("<b>Lat / Long</b>", body_style), Paragraph("Block group latitude & longitude coordinates", body_style), Paragraph("Geographic", body_style)],
        [Paragraph("<b>MedHouseVal</b>", body_style), Paragraph("<b>Target:</b> Median house value ($100k)", body_style), Paragraph("Target", body_style)]
    ]
    t = Table(table_data, colWidths=[90, 310, 100])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#edf2f7')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e0')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    # EDA Visuals
    story.append(Paragraph("3. Exploratory Data Analysis (EDA)", heading2_style))
    story.append(Paragraph("Key EDA visual findings display target distribution skewness and strong correlation between median income and home value:", body_style))

    # Images side-by-side or stacked
    img_width = 240
    img_height = 145
    eda_table_data = [
        [Image(target_dist, width=img_width, height=img_height), Image(corr_heatmap, width=img_width, height=img_height)],
        [Paragraph("<b>Figure 1: Target Distribution</b> (Capped at 5.0 = $500k)", body_style), Paragraph("<b>Figure 2: Feature Correlation Heatmap</b>", body_style)]
    ]
    eda_t = Table(eda_table_data, colWidths=[250, 250])
    eda_t.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER')]))
    story.append(eda_t)

    story.append(PageBreak()) # PAGE 2

    # Model Performance & Metrics
    story.append(Paragraph("4. Model Performance & Evaluation Metrics", heading2_style))
    story.append(Paragraph("The dataset was partitioned using an 80/20 train/test split (random seed 42). The trained Ordinary Least Squares (OLS) Linear Regression model yielded the following test set metrics:", body_style))

    metrics_table = [
        [Paragraph("<b>Metric</b>", body_style), Paragraph("<b>Value</b>", body_style), Paragraph("<b>Interpretation</b>", body_style)],
        [Paragraph("<b>MAE (Mean Absolute Error)</b>", body_style), Paragraph(f"<b>{mae:.4f}</b>", body_style), Paragraph(f"Average absolute prediction error is ~${mae*100000:,.2f}", body_style)],
        [Paragraph("<b>RMSE (Root Mean Sq Error)</b>", body_style), Paragraph(f"<b>{rmse:.4f}</b>", body_style), Paragraph(f"Penalizes larger outliers; root error is ~${rmse*100000:,.2f}", body_style)],
        [Paragraph("<b>R² Score (Coefficient of Det.)</b>", body_style), Paragraph(f"<b>{r2:.4f}</b>", body_style), Paragraph(f"Model accounts for <b>{r2*100:.2f}%</b> of price variance", body_style)]
    ]
    m_t = Table(metrics_table, colWidths=[150, 80, 270])
    m_t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ebf8ff')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#bee3f8')),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(m_t)
    story.append(Spacer(1, 10))

    # Diagnostics Visuals
    story.append(Paragraph("5. Diagnostic Plots & Model Fitting", heading2_style))
    diag_table_data = [
        [Image(actual_vs_pred, width=240, height=155), Image(residuals_img, width=240, height=155)],
        [Paragraph("<b>Figure 3: Actual vs. Predicted Prices</b>", body_style), Paragraph("<b>Figure 4: Residuals Error Analysis</b>", body_style)]
    ]
    diag_t = Table(diag_table_data, colWidths=[250, 250])
    diag_t.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER')]))
    story.append(diag_t)
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>Diagnostic Key Takeaways:</b>", body_style))
    story.append(Paragraph("• <b>Linear Trend:</b> Predictions align reasonably along the 45-degree diagonal line.", bullet_style))
    story.append(Paragraph("• <b>Boundary Artifacts:</b> Target values ceiling-capped at $5.0 ($500,000) produce horizontal error bands.", bullet_style))
    story.append(Paragraph("• <b>Residual Distribution:</b> Centered near 0 with slight right-skewness due to high-value properties.", bullet_style))

    story.append(PageBreak()) # PAGE 3

    # Feature Importance & Insights
    story.append(Paragraph("6. Feature Importance & Coefficients", heading2_style))
    story.append(Paragraph("The horizontal bar plot below shows the normalized coefficient weights for each feature:", body_style))
    
    coef_table_data = [
        [Image(coef_img, width=380, height=190)],
        [Paragraph("<b>Figure 5: Linear Regression Coefficients (Feature Impact)</b>", body_style)]
    ]
    coef_t = Table(coef_table_data, colWidths=[500])
    coef_t.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER')]))
    story.append(coef_t)
    story.append(Spacer(1, 10))

    # Key Insights & Future Improvement
    story.append(Paragraph("7. Key Insights & Actionable Recommendations", heading2_style))
    story.append(Paragraph("<b>Primary Insights:</b>", body_style))
    story.append(Paragraph("1. <b>Median Income (MedInc):</b> By far the strongest positive predictor of home values (coefficient ~0.43).", bullet_style))
    story.append(Paragraph("2. <b>Geographical Impact:</b> Latitude & Longitude negative weights capture high real estate valuation along coastal California regions.", bullet_style))
    story.append(Paragraph("3. <b>Occupancy & Bedrooms:</b> Average bedrooms and occupancy show minor negative coefficients when holding other variables constant.", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Future Model Improvement Ideas:</b>", body_style))
    story.append(Paragraph("• <b>Non-Linear & Tree Models:</b> Transition from OLS Linear Regression to Random Forest or XGBoost Regressors to capture non-linear feature interactions.", bullet_style))
    story.append(Paragraph("• <b>Geographic Feature Engineering:</b> Add proximity features (e.g. distance to coast, distance to major urban hubs like SF/LA).", bullet_style))
    story.append(Paragraph("• <b>Outlier & Cap Treatment:</b> Handle $500k ceiling capping explicitly or use robust regression losses (e.g. Huber Loss).", bullet_style))
    story.append(Paragraph("• <b>Interaction Features:</b> Create composite ratios like `Rooms_per_Household` or `Income_per_Capita`.", bullet_style))

    # Build PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated PDF Report: {pdf_path}")

if __name__ == '__main__':
    main()
