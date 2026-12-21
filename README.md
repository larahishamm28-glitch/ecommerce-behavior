# Understanding Customer Shopping Behavior: From Product Views to Purchases

Big-data project using **Apache Spark (PySpark)** on e-commerce clickstream data, with exploratory analysis,
machine learning (Spark MLlib) and an interactive **Streamlit** dashboard.

## Dataset
*eCommerce behavior data from multi-category store* - REES46 Marketing Platform (Kaggle, author: mkechinov).
https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
We use the **October 2019** file (~42M events) and a reproducible **20% user sample (~8.4M events)**.
Please check the license/terms on the Kaggle page before redistributing the data. The raw CSV is not included in this repository.

## Project structure
```
ecommerce-behavior/
├── data/
│   ├── raw/2019-Oct.csv        <- download from Kaggle (not included)
│   ├── parquet/                <- created by notebooks 01-02
│   └── results/                <- small CSV tables created by notebooks 03-04 (used by the dashboard)
├── notebooks/
│   ├── config.py               <- paths and Spark settings (edit once)
│   ├── 01_data_ingestion.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   └── 04_machine_learning.ipynb
├── dashboard/app.py            <- Streamlit dashboard
├── report/
└── requirements.txt
```

## Setup
1. Install **Python 3.10+** and **Java 17** (Spark needs Java). On Windows also install `winutils.exe` into `HADOOP_HOME\bin`.
2. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Download `2019-Oct.csv` from Kaggle into `data/raw/`.
4. Open `notebooks/config.py` and set `JAVA_HOME`, `HADOOP_HOME`, `SPARK_TEMP_DIR` and `PROJECT_ROOT` for your machine.

## Running the pipeline
Run the notebooks **in order, each from top to bottom** (Jupyter or VS Code, from inside the `notebooks/` folder):

| Notebook | What it does | Output |
|---|---|---|
| `01_data_ingestion` | Reads the raw CSV with an explicit schema, draws a 20% user sample | `data/parquet/events_sample.parquet` |
| `02_data_cleaning` | Missing values, invalid prices, duplicates, timestamps, feature engineering | `data/parquet/events_clean_fixed.parquet` |
| `03_eda` | Spark SQL aggregations (funnel, categories, brands, time, price, products) | `data/results/*.csv` |
| `04_machine_learning` | Purchase prediction (Logistic Regression, Random Forest) and K-Means segmentation | `data/results/*.csv` |

## Forecast purchases and revenue
Open **Sales Forecast** in the dashboard. The included data supports this tab without
Spark, raw downloads or an exported model. Select at least 14 days, adjust the sidebar
filters, and choose a horizon of 1–7 days after the selected end date. Download the daily
estimates as CSV. Fractional purchases represent expected counts.

Each forecast averages the two previous matching weekdays. With at least 21 days,
the dashboard also withholds the final week and reports mean absolute error per day.
These estimates describe the October 2019 sample and assume weekly patterns continue.
The separate **Predict Purchase** tab needs the exported session model.

Run the forecast tests with `python -m unittest discover -s tests`.

## Running the dashboard
From the project root:
```
streamlit run dashboard/app.py
```
It opens at http://localhost:8501. The dashboard only reads the small CSV tables in `data/results/`.
The heavy processing is done in Spark; the dashboard is a presentation layer.

## How Spark is used
* Explicit schema and CSV/Parquet reading, lazy transformations and actions
* DataFrame operations: filtering, `groupBy` aggregations, window-free session features, `join`s
* Spark SQL queries over a temporary view for the EDA
* Spark MLlib: `VectorAssembler`, `StandardScaler`, `Pipeline`, `LogisticRegression`, `RandomForestClassifier`, `KMeans`, evaluators

## Key results (20% user sample, Oct 2019)
* View-to-purchase conversion about 1.85%; Electronics dominates revenue; conversion peaks in the morning (UTC).
* Purchase prediction (browsing before purchase only): Random Forest ROC-AUC 0.645, PR-AUC 0.115.
* Four customer segments (K-Means, silhouette 0.531), led by a small group of loyal high-value customers.

## Troubleshooting
* `No module named 'config'`: run the notebook from `notebooks/` and make sure `config.py` is in that folder.
* Spark errors on Windows: check `JAVA_HOME`, and that `HADOOP_HOME\bin\winutils.exe` exists.
* Dashboard says result files are missing: run notebooks 03 and 04 first.
