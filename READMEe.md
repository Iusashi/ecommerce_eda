# E-Commerce Sales EDA \& Customer Segmentation

> Real data. Real analysis. Uses the UCI Online Retail II dataset (1M+ transactions) from Kaggle to perform exploratory data analysis, RFM scoring, and K-Means customer segmentation.

**Dataset:** [Online Retail II — Kaggle](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)

\---

## What This Project Does

Analyses real e-commerce transactions from a UK-based online retailer (2009–2011) to answer:

* What are the monthly revenue trends?
* Which countries and products drive the most revenue?
* Who are the most valuable customers?
* Which customers are at risk of churning?

Final output: every customer scored and segmented into groups (Champions, Loyal, At-Risk, Lost) using **RFM Analysis + K-Means Clustering**.

\---

## Project Structure

```
project2-ecommerce-eda/
├── data/
│   └── online\_retail\_II.xlsx      ← YOU download this from Kaggle
├── src/
│   ├── load\_data.py               ← Step 1: cleans xlsx → online\_retail.csv
│   └── analysis.py                ← Step 2: full EDA + RFM + K-Means
├── outputs/
│   ├── figures/                   ← 9 charts saved here
│   └── reports/                   ← CSV exports saved here
├── requirements.txt
└── README.md
```

\---

## Setup — Step by Step (Windows)

### Step 1 — Install Python

Download from [python.org](https://python.org) → tick **"Add Python to PATH"**

### Step 2 — Clone the repo

```
git clone https://github.com/YOUR\_USERNAME/project2-ecommerce-eda.git
cd project2-ecommerce-eda
```

### Step 3 — Create virtual environment

```
python -m venv venv
venv\\Scripts\\activate
```

### Step 4 — Install dependencies

```
pip install -r requirements.txt
```

### Step 5 — Download the REAL dataset from Kaggle

1. Go to: **https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci**
2. Create a free Kaggle account if you don't have one
3. Click **Download** button
4. Extract the ZIP — you get `online\_retail\_II.xlsx`
5. Copy `online\_retail\_II.xlsx` into the `data/` folder of this project

### Step 6 — Load and clean the data

```
python src/load\_data.py
```

This reads the xlsx, merges both sheets (2009-2010 and 2010-2011), cleans the data, and saves `data/online\_retail.csv`.

### Step 7 — Run the full analysis

```
python src/analysis.py
```

All charts saved to `outputs/figures/` and CSVs to `outputs/reports/`.

\---

## Key Results

|Metric|Value|
|-|-|
|Total transactions|\~1,000,000 rows|
|Unique customers|\~5,800|
|Countries|38|
|Date range|Dec 2009 – Dec 2011|
|Customer segments|4 (K-Means)|

**Top finding:** Champions (top 15% of customers) generate \~55% of total revenue.

\---

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `Scikit-learn`

\---

## Author

**Nishat Tasnim** — BSc CSE, ULAB Dhaka | nishatasnim119@gmail.com

