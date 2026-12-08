# Smart Customer Intelligence

AI-powered customer behavior analysis system built with FastAPI, scikit-learn, Chart.js, and Google Gemini.

## Features

- **Customer Channel Prediction (`POST /predict`)**: Classifies customers as `Hotel / Restaurant / Cafe` or `Retail Customer` based on annual spending across 6 product categories (`Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`).
- **Bulk CSV Analysis (`POST /upload-csv`)**: Uploads a customer CSV dataset and returns predictions for all rows.
- **Gemini AI Insights (`POST /insights`)**: Generates plain-English business and spending insights for a customer profile.
- **Interactive Dashboard (`Fronted/index.html`)**: Single-customer prediction, bulk CSV upload, spending bar chart, and AI insights UI.

## Project Structure

```text
Smart_Customer_Intelligence/
├── Bakend/
│   ├── __init__.py
│   └── gemini.py
├── Dataset/
│   └── Wholesale customers data.csv
├── Fronted/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── models/
│   ├── customer_transformer.pkl
│   └── customers_behavior.pkl
├── Notebook/
│   └── predict_customers_behaviors.ipynb
├── .env.example
├── .gitignore
├── main.py
└── requirements.txt
```

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your Gemini API key:
   ```bash
   cp .env.example .env
   ```

3. Start the FastAPI backend:
   ```bash
   uvicorn main:app --reload
   ```

4. Open `Fronted/index.html` using a local static server (e.g., VS Code Live Server on `http://127.0.0.1:5500` or `python -m http.server 5500 --directory Fronted`).
