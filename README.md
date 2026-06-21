# Predictive Analytics Project – Linear Regression Sales Forecast

This project creates synthetic sales data, trains a Linear Regression model, forecasts the next 12 months, and visualizes the results.

## Structure

```
predictive_analytics_project/
├── data/          # sales_data.csv (generated)
├── images/        # plots (date_plot.png, histogram.png, forecast.png)
├── reports/       # report.md
├── main.py        # runs the whole pipeline
└── requirements.txt
```

## Getting Started

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The script will:

1. Generate `data/sales_data.csv` if it does not exist.  
2. Produce visualizations in `images/`.  
3. Train a Linear Regression model on the data.  
4. Forecast sales for the next 12 months and save `forecast.png`.  
5. Write a short Markdown report in `reports/report.md` with MAE, MSE, and R².  

Run `python main.py` to execute the full pipeline.