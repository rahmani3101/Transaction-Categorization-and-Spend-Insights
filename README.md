# 💳 Transaction Categorization & Spending Insights

A lightweight **Streamlit application** and **CLI tool** that automatically categorizes banking transactions and provides actionable spending insights through an intuitive dashboard.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.37.1-FF4B4B.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E.svg)
![License](https://img.shields.io/badge/license-MPL--2.0-green.svg)

---

## 📖 Overview

Upload your transaction CSV and instantly get:

- ✅ **Predicted category** per transaction
- 📊 **Summary KPIs** and spend trends over time
- 🛍 **Category and merchant** breakdowns
- 🔁 **Recurring charges** detection (heuristic-based)
- ⚠️ **Unusual purchases** flagged via z-score analysis
- 📉 **Budget vs Actual** tracking with easy reset

Perfect for personal finance tracking, expense analysis, or building financial insights dashboards.

---

## 🎯 Key Features

### 🔎 Smart Schema Detection
- Automatically detects common CSV header variants
- Flexible mapping for timestamp, merchant, and amount fields
- Safely ignores extra columns (ZIP, coordinates, etc.)

### 🤖 ML-Powered Categorization
- Pre-trained scikit-learn pipeline for instant predictions
- Robust preprocessing aligned with 300k+ transaction training set
- No manual tagging required

### 📊 Rich Insights Dashboard
- **KPIs**: Total spend, transaction count, average ticket, date range
- **Trends**: Weekly spend visualization with category breakdown
- **Top Categories**: Ranked by spend and transaction volume
- **Merchant Analysis**: Identify your most frequent vendors
- **Recurring Charges**: Detect monthly subscriptions automatically
- **Anomaly Detection**: Flag unusually high purchases per category
- **Budget Tracking**: Set monthly budgets and track variance

### 🔒 Privacy-First Design
- **Inference only** - no data stored locally
- All predictions downloadable directly from browser
- Process your financial data without external uploads

---

## 📂 Repository Structure

```
.
├── data/
│   ├── for_testing.csv              # Sample test data
│   └── README.md
│
├── models/
│   ├── pipeline_v2_300k.joblib      # Production model (300k samples)
│   ├── pipeline.joblib              # Legacy model
│   └── README.md
│
├── notebooks/
│   ├── transaction_categorization.ipynb  # Training notebook
│   └── README.md
│
├── outputs/
│   ├── confusion_matrix_v2_300k.png # Model performance visualization
│   ├── metrics_v2_300k.json         # Evaluation metrics
│   ├── predictions_sample.csv       # Sample predictions
│   └── README.md
│
├── app.py                            # Streamlit web application
├── run_check.py                      # CLI sanity checker
├── requirements.txt                  # Python dependencies
├── credit_card_transactions.csv.zip # Compressed dataset
└── README.md                         # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd transaction-categorization
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
.venv\Scripts\activate         # Windows
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Running the Application

#### 🌐 Web Interface (Recommended)
```bash
streamlit run app.py
```
Then open your browser to `http://localhost:8501`

#### 💻 Command Line
```bash
python run_check.py path/to/your_transactions.csv
```

---

## 📥 Input Requirements

### Required CSV Columns

| Field | Description | Variants Accepted |
|-------|-------------|-------------------|
| **timestamp** | Transaction date/time | `trans_date_trans_time`, `datetime`, `date`, `timestamp` |
| **merchant** | Vendor/merchant name | `merchant`, `vendor`, `description`, `merchant_name` |
| **amount** | Transaction amount | `amt`, `amnt`, `amount`, `transaction_amount`, `value` |

### Optional Columns
- `city` - Transaction location
- `state` - State/province
- `category` - Ground truth (used for agreement metrics only)

### CSV Format
- **Encoding**: UTF-8 recommended
- **Delimiter**: Comma (`,`)
- **Headers**: First row
- Extra columns are automatically ignored

---

## 📊 Understanding the Dashboard

### 1. Summary Metrics
Quick overview of your spending patterns:
- Total amount spent
- Number of transactions
- Average transaction size
- Date range of data

### 2. Spend Over Time
Weekly aggregated spending with stacked category view to identify trends and seasonal patterns.

### 3. Category Breakdown
- Pie chart and bar chart visualizations
- Table showing spend and transaction count per category
- Identify your largest spending categories

### 4. Top Merchants
- Ranked list of vendors by total spend
- Optional category filtering
- Transaction count per merchant

### 5. Recurring Charges
Automatically detects potential subscriptions using:
- Monthly transaction cadence
- Low amount variance (< 20%)
- Helps identify forgotten subscriptions

### 6. Unusual Purchases
Flags transactions that are statistical outliers:
- Z-score > 2.0 within each category
- Helps catch errors or fraudulent charges

### 7. Budget vs Actual
- Set monthly budgets by category
- Visual variance indicators (✅ under budget, ⚠️ over budget)
- One-click budget reset

---

## 📦 Dependencies

```
streamlit==1.37.1          # Web application framework
pandas==2.2.2              # Data manipulation
numpy==1.26.4              # Numerical computing
scikit-learn==1.6.1        # Machine learning pipeline
joblib==1.4.2              # Model serialization
python-dateutil==2.9.0     # Date parsing
pytz==2024.1               # Timezone support
```

See `requirements.txt` for complete list.

---

## 🧪 Model Performance

The production model (`pipeline_v2_300k.joblib`) was trained on 300,000+ transactions with the following categories:
- Entertainment
- Food & Dining
- Gas & Transportation
- Grocery
- Health & Fitness
- Home
- Kids & Pets
- Miscellaneous
- Personal Care
- Shopping
- Travel

Detailed metrics available in `outputs/metrics_v2_300k.json`

---

## 📤 Output Files

| File | Description |
|------|-------------|
| `predictions_sample.csv` | Sample categorized transactions |
| `predictions(for_testing).csv` | Test set predictions |
| `confusion_matrix_v2_300k.png` | Model confusion matrix |
| `metrics_v2_300k.json` | Classification metrics (precision, recall, F1) |

All outputs are downloadable directly from the Streamlit interface.

---

## 🔧 Troubleshooting

### Common Issues

**"Column not found" error**
- Ensure your CSV has `timestamp`, `merchant`, and `amount` columns (or accepted variants)
- Check that headers are in the first row

**Model loading fails**
- Verify `models/pipeline_v2_300k.joblib` exists
- Check scikit-learn version matches requirements.txt

**Date parsing errors**
- Ensure timestamp column contains valid date/datetime values
- Supported formats: ISO 8601, common US formats

---

## 📊 Dataset Information

This project uses the **Credit Card Transactions Dataset** from Kaggle:

🔗 [Credit Card Transactions Dataset by Priyam Choksi](https://www.kaggle.com/datasets/priyamchoksi/credit-card-transactions-dataset)

**Note**: The full dataset is not redistributed in this repository. Only small anonymized samples (`for_testing.csv`) are included for demonstration. Please download the complete dataset directly from Kaggle for training purposes.

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs via Issues
- Suggest new features
- Submit pull requests
- Improve documentation

---

## 📜 License

This project is licensed under the **Mozilla Public License Version 2.0 (MPL-2.0)**.

See the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Mohammad Asad Rahmani**

📧 Email: [asadrahmani3101@gmail.com](mailto:asadrahmani3101@gmail.com)

---

## 🙏 Acknowledgments

- Dataset by [Priyam Choksi](https://www.kaggle.com/priyamchoksi) on Kaggle
- Built with [Streamlit](https://streamlit.io/)
- ML pipeline powered by [scikit-learn](https://scikit-learn.org/)

---

## 📝 Changelog

### v2.0 (Current)
- ✨ Production model trained on 300k transactions
- 📊 Enhanced budget tracking with visual indicators
- 🔁 Improved recurring charge detection
- ⚠️ Z-score based anomaly detection
- 🎨 Refined UI/UX

### v1.0
- 🎉 Initial release with basic categorization
- 📈 Basic KPI dashboard
- 📊 Category and merchant breakdowns

---

<div align="center">

**If you find this project helpful, please consider giving it a ⭐!**

Made with ❤️ by Mohammad Asad Rahmani

</div>
