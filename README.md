# AI-Based Credit Card Fraud Detection System

A machine learning web app that flags suspicious card transactions.

## Features
- Compares Logistic Regression and Random Forest, handling class imbalance with class weights
- Chooses the model and decision threshold on validation data, then scores on a separate test set
- Web page to check one transaction or upload a CSV file
- Saves metrics and a confusion matrix in `models/`

## Run it
    pip install -r requirements.txt
    python src/train.py
    python app.py

Open http://127.0.0.1:5000

## Data
By default the model trains on **synthetic data** created by `src/generate_data.py`
(50,000 transactions, about 2% fraud).

To use a real dataset such as the Kaggle "Credit Card Fraud Detection" file, download it to
`data/creditcard.csv`, then run:

    python src/train.py --data data/creditcard.csv

Restart the app afterwards. The form fields follow the columns of the training data.

## Results on synthetic data
| Metric | Test score |
|---|---|
| Precision | 0.96 |
| Recall | 0.83 |
| F1 | 0.89 |
| PR-AUC | 0.94 |

Selected model: Logistic Regression. These figures describe the generated data only and
do not show how the system would perform on real transactions.

## Tests
    python -m pytest

## Limitations
This is an academic project. It has no login, database or live payment integration.
The score is a model output, not a calibrated probability.
