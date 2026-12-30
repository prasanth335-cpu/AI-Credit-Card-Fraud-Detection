"""Flask web app: check one transaction or a whole CSV file."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request

MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI-Based Credit Card Fraud Detection</title>
<style>
body{font-family:system-ui,sans-serif;max-width:720px;margin:32px auto;padding:0 16px;color:#1d2433}
label{display:block;margin:10px 0 4px}input{padding:8px;width:100%;box-sizing:border-box}
button{margin-top:14px;padding:10px 20px;background:#1f4fd8;color:#fff;border:0;border-radius:6px}
.fraud{background:#fde2e2;padding:12px}.ok{background:#e1f5e5;padding:12px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px}
</style></head><body>
<h1>AI-Based Credit Card Fraud Detection System</h1>
{% if error %}<p class="fraud">{{ error }}</p>{% endif %}
{% if result %}<p class="{{ 'fraud' if result.fraud else 'ok' }}">
<b>{{ 'Suspected FRAUD' if result.fraud else 'Looks genuine' }}</b>
(model score {{ '%.1f' % (result.score * 100) }} out of 100)</p>{% endif %}
<h2>Check one transaction</h2>
<form method="post">
{% for f in features %}<label for="{{ f }}">{{ f.replace('_', ' ') }}</label>
<input id="{{ f }}" name="{{ f }}" type="number" step="any" required value="{{ values[f] }}">
{% endfor %}<button>Check</button></form>
<h2>Check a CSV file</h2>
<form method="post" action="/batch" enctype="multipart/form-data">
<input type="file" name="file" accept=".csv" required><button>Upload</button></form>
{% if rows is not none %}<p>{{ total }} rows checked, {{ flagged }} flagged.
Showing the 20 highest scores.</p>
<table><tr><th>Row</th><th>Score</th><th>Flagged</th></tr>
{% for r in rows %}<tr><td>{{ r.row }}</td><td>{{ '%.1f' % (r.score * 100) }}</td>
<td>{{ 'Yes' if r.fraud else 'No' }}</td></tr>{% endfor %}</table>{% endif %}
</body></html>"""


def create_app(model_path=MODEL_PATH):
    if not Path(model_path).exists():
        raise SystemExit("No model found. Run: python src/train.py")
    bundle = joblib.load(model_path)
    model, threshold, features = bundle["model"], bundle["threshold"], bundle["features"]

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

    def score(df):
        values = df[features].apply(pd.to_numeric)
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError("every value must be a finite number")
        return model.predict_proba(values)[:, 1]

    def page(**kwargs):
        context = dict(features=features, values=bundle["example"], result=None,
                       error=None, rows=None)
        context.update(kwargs)
        return render_template_string(PAGE, **context)

    @app.route("/", methods=["GET", "POST"])
    def index():
        if request.method == "GET":
            return page()
        values = {f: request.form.get(f, "") for f in features}
        try:
            p = float(score(pd.DataFrame([values]))[0])
        except ValueError:
            return page(values=values, error="Please enter a number in every field."), 400
        return page(values=values, result={"score": p, "fraud": p >= threshold})

    @app.post("/batch")
    def batch():
        try:
            probs = score(pd.read_csv(request.files["file"]))
        except (KeyError, ValueError):
            return page(error="CSV must contain numeric columns: " + ", ".join(features)), 400
        rows = [{"row": int(i) + 1, "score": float(probs[i]), "fraud": probs[i] >= threshold}
                for i in np.argsort(probs)[::-1][:20]]
        return page(rows=rows, total=len(probs), flagged=int((probs >= threshold).sum()))

    return app


if __name__ == "__main__":
    create_app().run(port=int(os.environ.get("PORT", 5000)))
