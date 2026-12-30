import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from app import create_app  # noqa: E402
from generate_data import generate  # noqa: E402
from train import train  # noqa: E402


def test_train_and_predict(tmp_path):
    data = generate(n=6000)
    metrics = train(data, tmp_path)
    assert metrics["test_recall"] > 0.5

    client = create_app(tmp_path / "model.joblib").test_client()
    assert client.get("/").status_code == 200

    row = data.drop(columns="Class").iloc[0].to_dict()
    assert client.post("/", data=row).status_code == 200
    assert client.post("/", data={**row, "amount": "abc"}).status_code == 400

    csv = io.BytesIO(data.head(50).to_csv(index=False).encode())
    response = client.post("/batch", data={"file": (csv, "t.csv")})
    assert b"50 rows checked" in response.data

    bad = io.BytesIO(b"x,y\n1,2\n")
    assert client.post("/batch", data={"file": (bad, "bad.csv")}).status_code == 400
