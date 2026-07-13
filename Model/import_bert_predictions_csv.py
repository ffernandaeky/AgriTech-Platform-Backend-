import os
import sys

import pandas as pd
from sqlalchemy import text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from Model_BERT import get_engine, save_predictions_to_postgres


DEFAULT_CSV_PATHS = [
    os.path.join(BASE_DIR, "indobert_output", "hasil_prediksi_bert_best_accuracy_f1.csv"),
    os.path.join(BASE_DIR, "hasil_prediksi_bert_best_accuracy_f1.csv"),
    os.path.join(BASE_DIR, "bert_reports", "hasil_prediksi_bert_best_accuracy_f1.csv"),
    os.path.join(BASE_DIR, "indobert_output", "hasil_prediksi_bert_best_all.csv"),
    os.path.join(BASE_DIR, "hasil_prediksi_bert_best_all.csv"),
    os.path.join(BASE_DIR, "bert_reports", "hasil_prediksi_bert_best_all.csv"),
    os.path.join(BASE_DIR, "indobert_output", "evaluation_predictions_best.csv"),
    os.path.join(BASE_DIR, "evaluation_predictions_best.csv"),
]


def find_csv_path():
    env_path = os.getenv("BERT_PREDICTIONS_CSV", "").strip()
    if env_path:
        return env_path

    for path in DEFAULT_CSV_PATHS:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        "CSV hasil prediksi BERT tidak ditemukan. Letakkan file "
        "hasil_prediksi_bert_best_accuracy_f1.csv di Backend/Model/indobert_output "
        "atau Backend/Model, atau set env BERT_PREDICTIONS_CSV."
    )


def main():
    csv_path = find_csv_path()
    df = pd.read_csv(csv_path)
    replace_existing = os.getenv("BERT_REPLACE_PREDICTIONS", "1").strip().lower() not in {"0", "false", "no", "off"}

    if replace_existing:
        with get_engine().begin() as conn:
            conn.execute(text("DELETE FROM hasil_prediksi_bert"))
        print("Tabel hasil_prediksi_bert dikosongkan sebelum import CSV.")

    inserted = save_predictions_to_postgres(df)
    print(f"CSV dibaca: {csv_path}")
    print(f"Jumlah baris CSV: {len(df)}")
    print(f"{inserted} baris hasil prediksi BERT tersimpan ke tabel hasil_prediksi_bert.")


if __name__ == "__main__":
    main()
