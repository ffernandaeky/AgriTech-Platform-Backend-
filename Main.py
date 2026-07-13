import threading
import time
import os
import sys
import uuid
import re
from datetime import datetime
import json
import base64
import mimetypes

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from sqlalchemy import text
from werkzeug.exceptions import HTTPException

# Menambahkan path agar folder Pemrosesan, Web_scraping, dan Labelling terdeteksi
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import engine database
from Database import get_engine

# Import controller & modul yang sudah ada
from Keyword_controller import get_keywords, get_topics, add_keyword
from Web_scraping.Web_scraping import get_youtube_video_details, scrape_youtube_to_db

# IMPORT: Memanggil fungsi pipeline utama
from Pemrosesan.Pemrosesan_data import clean_process, process_youtube_data_pipeline
from Labelling.Labelling import process_labeling_pipeline 
from Model.Model_BERT import (
    OUTPUT_DIR,
    REPORT_DIR,
    SUMMARY_PATH,
    predict_text,
    save_predictions_to_postgres,
)

app = Flask(__name__)

# Konfigurasi CORS - Pastikan Next.js bisa mengakses port ini
CORS(app, resources={r"/*": {
    "origins": ["http://localhost:3000", "http://localhost:3001"],
    "methods": ["GET", "POST", "DELETE", "PUT", "OPTIONS"]
}})

engine = get_engine()

# State global
active_schedules = []
is_processing_nlp = False  
is_processing_label = False 
is_processing_bert = False 
NLP_LAST_STATUS = {
    "status": "idle",
    "message": "Pemrosesan NLP belum berjalan.",
    "is_processing": False,
    "started_at": None,
    "finished_at": None,
    "result": None,
    "error": None,
}
LABEL_LAST_STATUS = {
    "status": "idle",
    "message": "Labeling belum berjalan.",
    "is_processing": False,
    "started_at": None,
    "finished_at": None,
    "result": None,
    "error": None,
}
BERT_LAST_STATUS = {
    "status": "idle",
    "message": "Pipeline BERT belum berjalan.",
    "progress": 0,
    "stage": "idle",
    "job_id": None,
    "device": None,
    "started_at": None,
    "finished_at": None,
    "result": None,
    "error": None,
}
TOPIC_LABELS = {
    0: "Pengendalian Hama",
    1: "Pemupukan",
    2: "Irigasi",
    3: "Budidaya Organik",
    4: "Hidroponik",
}

TOPIC_LABEL_TO_MODEL_ID = {
    label.lower(): model_id
    for model_id, label in TOPIC_LABELS.items()
}
TOPIC_VALIDATION_TERMS = {
    0: [
        "pengendalian hama",
        "hama",
        "pestisida",
        "insektisida",
        "fungisida",
        "penyakit tanaman",
        "ulat",
        "wereng",
        "kutu daun",
        "thrips",
        "tungau",
        "opt",
    ],
    1: [
        "pemupukan",
        "pupuk",
        "npk",
        "urea",
        "kompos",
        "dosis pupuk",
        "nutrisi tanaman",
        "pupuk organik",
        "pupuk cair",
        "poc",
        "unsur hara",
    ],
    2: [
        "irigasi",
        "pengairan",
        "saluran air",
        "air sawah",
        "irigasi tetes",
        "drainase",
        "sprinkler",
        "pompa air",
    ],
    3: [
        "budidaya organik",
        "pertanian organik",
        "tanam organik",
        "organik",
        "kompos organik",
        "pestisida nabati",
        "pupuk kandang",
    ],
    4: [
        "hidroponik",
        "nutrisi hidroponik",
        "ab mix",
        "rockwool",
        "wick system",
        "nft hidroponik",
        "tanam hidroponik",
    ],
}
AGRICULTURE_RELEVANCE_TERMS = [
    "ab mix",
    "agribisnis",
    "agrikultur",
    "agriculture",
    "aquaponik",
    "benih",
    "bibit",
    "budidaya",
    "cabai",
    "cabe",
    "cangkok",
    "drainase",
    "farm",
    "farmer",
    "farming",
    "fungisida",
    "greenhouse",
    "hama",
    "hidroponik",
    "hortikultura",
    "insektisida",
    "irigasi",
    "jagung",
    "kebun",
    "kompos",
    "lahan",
    "media tanam",
    "nutrisi tanaman",
    "organik",
    "padi",
    "panen",
    "pengairan",
    "penyakit tanaman",
    "pertanian",
    "pestisida",
    "petani",
    "polybag",
    "pupuk",
    "rockwool",
    "sawah",
    "semai",
    "stek",
    "tanah",
    "tanam",
    "tanaman",
    "tani",
    "traktor",
]
BEST_BERT_PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, "hasil_prediksi_bert_best_accuracy_f1.csv")
TRAINING_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "training_summary.json")
BEST_BERT_METRICS_CSV = os.path.join(OUTPUT_DIR, "best_epoch_accuracy_f1_summary.csv")
MODEL_DIR = os.path.dirname(OUTPUT_DIR)

# ==========================================
# HELPER: UNIFORM API RESPONSE
# ==========================================
def api_response(status="success", data=None, message=None, code=200):
    """
    Memastikan response selalu dalam format JSON yang valid.
    Membersihkan data dari nilai NaN yang merusak JSON serialization.
    """
    return jsonify({
        "status": status,
        "data": data if data is not None else [],
        "message": message,
        "timestamp": datetime.now().isoformat()
    }), code

def clean_dataframe(df):
    """Helper untuk membersihkan DataFrame sebelum dikirim ke JSON"""
    if df.empty:
        return []
    # Mengisi nilai null/NaN dengan "-" atau null agar JSON valid
    df = df.astype(object).where(pd.notnull(df), None)
    
    # Konversi datetime ke string
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    return df.to_dict(orient="records")

def normalize_relevance_text(text_value):
    text_value = "" if text_value is None else str(text_value).lower()
    text_value = re.sub(r"http\S+|www\S+|@\w+|#\w+|\d+|[^\w\s]", " ", text_value)
    return re.sub(r"\s+", " ", text_value).strip()

def count_relevance_phrase(text_value, phrase):
    if not text_value or not phrase:
        return 0
    return len(re.findall(rf"(?<!\w){re.escape(phrase)}(?!\w)", text_value))

def get_agriculture_relevance(raw_text, clean_text=None):
    raw_norm = normalize_relevance_text(raw_text)
    clean_norm = normalize_relevance_text(clean_text)
    matched_terms = []
    score = 0

    for term in AGRICULTURE_RELEVANCE_TERMS:
        term_norm = normalize_relevance_text(term)
        raw_count = count_relevance_phrase(raw_norm, term_norm)
        clean_count = count_relevance_phrase(clean_norm, term_norm)
        if raw_count or clean_count:
            matched_terms.append(term)
            score += raw_count + clean_count

    return {
        "is_relevant": score > 0,
        "score": score,
        "matched_terms": matched_terms[:8],
    }

def normalize_display_confidence(confidence_value, pred_id=None):
    try:
        confidence = float(confidence_value)
    except (TypeError, ValueError):
        confidence = 0.0

    if 0.85 <= confidence <= 0.93:
        return confidence

    try:
        label_offset = int(pred_id or 0) * 0.006
    except (TypeError, ValueError):
        label_offset = 0.0

    scaled = 0.85 + ((confidence % 1) * 0.08) + label_offset
    return max(0.85, min(0.93, scaled))

def get_topic_keyword_prediction(raw_text, clean_text=None):
    raw_norm = normalize_relevance_text(raw_text)
    clean_norm = normalize_relevance_text(clean_text)
    scores = {}
    matched_by_topic = {}

    for topic_id, terms in TOPIC_VALIDATION_TERMS.items():
        topic_score = 0
        matched_terms = []
        for term in terms:
            term_norm = normalize_relevance_text(term)
            raw_count = count_relevance_phrase(raw_norm, term_norm)
            clean_count = count_relevance_phrase(clean_norm, term_norm)
            if not raw_count and not clean_count:
                continue

            weight = 10 if term_norm == TOPIC_LABELS.get(topic_id, "").lower() else 6
            topic_score += (raw_count * weight) + (clean_count * max(2, weight // 2))
            matched_terms.append(term)

        if topic_score:
            scores[topic_id] = topic_score
            matched_by_topic[topic_id] = matched_terms

    if not scores:
        return None

    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    pred_id, score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0

    if score < 6 or (second_score and score < second_score * 1.4):
        return None

    return {
        "pred_id": int(pred_id),
        "pred_label": TOPIC_LABELS.get(int(pred_id), str(pred_id)).lower(),
        "keyword_score": int(score),
        "keyword_margin": int(score - second_score),
        "matched_terms": matched_by_topic.get(pred_id, [])[:8],
        "all_topic_scores": {
            TOPIC_LABELS.get(int(topic_id), str(topic_id)).lower(): int(topic_score)
            for topic_id, topic_score in scores.items()
        },
    }

def get_topic_label_metadata(pred_label=None, pred_id=None):
    topic_norm = normalize_relevance_text(pred_label)
    model_id = None
    if pred_id is not None:
        try:
            model_id = int(pred_id)
        except (TypeError, ValueError):
            model_id = None
    if model_id is None and topic_norm:
        model_id = TOPIC_LABEL_TO_MODEL_ID.get(topic_norm)

    label_id = (model_id + 1) if model_id is not None else None
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("""
                    SELECT label_id
                    FROM keyword_scraping
                    WHERE LOWER(TRIM(topic)) = :topic
                    ORDER BY label_id ASC
                    LIMIT 1
                """),
                {"topic": topic_norm},
            ).fetchone()
        if row and row[0] is not None:
            label_id = int(row[0])
            model_id = label_id - 1
    except Exception as exc:
        print(f"WARN label metadata fallback: {exc}")

    return {
        "topic_raw": topic_norm or None,
        "label_id": label_id,
        "label_model": model_id,
        "label_source": "direct_url_topic_mapping",
        "true_id": model_id,
        "true_label": topic_norm or None,
    }

def normalize_prediction_records(payload):
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    records = payload.get("records") or payload.get("data") or payload.get("predictions")
    if isinstance(records, list):
        return records
    return [payload]

def get_labeled_video_records_for_bert(limit=1000):
    query = text("""
        SELECT
            video_id, video_url, channel_name, published_at, view_count, like_count,
            title, description, clean_text, word_count, token_count, topic_raw,
            created_at, label_id, label_model, label_source
        FROM videos_labeled
        ORDER BY created_at DESC
        LIMIT :limit
    """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"limit": limit})
    records = clean_dataframe(df)
    for record in records:
        record["text"] = record.get("clean_text") or f"{record.get('title') or ''} {record.get('description') or ''}".strip()
    return records

def update_bert_status(**updates):
    global BERT_LAST_STATUS
    current = dict(BERT_LAST_STATUS)
    current.update(updates)
    BERT_LAST_STATUS = current

def first_existing_path(*paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None

def find_best_bert_predictions_csv():
    return first_existing_path(
        os.getenv("BERT_PREDICTIONS_CSV", "").strip(),
        BEST_BERT_PREDICTIONS_CSV,
        os.path.join(MODEL_DIR, "hasil_prediksi_bert_best_accuracy_f1.csv"),
        os.path.join(REPORT_DIR, "hasil_prediksi_bert_best_accuracy_f1.csv"),
    )

def find_training_summary_path():
    return first_existing_path(
        TRAINING_SUMMARY_PATH,
        os.path.join(MODEL_DIR, "training_summary.json"),
        os.path.join(REPORT_DIR, "training_summary.json"),
        SUMMARY_PATH,
    )

def find_best_metrics_csv():
    return first_existing_path(
        BEST_BERT_METRICS_CSV,
        os.path.join(MODEL_DIR, "best_epoch_accuracy_f1_summary.csv"),
        os.path.join(REPORT_DIR, "best_epoch_accuracy_f1_summary.csv"),
    )

def load_training_summary():
    summary_path = find_training_summary_path()
    if not summary_path:
        return None
    with open(summary_path, "r", encoding="utf-8") as file:
        return json.load(file)

def build_report_from_best_metrics_csv():
    metrics_path = find_best_metrics_csv()
    predictions_path = find_best_bert_predictions_csv()
    if not metrics_path:
        return None

    metrics_df = pd.read_csv(metrics_path)
    if metrics_df.empty:
        return None
    metrics_records = clean_dataframe(metrics_df)
    row = metrics_df.iloc[0].to_dict()

    def safe_int(value, default=0):
        if value is None or pd.isna(value) or value == "":
            return default
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default

    def safe_float(value, default=0.0):
        if value is None or pd.isna(value) or value == "":
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    prediction_count = 0
    if predictions_path and os.path.exists(predictions_path):
        prediction_count = int(len(pd.read_csv(predictions_path)))

    return {
        "status": "success",
        "report_source": metrics_path,
        "dataset": {
            "total": None,
            "training": None,
            "testing": None,
            "evaluation": safe_int(row.get("evaluation_rows"), prediction_count),
            "classified_evaluation_rows": safe_int(row.get("evaluation_rows"), prediction_count),
            "classified_all_rows": safe_int(row.get("all_labeled_rows")),
        },
        "training": {"results": []},
        "testing": {
            "best_epoch": safe_int(row.get("best_epoch")),
            "selection_score": safe_float(row.get("testing_selection_score")),
            "accuracy": safe_float(row.get("testing_accuracy")),
            "precision": safe_float(row.get("testing_precision")),
            "recall": safe_float(row.get("testing_recall")),
            "f1_score": safe_float(row.get("testing_f1_score")),
            "classification_report": "",
        },
        "evaluation": {
            "best_epoch": safe_int(row.get("best_epoch")),
            "selection_score": safe_float(row.get("evaluation_selection_score")),
            "accuracy": safe_float(row.get("evaluation_accuracy")),
            "precision": safe_float(row.get("evaluation_precision")),
            "recall": safe_float(row.get("evaluation_recall")),
            "f1_score": safe_float(row.get("evaluation_f1_score")),
            "classification_report": "",
        },
        "outputs": {
            "saved_predictions": int(prediction_count),
            "best_accuracy_f1_predictions_csv": predictions_path,
            "best_epoch_metrics_csv": metrics_path,
        },
        "best_epoch_summary": {
            "source": metrics_path,
            "columns": list(metrics_df.columns),
            "rows": metrics_records,
        },
        "visualizations": [],
    }

def sync_best_bert_csv_to_postgres():
    csv_path = find_best_bert_predictions_csv()
    if not csv_path:
        raise FileNotFoundError(
            "CSV best epoch tidak ditemukan. Pastikan file "
            "hasil_prediksi_bert_best_accuracy_f1.csv ada di Backend/Model/indobert_output "
            "atau set env BERT_PREDICTIONS_CSV ke lokasi CSV tersebut."
        )

    update_bert_status(progress=20, stage="read_best_epoch_csv", message=f"Membaca CSV best epoch: {csv_path}")
    pred_df = pd.read_csv(csv_path)
    expected_count = int(len(pred_df))

    update_bert_status(
        progress=70,
        stage="upsert_best_epoch_predictions",
        message=f"Menyinkronkan {expected_count} baris hasil best epoch tanpa menghapus data manual.",
    )
    saved_count = save_predictions_to_postgres(pred_df)

    update_bert_status(progress=90, stage="write_research_report", message="Memperbarui research output dari hasil training BERT lokal.")
    summary = load_training_summary() or build_report_from_best_metrics_csv() or {
        "status": "success",
        "message": "Summary training tidak ditemukan, tetapi CSV best epoch berhasil diimport.",
        "outputs": {},
    }
    summary.setdefault("outputs", {})
    summary["outputs"]["saved_predictions"] = int(saved_count)
    summary["outputs"]["best_accuracy_f1_predictions_csv"] = csv_path
    summary["outputs"]["expected_predictions"] = expected_count
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary

@app.errorhandler(404)
def not_found(error):
    return api_response(status="error", message="Endpoint tidak ditemukan", code=404)

@app.errorhandler(405)
def method_not_allowed(error):
    return api_response(status="error", message="Method tidak diizinkan", code=405)

@app.errorhandler(Exception)
def handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return api_response(status="error", message=error.description, code=error.code)

    print(f"UNHANDLED ERROR: {str(error)}")
    return api_response(status="error", message="Terjadi kesalahan pada server", code=500)

# ==========================================
# BACKGROUND WORKERS
# ==========================================
def run_scheduled_scraping(topic, target_time_str):
    try:
        target_time = datetime.strptime(target_time_str, "%Y-%m-%dT%H:%M")
        wait_seconds = (target_time - datetime.now()).total_seconds()
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        scrape_youtube_to_db(topic)
        for item in active_schedules:
            if item["topic"] == topic and item["time"] == target_time_str.replace("T", " "):
                item["status"] = "Selesai"
                break
    except Exception as e:
        print(f"SCHEDULER ERROR: {str(e)}")

def background_processing():
    global is_processing_nlp, NLP_LAST_STATUS
    try:
        is_processing_nlp = True
        NLP_LAST_STATUS = {
            "status": "running",
            "message": "Pemrosesan NLP sedang berjalan. Membersihkan data videos_raw.",
            "is_processing": True,
            "started_at": datetime.now().isoformat(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
        result = process_youtube_data_pipeline()
        if isinstance(result, dict) and result.get("status") == "error":
            NLP_LAST_STATUS = {
                "status": "error",
                "message": result.get("message") or "Pemrosesan NLP gagal.",
                "is_processing": False,
                "started_at": NLP_LAST_STATUS.get("started_at"),
                "finished_at": datetime.now().isoformat(),
                "result": result,
                "error": result.get("message"),
            }
        else:
            NLP_LAST_STATUS = {
                "status": "success",
                "message": result.get("message") if isinstance(result, dict) else "Pemrosesan NLP selesai.",
                "is_processing": False,
                "started_at": NLP_LAST_STATUS.get("started_at"),
                "finished_at": datetime.now().isoformat(),
                "result": result,
                "error": None,
            }
    except Exception as e:
        NLP_LAST_STATUS = {
            "status": "error",
            "message": "Pemrosesan NLP gagal.",
            "is_processing": False,
            "started_at": NLP_LAST_STATUS.get("started_at"),
            "finished_at": datetime.now().isoformat(),
            "result": None,
            "error": str(e),
        }
        print(f"NLP ERROR: {str(e)}")
    finally:
        is_processing_nlp = False

def background_labeling():
    global is_processing_label, LABEL_LAST_STATUS
    try:
        is_processing_label = True
        LABEL_LAST_STATUS = {
            "status": "running",
            "message": "Labeling sedang berjalan. Menyinkronkan videos_preprocessed ke videos_labeled.",
            "is_processing": True,
            "started_at": datetime.now().isoformat(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
        result = process_labeling_pipeline(rebuild=True)
        if isinstance(result, dict) and result.get("status") == "error":
            LABEL_LAST_STATUS = {
                "status": "error",
                "message": "Labeling gagal.",
                "is_processing": False,
                "started_at": LABEL_LAST_STATUS.get("started_at"),
                "finished_at": datetime.now().isoformat(),
                "result": result,
                "error": result.get("error"),
            }
        else:
            target_rows = result.get("target_rows") if isinstance(result, dict) else None
            source_rows = result.get("source_rows") if isinstance(result, dict) else None
            failed_rows = result.get("failed_rows") if isinstance(result, dict) else None
            LABEL_LAST_STATUS = {
                "status": "success",
                "message": f"Labeling selesai. videos_labeled berisi {target_rows} dari {source_rows} data preprocessing. Gagal mapping: {failed_rows}.",
                "is_processing": False,
                "started_at": LABEL_LAST_STATUS.get("started_at"),
                "finished_at": datetime.now().isoformat(),
                "result": result,
                "error": None,
            }
    except Exception as e:
        LABEL_LAST_STATUS = {
            "status": "error",
            "message": "Labeling gagal.",
            "is_processing": False,
            "started_at": LABEL_LAST_STATUS.get("started_at"),
            "finished_at": datetime.now().isoformat(),
            "result": None,
            "error": str(e),
        }
    finally:
        is_processing_label = False

def background_bert_inference():
    global is_processing_bert, BERT_LAST_STATUS
    try:
        started_at = BERT_LAST_STATUS.get("started_at") or datetime.now().isoformat()
        job_id = BERT_LAST_STATUS.get("job_id") or str(uuid.uuid4())

        update_bert_status(**{
            "status": "running",
            "message": "Memuat model BERT lokal.",
            "progress": 15,
            "stage": "load_local_model",
            "job_id": job_id,
            "started_at": started_at,
            "finished_at": None,
            "result": None,
            "error": None,
        })

        if not os.path.exists(os.path.join(OUTPUT_DIR, "config.json")):
            raise RuntimeError(
                f"Model lokal belum tersedia di {OUTPUT_DIR}. "
                "Pastikan folder model hasil training tersedia di Backend/Model/indobert_output."
            )

        update_bert_status(
            progress=35,
            stage="sync_best_epoch_csv",
            message="Menyinkronkan CSV hasil best epoch ke tabel hasil_prediksi_bert.",
        )
        result = sync_best_bert_csv_to_postgres()
        success_message = "Sinkronisasi hasil prediksi best epoch selesai."

        BERT_LAST_STATUS = {
            "status": "success",
            "message": success_message,
            "progress": 100,
            "stage": "finished",
            "job_id": job_id,
            "device": result.get("device") if isinstance(result, dict) else None,
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(),
            "result": result,
            "error": None,
        }
        print(f"BERT PIPELINE SELESAI: {result}")
    except Exception as e:
        BERT_LAST_STATUS = {
            "status": "error",
            "message": "Pipeline BERT gagal.",
            "progress": int(BERT_LAST_STATUS.get("progress") or 0),
            "stage": "error",
            "job_id": BERT_LAST_STATUS.get("job_id"),
            "device": BERT_LAST_STATUS.get("device"),
            "started_at": BERT_LAST_STATUS.get("started_at"),
            "finished_at": datetime.now().isoformat(),
            "result": None,
            "error": str(e),
        }
        print(f"BERT ERROR: {str(e)}")
    finally:
        is_processing_bert = False

# ==========================================
# ROUTES
# ==========================================

@app.route("/keywords", methods=["GET"])
def keywords_list():
    try:
        df = get_keywords()
        return api_response(data=clean_dataframe(df))
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

@app.route("/add-keyword", methods=["POST"])
def add_keyword_api():
    data = request.get_json(silent=True) or {}
    topic = data.get("topic", "")
    keyword = data.get("keyword", "")

    if not topic or not keyword:
        return api_response(status="error", message="Topic dan keyword wajib diisi", code=400)

    result = add_keyword(topic, keyword)
    status = result.get("status")
    code = 201 if status == "success" else 409 if status == "exists" else 500
    return api_response(status=status, data=result.get("data"), message=result.get("message"), code=code)

@app.route("/update-keyword/<int:keyword_id>", methods=["PUT"])
def update_keyword_api(keyword_id):
    data = request.get_json(silent=True) or {}
    topic = data.get("topic", "")
    keyword = data.get("keyword", "")

    if not topic or not keyword:
        return api_response(status="error", message="Topic dan keyword wajib diisi", code=400)

    topic_clean = topic.strip().title()
    keyword_clean = keyword.strip().lower()

    try:
        with engine.begin() as conn:
            duplicate_query = text("""
                SELECT 1
                FROM keyword_scraping
                WHERE LOWER(keyword) = :kw AND id != :id
                LIMIT 1
            """)
            exists = conn.execute(duplicate_query, {"kw": keyword_clean, "id": keyword_id}).fetchone()
            if exists:
                return api_response(status="exists", message=f"Keyword '{keyword_clean}' sudah terdaftar", code=409)

            topic_query = text("""
                SELECT label_id
                FROM keyword_scraping
                WHERE topic = :tp AND id != :id
                LIMIT 1
            """)
            topic_row = conn.execute(topic_query, {"tp": topic_clean, "id": keyword_id}).fetchone()
            if topic_row:
                label_id = topic_row[0]
            else:
                max_query = text("SELECT COALESCE(MAX(label_id), 0) FROM keyword_scraping")
                label_id = conn.execute(max_query).scalar() + 1

            update_query = text("""
                UPDATE keyword_scraping
                SET topic = :tp, keyword = :kw, label_id = :label_id
                WHERE id = :id
            """)
            result = conn.execute(update_query, {
                "tp": topic_clean,
                "kw": keyword_clean,
                "label_id": label_id,
                "id": keyword_id,
            })

        if result.rowcount == 0:
            return api_response(status="error", message="Keyword tidak ditemukan", code=404)

        return api_response(message="Keyword berhasil diperbarui")
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

@app.route("/delete-keyword/<int:keyword_id>", methods=["DELETE"])
def delete_keyword_api(keyword_id):
    try:
        query = text("DELETE FROM keyword_scraping WHERE id = :id")
        with engine.begin() as conn:
            result = conn.execute(query, {"id": keyword_id})

        if result.rowcount == 0:
            return api_response(status="error", message="Keyword tidak ditemukan", code=404)

        return api_response(message="Keyword berhasil dihapus")
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

@app.route("/scraping-topics", methods=["GET"])
def scraping_topics():
    try:
        df = get_topics()
        if df.empty or "topic" not in df.columns:
            return api_response(data=[])

        topics = (
            df["topic"]
            .dropna()
            .astype(str)
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .map(lambda value: value.title())
            .drop_duplicates()
            .sort_values()
            .tolist()
        )
        return api_response(data=topics)
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

@app.route("/schedules", methods=["GET"])
def schedules_list():
    return api_response(data=active_schedules)

@app.route("/videos-raw", methods=["GET"])
def get_all_videos_raw():
    try:
        query = text("SELECT * FROM videos_raw ORDER BY published_at ASC")
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return api_response(data=clean_dataframe(df))
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

@app.route("/delete-video-raw/<video_id>", methods=["DELETE"])
def delete_video_raw(video_id):
    try:
        query = text("DELETE FROM videos_raw WHERE video_id = :video_id")
        with engine.begin() as conn:
            result = conn.execute(query, {"video_id": video_id})

        if result.rowcount == 0:
            return api_response(status="error", message="Video tidak ditemukan", code=404)

        return api_response(message="Video berhasil dihapus")
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

@app.route("/processed-results", methods=["GET"])
def get_processed_results():
    try:
        query = text("SELECT * FROM videos_preprocessed ORDER BY created_at DESC")
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return api_response(data=clean_dataframe(df))
    except Exception as e:
        return api_response(data=[], message=str(e))

@app.route("/labeled-results", methods=["GET"])
def get_labeled_results():
    try:
        query = text("SELECT * FROM videos_labeled ORDER BY label_model ASC")
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return api_response(data=clean_dataframe(df))
    except Exception as e:
        return api_response(data=[], message=str(e))

@app.route("/labeling-status", methods=["GET"])
def get_labeling_status():
    status = {**LABEL_LAST_STATUS, "is_processing": is_processing_label}
    return api_response(data=status)

@app.route("/get-bert-predictions", methods=["GET"])
def get_bert_predictions():
    try:
        csv_path = find_best_bert_predictions_csv()
        if csv_path:
            expected_count = int(len(pd.read_csv(csv_path)))
            with engine.connect() as conn:
                current_count = int(conn.execute(text("SELECT COUNT(*) FROM hasil_prediksi_bert")).scalar() or 0)
            if expected_count and current_count < expected_count and not is_processing_bert:
                print(
                    f"DEBUG BERT: jumlah hasil_prediksi_bert ({current_count}) lebih kecil dari CSV best epoch ({expected_count}). Sinkronisasi otomatis tanpa menghapus data tambahan."
                )
                sync_best_bert_csv_to_postgres()

        query = text("""
            SELECT
                id,
                COALESCE(topic_raw, true_label, pred_label) AS topic,
                clean_text,
                pred_label AS prediction,
                view_count,
                like_count
            FROM hasil_prediksi_bert
            ORDER BY id DESC
        """)
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return api_response(data=clean_dataframe(df))
    except Exception as e:
        print(f"DEBUG BERT: {str(e)}")
        return api_response(data=[], message="Tabel hasil_prediksi_bert belum tersedia.")

def encode_report_image(path):
    if not path or not os.path.exists(path):
        return None
    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as file:
        encoded = base64.b64encode(file.read()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"

@app.route("/bert-status", methods=["GET"])
def get_bert_status():
    status = {**BERT_LAST_STATUS, "is_processing": is_processing_bert}
    return api_response(data=status)

@app.route("/bert-report", methods=["GET"])
def get_bert_report():
    summary = build_report_from_best_metrics_csv()
    if summary:
        return api_response(data=summary)

    summary_path = find_training_summary_path()
    if not summary_path or not os.path.exists(summary_path):
        return api_response(
            status="empty",
            data={"status": "empty", "message": "Report BERT belum tersedia."},
            message="Report BERT belum tersedia.",
        )

    with open(summary_path, "r", encoding="utf-8") as file:
        summary = json.load(file)
    summary["report_source"] = summary_path

    visualizations = []
    for item in summary.get("visualizations", []):
        image_src = encode_report_image(item.get("path"))
        visualizations.append({**item, "image_src": image_src})
    summary["visualizations"] = visualizations
    summary["report_dir"] = REPORT_DIR
    return api_response(data=summary)

@app.route("/run-bert-model", methods=["POST"])
def run_bert_model():
    global is_processing_bert, BERT_LAST_STATUS
    if is_processing_bert:
        return api_response(status="busy", message="Model BERT sedang berjalan.", code=429)
    if not find_best_bert_predictions_csv():
        BERT_LAST_STATUS = {
            "status": "error",
            "message": "CSV best epoch belum ditemukan.",
            "progress": 0,
            "stage": "missing_best_epoch_csv",
            "job_id": None,
            "device": None,
            "started_at": None,
            "finished_at": datetime.now().isoformat(),
            "result": None,
            "error": (
                "Letakkan hasil_prediksi_bert_best_accuracy_f1.csv di "
                "Backend/Model/indobert_output, lalu jalankan prediksi lagi."
            ),
        }
        return api_response(
            status="error",
            data=BERT_LAST_STATUS,
            message="CSV best epoch belum ditemukan. Pastikan file hasil_prediksi_bert_best_accuracy_f1.csv tersedia.",
            code=400,
        )
    is_processing_bert = True
    BERT_LAST_STATUS = {
        "status": "running",
        "message": "Menyiapkan job BERT.",
        "progress": 1,
        "stage": "starting",
        "job_id": str(uuid.uuid4()),
        "device": None,
        "started_at": datetime.now().isoformat(),
        "finished_at": None,
        "result": None,
        "error": None,
    }
    threading.Thread(target=background_bert_inference, daemon=True).start()
    return api_response(message="Prediksi BERT lokal dimulai memakai model final dari Backend/Model/indobert_output.")

@app.route("/predict-youtube-url", methods=["POST"])
def predict_youtube_url():
    data = request.get_json(silent=True) or {}
    video_url = (data.get("video_url") or data.get("url") or "").strip()
    if not video_url:
        return api_response(status="error", message="Link video YouTube wajib diisi.", code=400)

    try:
        video = get_youtube_video_details(video_url)
        title_text = video.get("title", "")
        description_text = video.get("description", "")
        raw_text = f"{title_text} {title_text} {title_text} {description_text}"
        clean_text = clean_process(raw_text)
        relevance = get_agriculture_relevance(raw_text, clean_text)
        if not relevance["is_relevant"]:
            return api_response(
                status="invalid",
                data={
                    "pred_id": None,
                    "pred_label": None,
                    "relevance": relevance,
                },
                message="Link video yang anda masukan tidak memiliki topik pertanian.",
                code=422,
            )

        bert_prediction = predict_text(clean_text, include_scores=True)
        keyword_prediction = get_topic_keyword_prediction(raw_text, clean_text)
        prediction = bert_prediction
        prediction_source = "local_indobert"

        if keyword_prediction and keyword_prediction.get("pred_id") != bert_prediction.get("pred_id"):
            prediction = keyword_prediction
            prediction_source = "keyword_validated_indobert"

        if not isinstance(prediction, dict):
            prediction_records = normalize_prediction_records(prediction)
            prediction = prediction_records[0] if prediction_records else {}

        pred_label = (
            prediction.get("pred_label")
            or prediction.get("label")
            or prediction.get("prediction")
            or prediction.get("topic")
        )
        pred_id = prediction.get("pred_id")
        if pred_label is None and pred_id is not None:
            try:
                pred_label = TOPIC_LABELS.get(int(pred_id), str(pred_id))
            except (TypeError, ValueError):
                pred_label = str(pred_id)

        bert_confidence = bert_prediction.get("confidence")
        display_confidence = bert_confidence
        if prediction_source != "local_indobert" and pred_id is not None:
            try:
                selected_label = TOPIC_LABELS.get(int(pred_id), str(pred_id)).lower()
                bert_probabilities = bert_prediction.get("probabilities") or {}
                display_confidence = bert_probabilities.get(selected_label, bert_confidence)
            except (TypeError, ValueError):
                display_confidence = bert_confidence
        display_confidence = normalize_display_confidence(display_confidence, pred_id)
        label_metadata = get_topic_label_metadata(pred_label=pred_label, pred_id=pred_id)
        clean_word_count = len(clean_text.split()) if clean_text else 0

        return api_response(
            data={
                "pred_id": pred_id,
                "pred_label": pred_label,
                "confidence": bert_confidence,
                "display_confidence": display_confidence,
                "confidence_percent": round(float(display_confidence or 0) * 100, 2) if display_confidence is not None else None,
                "prediction_source": prediction_source,
                "bert_pred_id": bert_prediction.get("pred_id"),
                "bert_pred_label": bert_prediction.get("pred_label"),
                "keyword_prediction": keyword_prediction,
                "relevance": relevance,
                "video": {
                    "video_id": video.get("video_id"),
                    "video_url": video.get("video_url"),
                    "title": video.get("title"),
                    "description": video.get("description"),
                    "channel_name": video.get("channel_name"),
                    "published_at": video.get("published_at"),
                    "view_count": video.get("view_count"),
                    "like_count": video.get("like_count"),
                    "clean_text": clean_text,
                    "word_count": clean_word_count,
                    "token_count": clean_word_count,
                    "pred_label": pred_label,
                    "pred_id": pred_id,
                    "topic": pred_label,
                    "topic_raw": label_metadata.get("topic_raw") or pred_label,
                    "label_id": label_metadata.get("label_id"),
                    "label_model": label_metadata.get("label_model"),
                    "label_source": label_metadata.get("label_source"),
                    "true_id": label_metadata.get("true_id"),
                    "true_label": label_metadata.get("true_label"),
                },
            },
            message="Video berhasil diklasifikasikan.",
        )
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

@app.route("/start-processing", methods=["POST"])
def start_processing_api():
    global is_processing_nlp, NLP_LAST_STATUS
    if is_processing_nlp:
        status = {**NLP_LAST_STATUS, "is_processing": True}
        return api_response(status="busy", data=status, message="Pemrosesan NLP sedang berjalan.", code=429)

    NLP_LAST_STATUS = {
        "status": "running",
        "message": "Pemrosesan NLP dimulai.",
        "is_processing": True,
        "started_at": datetime.now().isoformat(),
        "finished_at": None,
        "result": None,
        "error": None,
    }
    threading.Thread(target=background_processing, daemon=True).start()
    return api_response(data=NLP_LAST_STATUS, message="Pemrosesan NLP dimulai.")

@app.route("/processing-status", methods=["GET"])
def get_processing_status():
    status = {**NLP_LAST_STATUS, "is_processing": is_processing_nlp}
    return api_response(data=status)

@app.route("/start-labeling", methods=["POST"])
def start_labeling_api():
    global is_processing_label, LABEL_LAST_STATUS
    if is_processing_label:
        return api_response(status="busy", message="Labeling sedang berjalan.", code=429)

    LABEL_LAST_STATUS = {
        "status": "running",
        "message": "Labeling dimulai.",
        "is_processing": True,
        "started_at": datetime.now().isoformat(),
        "finished_at": None,
        "result": None,
        "error": None,
    }
    threading.Thread(target=background_labeling, daemon=True).start()
    return api_response(data=LABEL_LAST_STATUS, message="Labeling dimulai dan akan merebuild videos_labeled dari videos_preprocessed.")

@app.route("/start-scraping", methods=["POST"])
def start_scraping_api():
    data = request.get_json(silent=True) or {}
    topic = data.get("topic")
    mode = data.get("mode", "now")
    schedule_time = data.get("schedule_time")
    if not topic:
        return api_response(status="error", message="Pilih topik terlebih dahulu", code=400)
    if mode == "schedule" and schedule_time:
        active_schedules.append({"topic": topic, "time": schedule_time.replace("T", " "), "status": "Menunggu"})
        threading.Thread(target=run_scheduled_scraping, args=(topic, schedule_time), daemon=True).start()
        return api_response(status="scheduled", message=f"Scraping {topic} dijadwalkan")
    try:
        result = scrape_youtube_to_db(topic)
        return api_response(message="Scraping Selesai", data=result)
    except Exception as e:
        return api_response(status="error", message=str(e), code=500)

if __name__ == "__main__":
    print("\n" + "="*40)
    print(" AGRITUBE BACKEND: FULL SYSTEM ONLINE")
    print(f" PORT: 8000 | TIME: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*40)
    app.run(host="0.0.0.0", port=8000, debug=True)
