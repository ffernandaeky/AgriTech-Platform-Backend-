import os
import json
import time
import re
from datetime import datetime

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sqlalchemy import bindparam, create_engine, text
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

DB_URI = os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:1919@localhost:5434/youtube_agriculture")
MODEL_NAME = os.getenv("BERT_BASE_MODEL", "indobenchmark/indobert-base-p1")
OUTPUT_DIR = os.getenv("BERT_OUTPUT_DIR", os.path.join(BASE_DIR, "indobert_output"))
REPORT_DIR = os.getenv("BERT_REPORT_DIR", os.path.join(BASE_DIR, "bert_reports"))
SUMMARY_PATH = os.path.join(REPORT_DIR, "report_summary.json")

MAX_LEN = int(os.getenv("BERT_MAX_LEN", "256"))
BATCH_SIZE = int(os.getenv("BERT_BATCH_SIZE", "16"))
PREDICT_BATCH_SIZE = int(os.getenv("BERT_PREDICT_BATCH_SIZE", "32"))
LR = float(os.getenv("BERT_LR", "2e-5"))
EPOCH_LIST = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ID2LABEL = {
    0: "pengendalian hama",
    1: "pemupukan",
    2: "irigasi",
    3: "budidaya organik",
    4: "hidroponik",
}

CANONICAL_TOPIC_TERMS = {
    0: ["pengendalian hama", "hama", "pestisida", "insektisida", "fungisida", "penyakit tanaman"],
    1: ["pemupukan", "pupuk", "npk", "urea", "kompos", "dosis pupuk", "nutrisi tanaman"],
    2: ["irigasi", "pengairan", "saluran air", "air sawah", "irigasi tetes", "drainase"],
    3: ["budidaya organik", "organik", "pupuk organik", "pertanian organik", "kompos organik"],
    4: ["hidroponik", "nutrisi hidroponik", "ab mix", "rockwool", "wick system", "nft hidroponik"],
}

_TOKENIZER = None
_MODEL = None


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def get_engine():
    return create_engine(DB_URI, pool_pre_ping=True)


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


def load_labeled_data(limit=None):
    limit_sql = "LIMIT :limit" if limit else ""
    query = text(f"""
        SELECT
            video_id, video_url, channel_name, published_at, view_count, like_count,
            title, description, clean_text, word_count, token_count, topic_raw,
            created_at, label_id, label_model, label_source
        FROM videos_labeled
        WHERE clean_text IS NOT NULL
          AND label_model IS NOT NULL
        ORDER BY created_at DESC
        {limit_sql}
    """)
    params = {"limit": int(limit)} if limit else {}
    with get_engine().connect() as conn:
        df = pd.read_sql(query, conn, params=params)

    if df.empty:
        raise ValueError("Tabel videos_labeled kosong atau belum memiliki clean_text dan label.")

    df = df.dropna(subset=["clean_text", "label_model"]).copy()
    df["label_model"] = df["label_model"].astype(int)
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("Tidak ada label_model pada videos_labeled.")

    return df


def split_dataset(df):
    df_train_temp, df_eval = train_test_split(
        df,
        test_size=0.15,
        random_state=42,
        stratify=df["label_model"],
    )
    df_train, df_test = train_test_split(
        df_train_temp,
        test_size=0.17647,
        random_state=42,
        stratify=df_train_temp["label_model"],
    )
    return df_train.reset_index(drop=True), df_test.reset_index(drop=True), df_eval.reset_index(drop=True)


def build_loaders(df_train, df_test, df_eval, tokenizer):
    train_ds = TextDataset(df_train["clean_text"], df_train["label_model"], tokenizer, MAX_LEN)
    test_ds = TextDataset(df_test["clean_text"], df_test["label_model"], tokenizer, MAX_LEN)
    eval_ds = TextDataset(df_eval["clean_text"], df_eval["label_model"], tokenizer, MAX_LEN)

    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False),
        DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False),
    )


def evaluate_model(model, loader):
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            pred = torch.argmax(outputs.logits, dim=-1)

            preds.extend(pred.cpu().numpy().tolist())
            trues.extend(labels.cpu().numpy().tolist())

    report_dict = classification_report(
        trues,
        preds,
        labels=list(ID2LABEL.keys()),
        target_names=list(ID2LABEL.values()),
        output_dict=True,
        zero_division=0,
    )

    return {
        "preds": preds,
        "trues": trues,
        "accuracy": accuracy_score(trues, preds),
        "precision": precision_score(trues, preds, average="weighted", zero_division=0),
        "recall": recall_score(trues, preds, average="weighted", zero_division=0),
        "f1_score": f1_score(trues, preds, average="weighted"),
        "report": classification_report(
        trues,
        preds,
        labels=list(ID2LABEL.keys()),
        target_names=list(ID2LABEL.values()),
        zero_division=0,
    ),
        "report_dict": report_dict,
    }


def save_label_distribution_plot(df_train, df_test, df_eval):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sets = [(df_train, "Training"), (df_test, "Testing"), (df_eval, "Evaluation")]

    for idx, (data, title) in enumerate(sets):
        sns.countplot(x="label_model", data=data, ax=axes[idx], hue="label_model", palette="viridis", legend=False)
        axes[idx].set_title(f"Distribusi Label - {title}")
        axes[idx].set_xlabel("Label")
        axes[idx].set_ylabel("Jumlah")
        axes[idx].set_xticks(sorted(data["label_model"].unique()))
        axes[idx].set_xticklabels([ID2LABEL[int(label)] for label in sorted(data["label_model"].unique())], rotation=45)

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, "label_distribution.png")
    plt.savefig(path, dpi=160)
    plt.close(fig)
    return path


def save_results_plot(results_df):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(results_df["max_epoch"], results_df["best_test_f1"], marker="o", color="green")
    ax.set_title("Tren F1 Testing Terbaik per Maksimal Epoch")
    ax.set_xlabel("Maksimal Epoch")
    ax.set_ylabel("Weighted F1")
    ax.grid(True)
    path = os.path.join(REPORT_DIR, "epoch_f1_trend.png")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close(fig)
    return path


def save_confusion_matrix(trues, preds, filename, title):
    cm = confusion_matrix(trues, preds, labels=list(ID2LABEL.keys()))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=list(ID2LABEL.values()),
        yticklabels=list(ID2LABEL.values()),
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("True")
    plt.tight_layout()
    path = os.path.join(REPORT_DIR, filename)
    plt.savefig(path, dpi=160)
    plt.close(fig)
    return path


def train_for_max_epoch(max_epoch, train_loader, test_loader, tokenizer):
    print(f"\n>>> Memulai Fine-Tuning untuk Maksimal {max_epoch} Epoch")
    started = time.time()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(ID2LABEL),
    ).to(DEVICE)

    train_labels = np.array(train_loader.dataset.labels, dtype=int)
    unique_labels = np.unique(train_labels)
    cw_partial = compute_class_weight(
        class_weight="balanced",
        classes=unique_labels,
        y=train_labels,
    )
    cw_full = np.ones(len(ID2LABEL))
    for idx, label in enumerate(unique_labels):
        cw_full[int(label)] = cw_partial[idx]

    class_weights = torch.tensor(cw_full, dtype=torch.float).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * max_epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_test_f1 = -1.0
    best_test_metrics = None
    train_losses = []
    test_f1s = []
    epoch_history = []
    model_path = f"{OUTPUT_DIR}_epoch_{max_epoch}"

    for epoch in range(1, max_epoch + 1):
        print(f"\nEpoch {epoch}/{max_epoch}")
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        test_metrics = evaluate_model(model, test_loader)
        train_losses.append(avg_loss)
        test_f1s.append(test_metrics["f1_score"])
        epoch_history.append({
            "epoch": epoch,
            "loss": float(avg_loss),
            "testing_accuracy": float(test_metrics["accuracy"]),
            "testing_precision": float(test_metrics["precision"]),
            "testing_recall": float(test_metrics["recall"]),
            "testing_f1": float(test_metrics["f1_score"]),
        })

        print(f"Loss: {avg_loss:.4f}")
        print(f"Test F1: {test_metrics['f1_score']:.4f}")

        if test_metrics["f1_score"] > best_test_f1:
            best_test_f1 = test_metrics["f1_score"]
            best_test_metrics = test_metrics
            model.save_pretrained(model_path)
            tokenizer.save_pretrained(model_path)
            print(f">>> Model terbaik untuk max epoch {max_epoch} disimpan: {model_path}")

    return {
        "epoch": max_epoch,
        "max_epoch": max_epoch,
        "best_test_f1": best_test_f1,
        "best_test_accuracy": best_test_metrics["accuracy"] if best_test_metrics else 0.0,
        "train_losses": train_losses,
        "test_f1s": test_f1s,
        "epoch_history": epoch_history,
        "waktu_menit": round((time.time() - started) / 60, 2),
        "model_path": model_path,
    }


def predict_dataframe(model, tokenizer, df_source):
    texts = df_source["clean_text"].fillna("").astype(str).tolist()
    pred_ids = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), PREDICT_BATCH_SIZE):
            batch_texts = texts[start:start + PREDICT_BATCH_SIZE]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=MAX_LEN,
            )
            inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
            outputs = model(**inputs)
            pred_ids.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())

    result_df = df_source.copy()
    result_df["pred_id"] = pred_ids
    result_df["true_id"] = result_df["label_model"].astype(int)
    result_df["pred_label"] = [ID2LABEL.get(int(pred_id), str(pred_id)) for pred_id in pred_ids]
    result_df["true_label"] = [ID2LABEL.get(int(true_id), str(true_id)) for true_id in result_df["true_id"]]
    result_df["status"] = result_df.apply(lambda row: "Benar" if row["pred_id"] == row["true_id"] else "Salah", axis=1)
    result_df["label_source"] = "local_indobert_research"
    result_df["created_at"] = datetime.now()
    return result_df


def clean_nullable_number(value):
    if pd.isna(value) or value == "":
        return None
    try:
        return int(float(value))
    except Exception:
        return None


def clean_nullable_float(value):
    if pd.isna(value) or value == "":
        return None
    try:
        return float(value)
    except Exception:
        return None


def save_predictions_to_postgres(pred_df):
    if pred_df.empty:
        return 0

    columns = [
        "video_id", "video_url", "channel_name", "published_at", "view_count", "like_count",
        "title", "description", "clean_text", "word_count", "token_count", "topic_raw",
        "created_at", "label_id", "label_model", "label_source", "pred_id", "true_id",
        "pred_label", "true_label", "status", "dataset_split", "best_epoch", "best_model_path",
        "best_selection_score", "best_testing_accuracy", "best_testing_precision",
        "best_testing_recall", "best_testing_f1_score", "best_evaluation_selection_score",
        "best_evaluation_accuracy", "best_evaluation_precision", "best_evaluation_recall",
        "best_evaluation_f1_score", "model_selection_criteria", "classification_model",
    ]
    int_columns = {
        "view_count", "like_count", "word_count", "token_count", "label_id",
        "label_model", "pred_id", "true_id", "best_epoch",
    }
    float_columns = {
        "best_selection_score", "best_testing_accuracy", "best_testing_precision",
        "best_testing_recall", "best_testing_f1_score", "best_evaluation_selection_score",
        "best_evaluation_accuracy", "best_evaluation_precision", "best_evaluation_recall",
        "best_evaluation_f1_score",
    }
    rows = []
    for _, row in pred_df.iterrows():
        item = {col: row.get(col) for col in columns}
        for key in int_columns:
            item[key] = clean_nullable_number(item.get(key))
        for key in float_columns:
            item[key] = clean_nullable_float(item.get(key))
        for key, value in list(item.items()):
            if pd.isna(value):
                item[key] = None
        if item.get("video_id"):
            rows.append(item)

    # Tabel hasil_prediksi_bert di beberapa setup tidak punya UNIQUE(video_id),
    # jadi hindari ON CONFLICT dan lakukan replace manual dalam satu transaksi.
    delete_query = text("""
        DELETE FROM hasil_prediksi_bert
        WHERE video_id IN :video_ids
    """).bindparams(bindparam("video_ids", expanding=True))

    select_existing_query = text(f"""
        SELECT {", ".join(columns)}
        FROM hasil_prediksi_bert
        WHERE video_id IN :video_ids
    """).bindparams(bindparam("video_ids", expanding=True))

    query = text("""
        INSERT INTO hasil_prediksi_bert
        (video_id, video_url, channel_name, published_at, view_count, like_count, title, description,
         clean_text, word_count, token_count, topic_raw, created_at, label_id, label_model, label_source,
         pred_id, true_id, pred_label, true_label, status, dataset_split, best_epoch, best_model_path,
         best_selection_score, best_testing_accuracy, best_testing_precision, best_testing_recall,
         best_testing_f1_score, best_evaluation_selection_score, best_evaluation_accuracy,
         best_evaluation_precision, best_evaluation_recall, best_evaluation_f1_score,
         model_selection_criteria, classification_model)
        VALUES
        (:video_id, :video_url, :channel_name, :published_at, :view_count, :like_count, :title, :description,
         :clean_text, :word_count, :token_count, :topic_raw, :created_at, :label_id, :label_model, :label_source,
         :pred_id, :true_id, :pred_label, :true_label, :status, :dataset_split, :best_epoch, :best_model_path,
         :best_selection_score, :best_testing_accuracy, :best_testing_precision, :best_testing_recall,
         :best_testing_f1_score, :best_evaluation_selection_score, :best_evaluation_accuracy,
         :best_evaluation_precision, :best_evaluation_recall, :best_evaluation_f1_score,
         :model_selection_criteria, :classification_model)
    """)

    rows = list({row["video_id"]: row for row in rows}.values())
    if not rows:
        return 0
    video_ids = [row["video_id"] for row in rows if row.get("video_id")]
    with get_engine().begin() as conn:
        existing_rows = conn.execute(select_existing_query, {"video_ids": video_ids}).mappings().all() if video_ids else []
        existing_by_video_id = {}
        for existing in existing_rows:
            existing_by_video_id.setdefault(existing.get("video_id"), dict(existing))

        merged_rows = []
        for row in rows:
            existing = existing_by_video_id.get(row.get("video_id"), {})
            merged_rows.append({
                col: row.get(col) if row.get(col) is not None else existing.get(col)
                for col in columns
            })

        if video_ids:
            conn.execute(delete_query, {"video_ids": video_ids})
        conn.execute(query, merged_rows)

    return len(rows)


def load_topic_keywords():
    query = text("""
        SELECT DISTINCT topic, label_id, keyword
        FROM keyword_scraping
        WHERE topic IS NOT NULL
          AND label_id IS NOT NULL
          AND keyword IS NOT NULL
        ORDER BY label_id ASC
    """)
    try:
        with get_engine().connect() as conn:
            df = pd.read_sql(query, conn)
    except Exception:
        return []

    rows = []
    for _, row in df.iterrows():
        try:
            label_id = int(row.get("label_id"))
        except Exception:
            continue
        rows.append({
            "topic": str(row.get("topic") or "").strip(),
            "label_model": label_id - 1,
            "keyword": str(row.get("keyword") or "").strip().lower(),
        })
    return rows


def normalize_for_keyword_match(text_value):
    text_value = "" if text_value is None else str(text_value).lower()
    text_value = re.sub(r"http\S+|www\S+|@\w+|#\w+|\d+|[^\w\s]", " ", text_value)
    return re.sub(r"\s+", " ", text_value).strip()


def count_phrase(text_value, phrase):
    if not text_value or not phrase:
        return 0
    return len(re.findall(rf"(?<!\w){re.escape(phrase)}(?!\w)", text_value))


def get_keyword_topic_prediction(raw_text, clean_text=None):
    raw_norm = normalize_for_keyword_match(raw_text)
    clean_norm = normalize_for_keyword_match(clean_text)
    if not raw_norm and not clean_norm:
        return None

    scores = {}
    topics = {}

    for label_model, terms in CANONICAL_TOPIC_TERMS.items():
        topic_score = 0
        for term in terms:
            term_norm = normalize_for_keyword_match(term)
            if not term_norm:
                continue
            weight = 10 if term_norm == ID2LABEL.get(label_model) else 6
            topic_score += count_phrase(raw_norm, term_norm) * weight
            if clean_norm:
                topic_score += count_phrase(clean_norm, term_norm) * max(2, weight // 2)
        if topic_score:
            scores[label_model] = scores.get(label_model, 0) + topic_score
            topics[label_model] = ID2LABEL.get(label_model, str(label_model))

    if not scores:
        return None

    pred_id, score = max(scores.items(), key=lambda pair: pair[1])
    if score < 3:
        return None

    return {
        "pred_id": int(pred_id),
        "pred_label": topics.get(pred_id) or ID2LABEL.get(int(pred_id), str(pred_id)),
        "keyword_score": int(score),
    }


def load_inference_model(model_dir=OUTPUT_DIR):
    global _TOKENIZER, _MODEL

    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(model_dir)
    if _MODEL is None:
        _MODEL = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
        _MODEL.eval()

    return _TOKENIZER, _MODEL


def predict_text(text_value, model_dir=OUTPUT_DIR, max_len=128, include_scores=False):
    tokenizer, model = load_inference_model(model_dir)
    clean_text = "" if text_value is None else str(text_value).strip()
    if not clean_text:
        return {"pred_id": None, "pred_label": None}

    inputs = tokenizer(
        clean_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_len,
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1).cpu().squeeze(0)
        pred_id = int(torch.argmax(probabilities, dim=-1).item())

    result = {"pred_id": pred_id, "pred_label": ID2LABEL.get(pred_id, str(pred_id))}
    if include_scores:
        result["confidence"] = float(probabilities[pred_id].item())
        result["probabilities"] = {
            ID2LABEL.get(int(idx), str(idx)): float(value)
            for idx, value in enumerate(probabilities.tolist())
        }
    return result


def predict_text_with_keyword_override(raw_text, clean_text=None, model_dir=OUTPUT_DIR, max_len=128):
    text_for_model = clean_text if clean_text else raw_text
    bert_prediction = predict_text(text_for_model, model_dir=model_dir, max_len=max_len, include_scores=True)
    keyword_prediction = get_keyword_topic_prediction(raw_text, clean_text)

    if keyword_prediction and keyword_prediction.get("pred_id") != bert_prediction.get("pred_id"):
        return {
            **keyword_prediction,
            "bert_pred_id": bert_prediction.get("pred_id"),
            "bert_pred_label": bert_prediction.get("pred_label"),
            "bert_confidence": bert_prediction.get("confidence"),
            "prediction_source": "keyword_override_local_indobert",
        }

    return {**bert_prediction, "prediction_source": "local_indobert"}


def run_prediction_pipeline(limit=None):
    ensure_dirs()
    started = datetime.now()
    df = load_labeled_data(limit=limit)
    tokenizer, model = load_inference_model(OUTPUT_DIR)
    pred_df = predict_dataframe(model, tokenizer, df)
    saved_count = save_predictions_to_postgres(pred_df)

    output_path = os.path.join(REPORT_DIR, "local_predictions.csv")
    pred_df.to_csv(output_path, index=False)

    accuracy = accuracy_score(pred_df["true_id"], pred_df["pred_id"]) if not pred_df.empty else 0
    precision = precision_score(pred_df["true_id"], pred_df["pred_id"], average="weighted", zero_division=0) if not pred_df.empty else 0
    recall = recall_score(pred_df["true_id"], pred_df["pred_id"], average="weighted", zero_division=0) if not pred_df.empty else 0
    f1 = f1_score(pred_df["true_id"], pred_df["pred_id"], average="weighted", zero_division=0) if not pred_df.empty else 0
    report = classification_report(
        pred_df["true_id"],
        pred_df["pred_id"],
        labels=list(ID2LABEL.keys()),
        target_names=list(ID2LABEL.values()),
        zero_division=0,
    ) if not pred_df.empty else ""

    finished = datetime.now()
    summary = {
        "status": "success",
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "duration": str(finished - started),
        "device": str(DEVICE),
        "dataset": {
            "total": int(len(df)),
            "training": 0,
            "testing": 0,
            "evaluation": int(len(df)),
        },
        "training": {"results": []},
        "testing": {
            "best_epoch": None,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "classification_report": report,
        },
        "evaluation": {
            "best_epoch": None,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "classification_report": report,
        },
        "outputs": {
            "saved_predictions": int(saved_count),
            "report_dir": REPORT_DIR,
            "evaluation_predictions_csv": output_path,
        },
        "visualizations": [],
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def run_research_pipeline(limit=None, epoch_list=None):
    ensure_dirs()
    started = datetime.now()
    epoch_list = epoch_list or EPOCH_LIST

    print("\n" + "=" * 70)
    print("INDOBERT RESEARCH PIPELINE DIMULAI")
    print("Waktu mulai :", started)
    print("Device      :", DEVICE)
    print("Epoch list  :", epoch_list)
    print("=" * 70)

    df = load_labeled_data(limit=limit)
    print(f"Total data ditemukan: {len(df)}")
    print("\n=== Statistik Dataset ===")
    print(df["label_model"].value_counts().sort_index().rename(index=ID2LABEL))

    df_train, df_test, df_eval = split_dataset(df)
    print("\n=== Hasil Pembagian Data (70/15/15) ===")
    print(f"Jumlah Data Training   : {len(df_train)}")
    print(f"Jumlah Data Testing    : {len(df_test)}")
    print(f"Jumlah Data Evaluation : {len(df_eval)}")

    distribution_plot = save_label_distribution_plot(df_train, df_test, df_eval)
    print("Plot distribusi label:", distribution_plot)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader, test_loader, eval_loader = build_loaders(df_train, df_test, df_eval, tokenizer)

    results = []
    for max_epoch in epoch_list:
        results.append(train_for_max_epoch(max_epoch, train_loader, test_loader, tokenizer))

    results_df = pd.DataFrame(results)
    results_path = os.path.join(REPORT_DIR, "epoch_results.csv")
    results_df[["max_epoch", "best_test_f1", "best_test_accuracy", "waktu_menit", "model_path"]].to_csv(results_path, index=False)
    trend_plot = save_results_plot(results_df)

    print("\n=== RINGKASAN HASIL TRAINING ===")
    print(results_df[["max_epoch", "best_test_f1", "best_test_accuracy", "waktu_menit"]])
    print("File ringkasan:", results_path)
    print("Plot trend F1:", trend_plot)

    test_results = []
    eval_results = []
    for row in results:
        max_epoch = row["max_epoch"]
        model_path = row["model_path"]
        model = AutoModelForSequenceClassification.from_pretrained(model_path).to(DEVICE)

        test_metrics = evaluate_model(model, test_loader)
        eval_metrics = evaluate_model(model, eval_loader)

        test_results.append({"max_epoch": max_epoch, **test_metrics, "model_path": model_path})
        eval_results.append({"max_epoch": max_epoch, **eval_metrics, "model_path": model_path})

    test_res_df = pd.DataFrame([
        {"max_epoch": item["max_epoch"], "accuracy": item["accuracy"], "f1_score": item["f1_score"], "model_path": item["model_path"]}
        for item in test_results
    ])
    eval_res_df = pd.DataFrame([
        {"max_epoch": item["max_epoch"], "accuracy": item["accuracy"], "f1_score": item["f1_score"], "model_path": item["model_path"]}
        for item in eval_results
    ])
    test_res_df.to_csv(os.path.join(REPORT_DIR, "testing_results.csv"), index=False)
    eval_res_df.to_csv(os.path.join(REPORT_DIR, "evaluation_results.csv"), index=False)

    best_test = max(test_results, key=lambda item: item["f1_score"])
    final_eval = next(item for item in eval_results if item["max_epoch"] == best_test["max_epoch"])

    print("\n=== TABEL HASIL TESTING ===")
    print(test_res_df)
    print("\n=== TABEL HASIL EVALUATION FINAL ===")
    print(eval_res_df)

    print("\n=== LAPORAN TESTING TERBAIK ===")
    print(f"Best Testing Epoch: {best_test['max_epoch']}")
    print(f"Accuracy: {best_test['accuracy']:.4f}")
    print(f"F1-score: {best_test['f1_score']:.4f}")
    print(best_test["report"])

    print("\n=== LAPORAN EVALUASI AKHIR (MODEL TERBAIK) ===")
    print(f"Model terbaik berdasarkan Testing Epoch: {final_eval['max_epoch']}")
    print(f"Accuracy: {final_eval['accuracy']:.4f}")
    print(f"F1-score: {final_eval['f1_score']:.4f}")
    print(final_eval["report"])

    test_cm = save_confusion_matrix(
        best_test["trues"],
        best_test["preds"],
        "confusion_matrix_testing_best.png",
        f"Confusion Matrix Testing Terbaik (Epoch {best_test['max_epoch']})",
    )
    eval_cm = save_confusion_matrix(
        final_eval["trues"],
        final_eval["preds"],
        "confusion_matrix_evaluation_best.png",
        f"Confusion Matrix Final (Best Epoch: {final_eval['max_epoch']})",
    )
    print("Confusion matrix testing:", test_cm)
    print("Confusion matrix evaluation:", eval_cm)

    best_model = AutoModelForSequenceClassification.from_pretrained(best_test["model_path"]).to(DEVICE)
    best_tokenizer = AutoTokenizer.from_pretrained(best_test["model_path"])
    df_final_output = predict_dataframe(best_model, best_tokenizer, df_eval)
    saved_count = save_predictions_to_postgres(df_final_output)

    final_output_path = os.path.join(REPORT_DIR, "evaluation_predictions_best.csv")
    df_final_output.to_csv(final_output_path, index=False)

    finished = datetime.now()
    summary = {
        "status": "success",
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "duration": str(finished - started),
        "device": str(DEVICE),
        "dataset": {
            "total": int(len(df)),
            "training": int(len(df_train)),
            "testing": int(len(df_test)),
            "evaluation": int(len(df_eval)),
            "label_distribution": {
                ID2LABEL[int(label)]: int(count)
                for label, count in df["label_model"].value_counts().sort_index().items()
            },
        },
        "training": {
            "epoch_list": [int(item) for item in epoch_list],
            "results": [
                {
                    "max_epoch": int(row["max_epoch"]),
                    "best_test_accuracy": float(row["best_test_accuracy"]),
                    "best_test_f1": float(row["best_test_f1"]),
                    "waktu_menit": float(row["waktu_menit"]),
                    "model_path": row["model_path"],
                    "epoch_history": row["epoch_history"],
                }
                for row in results
            ],
        },
        "testing": {
            "best_epoch": int(best_test["max_epoch"]),
            "accuracy": float(best_test["accuracy"]),
            "precision": float(best_test["precision"]),
            "recall": float(best_test["recall"]),
            "f1_score": float(best_test["f1_score"]),
            "classification_report": best_test["report"],
            "classification_report_dict": best_test["report_dict"],
        },
        "evaluation": {
            "best_epoch": int(final_eval["max_epoch"]),
            "accuracy": float(final_eval["accuracy"]),
            "precision": float(final_eval["precision"]),
            "recall": float(final_eval["recall"]),
            "f1_score": float(final_eval["f1_score"]),
            "classification_report": final_eval["report"],
            "classification_report_dict": final_eval["report_dict"],
        },
        "outputs": {
            "saved_predictions": int(saved_count),
            "report_dir": REPORT_DIR,
            "results_csv": results_path,
            "testing_results_csv": os.path.join(REPORT_DIR, "testing_results.csv"),
            "evaluation_results_csv": os.path.join(REPORT_DIR, "evaluation_results.csv"),
            "evaluation_predictions_csv": final_output_path,
        },
        "visualizations": [
            {"title": "Distribusi Label Training Testing Evaluation", "path": distribution_plot},
            {"title": "Trend F1 Testing per Epoch", "path": trend_plot},
            {"title": "Confusion Matrix Testing Terbaik", "path": test_cm},
            {"title": "Confusion Matrix Evaluation Terbaik", "path": eval_cm},
        ],
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\n=== SIMPAN OUTPUT PREDIKSI ===")
    print(f"{saved_count} hasil prediksi tersimpan ke tabel hasil_prediksi_bert.")
    print("File prediksi evaluation:", final_output_path)
    print("Statistik Prediksi:")
    print(df_final_output["status"].value_counts())
    print("\nPIPELINE SELESAI")
    print("Waktu selesai :", finished)
    print("Durasi total  :", finished - started)

    return summary


def main():
    run_research_pipeline()


if __name__ == "__main__":
    main()
