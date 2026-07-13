import pandas as pd
from sqlalchemy import create_engine, text
from datetime import datetime
import os

# ==========================================
# CONFIGURATION
# ==========================================
# Config database (Seragam dengan scraping & pemrosesan_data.py)
DB_URI = os.getenv("DATABASE_URL", "postgresql://postgres:1919@localhost:5434/youtube_agriculture")
engine = create_engine(DB_URI, pool_pre_ping=True)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def load_topic_mappings():
    """
    Mengambil mapping topic ke label_id (untuk DB) dan label_model (untuk AI).
    Output: Dictionary dengan dua info sekaligus.
    """
    query = text("SELECT DISTINCT topic, label_id FROM keyword_scraping")
    try:
        with engine.connect() as conn:
            topic_df = pd.read_sql(query, conn)
        
        # Buat mapping Topic -> { 'db_id': X, 'model_idx': X-1 }
        mapping = {}
        for _, row in topic_df.iterrows():
            if pd.isna(row["topic"]) or pd.isna(row["label_id"]):
                continue
            t_name = str(row["topic"]).lower().strip()
            if not t_name:
                continue
            mapping[t_name] = {
                "db_id": int(row["label_id"]),
                "model_idx": int(row["label_id"]) - 1
            }
        return mapping
    except Exception as e:
        print(f"[{datetime.now()}] Error load_topic_mappings: {e}")
        return {}

# ==========================================
# MAIN LABELING PIPELINE
# ==========================================

def process_labeling_pipeline(rebuild=True):
    print(f"\n--- YOUTUBE AGRICULTURE DATA LABELING SYSTEM ---")
    print(f"Waktu eksekusi: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    summary = {
        "status": "running",
        "source_table": "videos_preprocessed",
        "target_table": "videos_labeled",
        "rebuild": bool(rebuild),
        "source_rows": 0,
        "mapped_rows": 0,
        "failed_rows": 0,
        "inserted_rows": 0,
        "target_rows": 0,
        "unmapped_topics": [],
        "started_at": datetime.now().isoformat(),
        "finished_at": None,
        "error": None,
    }

    try:
        mappings = load_topic_mappings()
        if not mappings:
            raise RuntimeError("Gagal mengambil data mapping dari keyword_scraping.")

        with engine.connect() as conn:
            df = pd.read_sql(text("SELECT * FROM videos_preprocessed"), conn)

        summary["source_rows"] = int(len(df))
        if df.empty:
            summary.update({"status": "empty", "finished_at": datetime.now().isoformat()})
            print("LOG: Tabel videos_preprocessed kosong. Jalankan pemrosesan_data.py dulu.")
            return summary

        print(f"LOG: Memproses {len(df)} data dari videos_preprocessed...")

        df["topic_norm"] = df["topic_raw"].astype(str).str.lower().str.strip()
        df["label_id"] = df["topic_norm"].apply(lambda x: mappings[x]["db_id"] if x in mappings else None)
        df["label_model"] = df["topic_norm"].apply(lambda x: mappings[x]["model_idx"] if x in mappings else None)

        total_initial = len(df)
        unmapped_df = df[df["label_id"].isna() | df["label_model"].isna()].copy()
        summary["failed_rows"] = int(len(unmapped_df))
        if not unmapped_df.empty:
            unmapped_topics = (
                unmapped_df["topic_raw"]
                .fillna("-")
                .astype(str)
                .value_counts()
                .reset_index()
                .rename(columns={"index": "topic_raw", "topic_raw": "count"})
            )
            summary["unmapped_topics"] = unmapped_topics.to_dict(orient="records")
            print(f"WARN: {len(unmapped_df)} data gagal dilabeli karena topik tidak terdaftar.")
            print(unmapped_topics.head(20))

        df = df.dropna(subset=["label_id", "label_model"]).copy()
        df["label_id"] = df["label_id"].astype(int)
        df["label_model"] = df["label_model"].astype(int)
        df["label_source"] = "topic_mapping_auto"
        summary["mapped_rows"] = int(len(df))

        if df.empty:
            summary.update({"status": "empty", "finished_at": datetime.now().isoformat()})
            print("LOG: Tidak ada data yang berhasil dipetakan ke label.")
            return summary

        final_cols = [
            "video_id", "video_url", "channel_name", "published_at",
            "view_count", "like_count", "title", "description",
            "clean_text", "word_count", "token_count", "topic_raw",
            "created_at", "label_id", "label_model", "label_source",
        ]
        missing_cols = [col for col in final_cols if col not in df.columns]
        if missing_cols:
            raise RuntimeError(f"Kolom wajib tidak ada di videos_preprocessed: {missing_cols}")

        df_final = df[final_cols].copy()
        df_final = df_final.drop_duplicates(subset=["video_id"], keep="last")

        with engine.begin() as conn:
            if rebuild:
                print("LOG: Rebuild aktif. Mengosongkan videos_labeled agar sinkron dengan videos_preprocessed...")
                conn.execute(text("DELETE FROM videos_labeled"))
            else:
                existing = pd.read_sql(text("SELECT video_id FROM videos_labeled"), conn)
                df_final = df_final[~df_final["video_id"].isin(existing["video_id"])]

            if not df_final.empty:
                print(f"LOG: Menyimpan {len(df_final)} baris data ke videos_labeled...")
                df_final.to_sql(
                    "videos_labeled",
                    conn,
                    if_exists="append",
                    index=False,
                    method="multi",
                )

            target_rows = conn.execute(text("SELECT COUNT(*) FROM videos_labeled")).scalar()

        summary["inserted_rows"] = int(len(df_final))
        summary["target_rows"] = int(target_rows or 0)
        summary["status"] = "success"
        summary["finished_at"] = datetime.now().isoformat()

        print("SUCCESS: Proses labeling selesai.")
        print(f"Total data videos_preprocessed : {summary['source_rows']}")
        print(f"Total data berhasil dilabeli   : {summary['mapped_rows']}")
        print(f"Total data gagal mapping       : {summary['failed_rows']}")
        print(f"Total data videos_labeled      : {summary['target_rows']}")
        return summary

    except Exception as e:
        summary["status"] = "error"
        summary["error"] = str(e)
        summary["finished_at"] = datetime.now().isoformat()
        print(f"CRITICAL ERROR: {str(e)}")
        return summary

# Jalankan fungsi utama
if __name__ == "__main__":
    process_labeling_pipeline()
