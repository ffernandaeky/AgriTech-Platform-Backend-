import pandas as pd
from sqlalchemy import text
from Database import get_engine
from datetime import datetime

engine = get_engine()

# ==========================================
# GET DAFTAR TOPIC
# ==========================================
def get_topics():
    """
    Mengambil daftar topic unik untuk dropdown di Frontend
    """
    try:
        query = text("""
            SELECT DISTINCT topic, label_id 
            FROM keyword_scraping 
            ORDER BY label_id ASC
        """)
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return df
    except Exception as e:
        print(f"[{datetime.now()}] DB Error (get_topics): {e}")
        return pd.DataFrame()

# ==========================================
# GET SEMUA KEYWORD
# ==========================================
def get_keywords():
    """
    Mengambil semua data keyword untuk tabel Database Explorer
    """
    try:
        query = text("SELECT * FROM keyword_scraping ORDER BY id DESC")
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return df
    except Exception as e:
        print(f"[{datetime.now()}] DB Error (get_keywords): {e}")
        return pd.DataFrame()

# ==========================================
# ADD NEW KEYWORD (LOGIC IMPROVED)
# ==========================================
def add_keyword(topic: str, keyword: str):
    """
    Menambahkan keyword baru dengan manajemen label_id otomatis.
    Input topic di-format menjadi Title Case agar rapi di UI.
    """
    # Normalisasi Input
    topic_clean = topic.strip().title()  # Contoh: "pengendalian hama" -> "Pengendalian Hama"
    keyword_clean = keyword.strip().lower()

    try:
        with engine.begin() as conn:
            # 1. Cek duplikasi keyword (case insensitive)
            check_query = text("SELECT 1 FROM keyword_scraping WHERE LOWER(keyword) = :kw LIMIT 1")
            exists = conn.execute(check_query, {"kw": keyword_clean}).fetchone()

            if exists:
                return {"status": "exists", "message": f"Keyword '{keyword_clean}' sudah terdaftar"}

            # 2. Cek apakah topic sudah punya label_id
            topic_query = text("SELECT label_id FROM keyword_scraping WHERE topic = :tp LIMIT 1")
            topic_row = conn.execute(topic_query, {"tp": topic_clean}).fetchone()

            if topic_row:
                label_id = topic_row[0]
            else:
                # Jika topic baru, ambil MAX label_id + 1
                max_query = text("SELECT COALESCE(MAX(label_id), 0) FROM keyword_scraping")
                max_val = conn.execute(max_query).scalar()
                label_id = max_val + 1

            # 3. Eksekusi Insert
            insert_query = text("""
                INSERT INTO keyword_scraping (label_id, topic, keyword) 
                VALUES (:l_id, :tp, :kw)
            """)
            conn.execute(insert_query, {
                "l_id": label_id,
                "tp": topic_clean,
                "kw": keyword_clean
            })

        return {
            "status": "success",
            "message": "Keyword berhasil disimpan",
            "data": {"topic": topic_clean, "label_id": label_id}
        }

    except Exception as e:
        print(f"[{datetime.now()}] DB Error (add_keyword): {e}")
        return {"status": "error", "message": "Gagal menyimpan ke database"}