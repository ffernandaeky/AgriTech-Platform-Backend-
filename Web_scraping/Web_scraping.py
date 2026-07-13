import os
import pandas as pd
from sqlalchemy import create_engine, text
from googleapiclient.discovery import build
from datetime import datetime
from urllib.parse import parse_qs, urlparse

# ==========================================
# CONFIGURATION
# ==========================================
API_KEY = os.getenv("YOUTUBE_API_KEY", "AIzaSyDQG4UHn8NaweW_M1RGG3nJJ04rO0LCBbs")
TARGET_PER_TOPIC = 20
MAX_RESULTS_PER_REQUEST = 50

# Config database (Seragam dengan pemrosesan_data.py)
DB_URI = os.getenv("DATABASE_URL", "postgresql://postgres:1919@localhost:5434/youtube_agriculture")
engine = create_engine(DB_URI, pool_pre_ping=True)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_keywords_by_topic(topic):
    """Mengambil list keyword dari database berdasarkan topic"""
    query = text("SELECT keyword FROM keyword_scraping WHERE topic = :topic")
    with engine.connect() as conn:
        result = conn.execute(query, {"topic": topic})
        return [row[0] for row in result.fetchall()]

def init_youtube_client():
    """Inisialisasi Google API Client"""
    if not API_KEY:
        raise RuntimeError("YOUTUBE_API_KEY belum diset.")
    return build("youtube", "v3", developerKey=API_KEY)

def extract_youtube_video_id(video_url):
    """Mengambil video_id dari URL YouTube umum."""
    parsed = urlparse(video_url.strip())
    host = parsed.netloc.lower().replace("www.", "")

    if host in {"youtube.com", "m.youtube.com"}:
        if parsed.path.startswith("/shorts/"):
            video_id = parsed.path.split("/shorts/", 1)[1].split("/", 1)[0]
        else:
            video_id = parse_qs(parsed.query).get("v", [""])[0]
    elif host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    else:
        video_id = ""

    if not video_id and "/shorts/" in parsed.path:
        video_id = parsed.path.split("/shorts/", 1)[1].split("/", 1)[0]

    return video_id[:20]

def get_youtube_video_details(video_url):
    """Mengambil metadata satu video YouTube untuk klasifikasi langsung."""
    video_id = extract_youtube_video_id(video_url)
    if not video_id:
        raise ValueError("Link YouTube tidak valid.")

    youtube = init_youtube_client()
    response = youtube.videos().list(
        part="snippet,statistics",
        id=video_id
    ).execute()

    items = response.get("items", [])
    if not items:
        raise ValueError("Video YouTube tidak ditemukan.")

    item = items[0]
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})

    return {
        "video_id": item["id"],
        "title": snippet.get("title", ""),
        "description": snippet.get("description", "").replace("\n", " "),
        "channel_name": snippet.get("channelTitle", ""),
        "published_at": snippet.get("publishedAt"),
        "view_count": int(stats.get("viewCount", 0)),
        "like_count": int(stats.get("likeCount", 0)),
        "topic": "Prediksi Langsung",
        "video_url": f"https://www.youtube.com/watch?v={item['id']}"
    }

# ==========================================
# MAIN SCRAPING FUNCTION
# ==========================================

def scrape_youtube_to_db(topic):
    print(f"\n--- YOUTUBE AGRICULTURE SCRAPING: {topic.upper()} ---")
    print("Waktu mulai:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    try:
        # 1. Get Keywords
        keywords = get_keywords_by_topic(topic)
        if not keywords:
            print(f"Error: Tidak ada keyword ditemukan untuk topik {topic}")
            return {"status": "error", "message": "Keyword empty"}

        youtube = init_youtube_client()
        video_ids = set() # Gunakan set agar id unik otomatis

        # 2. Search Loop
        print(f"Mencari video untuk {len(keywords)} keyword...")
        for keyword in keywords:
            if len(video_ids) >= TARGET_PER_TOPIC:
                break
            
            next_page_token = None
            while len(video_ids) < TARGET_PER_TOPIC:
                req = youtube.search().list(
                    q=keyword,
                    part="id",
                    type="video",
                    relevanceLanguage="id",
                    maxResults=MAX_RESULTS_PER_REQUEST,
                    pageToken=next_page_token
                ).execute()

                for item in req.get("items", []):
                    video_ids.add(item["id"]["videoId"])
                    if len(video_ids) >= TARGET_PER_TOPIC:
                        break
                
                next_page_token = req.get("nextPageToken")
                if not next_page_token:
                    break

        print(f"Total video unik ditemukan: {len(video_ids)}")

        # 3. Get Details & Insert
        inserted_count = 0
        video_list = list(video_ids)
        
        # Proses per batch 50 (limit YouTube API)
        for i in range(0, len(video_list), 50):
            batch = video_list[i:i + 50]
            
            res = youtube.videos().list(
                part="snippet,statistics",
                id=",".join(batch)
            ).execute()

            for item in res.get("items", []):
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})

                # Validasi kelengkapan data (Requirement TA)
                if all([snippet.get("title"), snippet.get("channelTitle"), stats.get("viewCount")]):
                    
                    data_row = {
                        "video_id": item["id"],
                        "title": snippet["title"],
                        "description": snippet["description"].replace("\n", " ") if snippet.get("description") else "",
                        "channel_name": snippet["channelTitle"],
                        "published_at": snippet["publishedAt"],
                        "view_count": int(stats.get("viewCount", 0)),
                        "like_count": int(stats.get("likeCount", 0)),
                        "topic": topic,
                        "video_url": f"https://www.youtube.com/watch?v={item['id']}"
                    }

                    # SQL Insert dengan ON CONFLICT (Standard PostgreSQL)
                    insert_query = text("""
                        INSERT INTO videos_raw 
                        (video_id, title, description, channel_name, published_at, view_count, like_count, topic, video_url)
                        VALUES (:video_id, :title, :description, :channel_name, :published_at, :view_count, :like_count, :topic, :video_url)
                        ON CONFLICT (video_id) DO NOTHING;
                    """)

                    with engine.begin() as conn:
                        res_db = conn.execute(insert_query, data_row)
                        if res_db.rowcount > 0:
                            inserted_count += 1

        print(f"Berhasil simpan ke database: {inserted_count} data baru.")
        return {
            "status": "success",
            "topic": topic,
            "total_found": len(video_ids),
            "total_inserted": inserted_count
        }

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        return {"status": "error", "message": str(e)}

# Contoh penggunaan jika dijalankan langsung
if __name__ == "__main__":
    scrape_youtube_to_db("Pengendalian Hama")
