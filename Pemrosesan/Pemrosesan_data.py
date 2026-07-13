import os
import re
import pandas as pd
import nltk
from sqlalchemy import create_engine, text
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================
DB_URI = os.getenv("DATABASE_URL", "postgresql://postgres:1919@localhost:5434/youtube_agriculture")
engine = create_engine(DB_URI, pool_pre_ping=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
normalization_dict_path = os.path.join(BASE_DIR, "new_kamusalay.csv")
stopword_path = os.path.join(BASE_DIR, "indonesian-stopwords-complete.txt")
noise_path = os.path.join(BASE_DIR, "noise_dictionary.txt")
yt_stopword_path = os.path.join(BASE_DIR, "youtube-stopword.txt")

# ==========================================
# RESOURCE INITIALIZATION
# ==========================================
try:
    from nltk.corpus import words
    english_vocab = set(words.words())
except LookupError:
    english_vocab = {
        "a", "about", "and", "are", "as", "at", "be", "by", "for", "from",
        "have", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "was", "what", "when", "where", "with", "you",
    }

factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Loaders
def load_list(path):
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return set(line.strip().lower() for line in f if line.strip() and not line.startswith("#"))

def load_dict(path):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, header=None, encoding="latin-1")
    return dict(zip(df[0], df[1]))

norm_dict = load_dict(normalization_dict_path)
stops = load_list(stopword_path).union(load_list(yt_stopword_path))
noises = load_list(noise_path)

# ==========================================
# NLP FUNCTIONS
# ==========================================
def english_ratio(text_val):
    tokens = str(text_val).split()
    if not tokens:
        return 0
    return sum(1 for t in tokens if t.lower() in english_vocab) / len(tokens)

def clean_process(text_val):
    if not isinstance(text_val, str) or not text_val.strip():
        return ""
    text_val = text_val.lower()
    for n in noises:
        text_val = text_val.replace(n, " ")
    text_val = re.sub(r"http\S+|www\S+|@\w+|#\w+|\d+|[^\w\s]|[^\x00-\x7F]+", " ", text_val)
    text_val = re.sub(r"(.)\1{2,}", r"\1", text_val)
    text_val = re.sub(r"\s+", " ", text_val).strip()
    
    tokens = [norm_dict.get(t, t) for t in text_val.split()]
    tokens = [stemmer.stem(t) for t in tokens if t not in stops and len(t) > 2]
    return " ".join(tokens)

# ==========================================
# MAIN PIPELINE
# ==========================================
def process_youtube_data_pipeline():
    print(f"LOG: Processing started at {datetime.now()}")
    try:
        with engine.connect() as conn:
            df = pd.read_sql(text("SELECT * FROM videos_raw"), conn)

        if df.empty:
            return {"status": "success", "message": "videos_raw kosong"}

        required_cols = {"video_id", "video_url", "channel_name", "published_at", "view_count", "like_count", "title", "description"}
        missing_cols = sorted(required_cols - set(df.columns))
        if missing_cols:
            return {"status": "error", "message": f"Kolom wajib tidak ada di videos_raw: {missing_cols}"}

        # 1. Preprocessing
        df["clean_text"] = (df["title"].fillna("") + " " + df["description"].fillna("")).apply(clean_process)
        
        # 2. Count Variables (Sesuai Gambar Database Kamu)
        df["word_count"] = df["clean_text"].apply(lambda x: len(x.split()) if x else 0)
        df["token_count"] = df["word_count"] # Token count identik dengan word count di tahap ini
        df["created_at"] = datetime.now() # Sesuai tipe timestamp di gambar

        # 3. Filtering
        df = df[(df["word_count"] >= 3) & (df["clean_text"].apply(lambda x: english_ratio(x) < 0.4))]

        # 4. Map Columns (Plek Ketiplek sesuai image_045fc4.png)
        final_cols = [
            "video_id", "video_url", "channel_name", "published_at", 
            "view_count", "like_count", "title", "description", 
            "clean_text", "word_count", "token_count", "created_at"
        ]
        
        df_final = df[final_cols].copy()
        df_final["topic_raw"] = df["topic"] if "topic" in df.columns else "General"

        # 5. Save
        df_final.to_sql("videos_preprocessed", engine, if_exists="replace", index=False)
        return {"status": "success", "message": f"Berhasil memproses {len(df_final)} data."}

    except Exception as e:
        return {"status": "error", "message": str(e)}
