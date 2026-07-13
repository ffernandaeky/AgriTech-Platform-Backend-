import os

from sqlalchemy import create_engine

DB_URI = os.getenv("DATABASE_URL", "postgresql://postgres:1919@localhost:5434/youtube_agriculture")

engine = create_engine(DB_URI, pool_pre_ping=True)

def get_engine():
    return engine
