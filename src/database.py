import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "verinews_history.db"

def _connect():
    return sqlite3.connect(DB_PATH)

def init_db():
    with _connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            headline TEXT,
            article TEXT,
            model TEXT,
            prediction TEXT,
            confidence REAL
        )""")

def save_prediction(headline, article, model, prediction, confidence):
    with _connect() as con:
        con.execute("INSERT INTO predictions(headline,article,model,prediction,confidence) VALUES(?,?,?,?,?)",
                    (headline,article,model,prediction,float(confidence)))

def get_history(limit=200):
    with _connect() as con:
        return pd.read_sql_query(
            "SELECT created_at, headline, substr(article,1,180) AS article_preview, model, prediction, confidence FROM predictions ORDER BY id DESC LIMIT ?",
            con, params=(limit,))
