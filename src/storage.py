import sqlite3, json
from pathlib import Path
from datetime import datetime, timezone
DB = Path("data_made_simple_local.sqlite3")

def _connect():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS datasets (id INTEGER PRIMARY KEY, name TEXT, rows INTEGER, columns INTEGER, created_at TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS queries (id INTEGER PRIMARY KEY, dataset TEXT, question TEXT, answer TEXT, created_at TEXT)")
    return con

def save_dataset_record(name, df):
    with _connect() as con:
        con.execute("INSERT INTO datasets(name,rows,columns,created_at) VALUES(?,?,?,?)",
                    (name, len(df), len(df.columns), datetime.now(timezone.utc).isoformat()))

def list_dataset_records():
    with _connect() as con: return con.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()

def save_query(dataset, question, answer):
    with _connect() as con:
        con.execute("INSERT INTO queries(dataset,question,answer,created_at) VALUES(?,?,?,?)",
                    (dataset, question, answer, datetime.now(timezone.utc).isoformat()))
