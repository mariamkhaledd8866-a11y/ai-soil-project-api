import sqlite3

def init_db():
    conn = sqlite3.connect("history.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        color TEXT,
        ph REAL,
        moisture REAL,
        image_hash TEXT,
        image_url TEXT,
        soil_type TEXT,
        soil_quality TEXT,
        crop TEXT,
        created_at TEXT
    )
    """)

    conn.commit()
    conn.close()