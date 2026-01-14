import sqlite3

DB_PATH = "db/requirements.db"

def insert_result(text, category, confidence):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO classified_requirements
        (requirement_text, predicted_category, confidence)
        VALUES (?, ?, ?)
    """, (text, category, float(confidence)))

    conn.commit()
    conn.close()
