import sqlite3
import os
from config import Config

def get_db_connection():
    conn = sqlite3.connect(Config.DATABASE_URI)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    with open('schema.sql', 'r') as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()

def save_analysis(data):
    conn = get_db_connection()
    sql = '''
        INSERT INTO analysis_history (
            video_id, title, description, thumbnail_url, views, likes, comments,
            channel_name, subscriber_count, transcript_available, title_similarity,
            clickbait_probability, non_clickbait_probability, prediction, confidence, risk_level
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    '''
    conn.execute(sql, (
        data.get('video_id', ''),
        data.get('title', ''),
        data.get('description', ''),
        data.get('thumbnail_url', ''),
        data.get('views', 0),
        data.get('likes', 0),
        data.get('comments', 0),
        data.get('channel_name', ''),
        data.get('subscriber_count', 0),
        data.get('transcript_available', False),
        data.get('title_similarity', 0.0),
        data.get('clickbait_probability', 0.0),
        data.get('non_clickbait_probability', 0.0),
        data.get('prediction', ''),
        data.get('confidence', 0.0),
        data.get('risk_level', '')
    ))
    conn.commit()
    conn.close()

def get_history():
    conn = get_db_connection()
    history = conn.execute('SELECT * FROM analysis_history ORDER BY analysis_timestamp DESC').fetchall()
    conn.close()
    return [dict(row) for row in history]
