import os
from dotenv import load_dotenv

basedir = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(basedir, '.env'))

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'hard-to-guess-string'
    DATABASE_URI = os.environ.get('DATABASE_URI') or os.path.join(basedir, 'history.db')
    YOUTUBE_API_KEY = os.environ.get('YOUTUBE_API_KEY')
    # Use CPU by default if GPU is not available
    DEVICE = 'cpu'
    
    # NLP thresholds
    SIMILARITY_THRESHOLD = 0.4
