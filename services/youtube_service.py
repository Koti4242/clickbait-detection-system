import yt_dlp
import re

def extract_video_id(url):
    """Extracts the video ID from a YouTube URL."""
    # Matches patterns like v=ID, or youtu.be/ID, or youtube.com/embed/ID
    pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    return None

def fetch_video_data(url):
    """
    Fetches video metadata using yt-dlp.
    Returns a dictionary of features or None if it fails.
    """
    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'extract_flat': False,
        'no_warnings': True
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            
            return {
                'video_id': info.get('id'),
                'title': info.get('title', ''),
                'description': info.get('description', ''),
                'thumbnail_url': info.get('thumbnail', ''),
                'views': info.get('view_count') or 0,
                'likes': info.get('like_count') or 0,
                # yt-dlp sometimes can fetch comments count depending on the extractor version
                'comments': info.get('comment_count') or 0,
                'channel_name': info.get('uploader', ''),
                'subscriber_count': info.get('channel_follower_count') or 0
            }
    except Exception as e:
        print(f"Error fetching video data: {e}")
        return None
