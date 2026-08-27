from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter

def fetch_transcript(video_id):
    """
    Fetches the transcript for a given YouTube video ID.
    Returns the transcript as a single string, or None if unavailable.
    """
    try:
        # Fetch the transcript
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        
        # Format it into a continuous string
        formatter = TextFormatter()
        transcript_text = formatter.format_transcript(transcript_list)
        
        # Clean up excessive newlines
        transcript_text = " ".join(transcript_text.split())
        return transcript_text
        
    except Exception as e:
        # Video might not have a transcript, or it's disabled
        print(f"Transcript unavailable for video {video_id}: {e}")
        return None
