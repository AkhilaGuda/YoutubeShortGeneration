import subprocess
import re
import whisper
import numpy as np
import os
from dotenv import load_dotenv
import anthropic
import json

load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("Please set ANTHROPIC_API_KEY in your .env file")

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# Extract Video ID from URL
def extract_video_id(url):
    patterns = [
        r"youtu\.be/([^\?&]+)",
        r"youtube\.com/watch\?v=([^\?&]+)",
        r"youtube\.com/embed/([^\?&]+)",
        r"youtube\.com/v/([^\?&]+)"
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Invalid YouTube URL")

# Download Audio from YouTube
def download_audio(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    output_file = f"audio_{video_id}.mp3"  # unique filename per video
    subprocess.run([
        "yt-dlp",
        "-x",
        "--audio-format", "mp3",
        url,
        "-o", output_file
    ], check=True)
    print(f"Audio downloaded as {output_file}")
    return output_file


# Transcribe Audio Using Whisper- openai speech to text model
def transcribe_audio(audio_file):
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    if os.path.getsize(audio_file) == 0:
        raise ValueError(f"Audio file is empty: {audio_file}")

    print(f"Transcribing audio file: {audio_file}")
    model = whisper.load_model("base")
    result = model.transcribe(audio_file, task="translate")
    print("Transcription complete")
    return result["segments"]


# Detect Hotspots (Simple Peak Detection)
def detect_hotspots(retention_graph):
    retention = np.array(retention_graph)
    hotspots = []
    for i in range(1, len(retention)-1):
        if retention[i] > retention[i-1] and retention[i] > retention[i+1]:
            hotspots.append(i)
    return hotspots

# Generate AI Metadata Using Claude (FIXED)
def generate_ai_metadata(text, goal="informational",language="English"):
    prompt = f"""Generate YouTube Shorts metadata in **{language}** for this snippet: "{text}"
    Rules:

    Goal: {goal}
    - Language must be natural, casual, and native-style
    - Avoid literal translations
    - Match YouTube Shorts tone
    - Emojis allowed if natural
    Return ONLY a valid JSON object with these fields:
    - overlay: short, catchy overlay text (max 20 chars)
    - caption: full caption text
    - thumbnail: 2 creative thumbnail idea
    - tags: array of 5-10 SEO optimized tags
    - description: 1-2 sentence description

    Return only the JSON, no markdown formatting or extra text."""

    try:
        # Use Messages API
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        # Extract the text content from the response
        response_text = message.content[0].text
        
        # Try to parse JSON
        return json.loads(response_text)
    except json.JSONDecodeError:
        print(f" Failed to parse JSON from Claude. Raw response: {response_text[:100]}")
        # Fallback if Claude returns invalid JSON
        return {
            "overlay": text[:20] + "...",
            "caption": text,
            "thumbnail": f"Thumbnail for '{text[:20]}...'",
            "tags": ["shorts", "viral", "trending"],
            "description": text[:100] + "..."
        }
    except Exception as e:
        print(f" Error calling Claude API: {e}")
        return {
            "overlay": text[:20] + "...",
            "caption": text,
            "thumbnail": f"Thumbnail for '{text[:20]}...'",
            "tags": ["shorts", "viral", "trending"],
            "description": text[:100] + "..."
        }

# Generate Shorts From Hotspots
def generate_shorts(transcript, hotspots, clip_duration, goal,language):
    shorts = []
    for h in hotspots:
        if h < len(transcript):
            start_time = transcript[h]["start"]
            end_time = start_time + clip_duration
            text = transcript[h]["text"]

            ai_meta = generate_ai_metadata(text, goal,language)

            shorts.append({
                "start": start_time,
                "end": end_time,
                "overlay_text": ai_meta["overlay"],
                "caption": ai_meta["caption"],
                "thumbnail_idea": ai_meta["thumbnail"],
                "tags": ai_meta["tags"],
                "description": ai_meta["description"]
            })
    return shorts

def main():
    url = input("Enter YouTube URL: ").strip()
    video_id = extract_video_id(url)
    
    retention_input = input("Enter retention graph (comma separated): ").strip()
    retention_graph = [float(x) for x in retention_input.split(",")]
    
    goal = input("Goal (funny / emotional / informational / suspense): ").strip()
    clip_duration = int(input("Clip duration (seconds): ").strip())
    language = input("Language: ").strip()

    # Step 1: Download audio
    audio_file=download_audio(video_id)

    # Step 2: Transcribe audio
    transcript = transcribe_audio(audio_file)

    # Step 3: Detect hotspots
    hotspots = detect_hotspots(retention_graph)
    if not hotspots:
        print("No hotspots found in retention graph.")
        return

    # Step 4: Generate shorts metadata
    print(f"\n Generating metadata for {len(hotspots)} hotspots...")
    shorts = generate_shorts(transcript, hotspots, clip_duration, goal,language)

    # Step 5: Output
    print("\n Generated Shorts Metadata:")
    for i, s in enumerate(shorts, 1):
        print(f"\n--- Short #{i} ---")
        print(f"Start: {s['start']:.2f}s, End: {s['end']:.2f}s")
        print(f"Overlay: {s['overlay_text']}")
        print(f"Caption: {s['caption']}")
        print(f"Thumbnail: {s['thumbnail_idea']}")
        print(f"Tags: {', '.join(s['tags'])}")
        print(f"Description: {s['description']}")
        print("-" * 50)

if __name__ == "__main__":
    main()