import os
import re
import json
import time
import math
import requests
import asyncio
import edge_tts
import whisper
import subprocess
import unicodedata
import random
from typing import List, Dict, Any, Optional, Tuple

# ================== CONFIG ==================
# Prefer environment variables if provided; otherwise fall back to the constants below.
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "16f548b5b2ca42fa902ca51183f1673d")  # NewsAPI docs show language param support on endpoints like /everything and /top-headlines[4].
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyDVQKqlBEQ9zEw6z0USMpUBoXAuzaI-KzA")  # Gemini API generateContent response exposes candidates with parts[].text[9][12].
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "final_youtube_shots")
NEWS_LIMIT = int(os.getenv("NEWS_LIMIT", "1"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "20"))

# Load Whisper model once at module import to avoid repeated heavy loads.
# Use a safer default; caller can change via env WHISPER_MODEL_SIZE if desired.
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
try:
    WHISPER_MODEL = whisper.load_model(WHISPER_MODEL_SIZE)
    print(f"[INIT] Whisper model loaded: {WHISPER_MODEL_SIZE}")
except Exception as e:
    WHISPER_MODEL = None
    print(f"[WARN] Whisper model failed to load: {e}. Transcription will be skipped for items that reach this step.")

# TTS defaults (adjustable)
DEFAULT_TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AndrewMultilingualNeural")  # edge-tts supports multiple voices and languages[10][16].
DEFAULT_TTS_RATE = os.getenv("TTS_RATE", "+7%")
DEFAULT_TTS_PITCH = os.getenv("TTS_PITCH", "+5Hz")
DEFAULT_TTS_VOLUME = os.getenv("TTS_VOLUME", "+20%")

# ---------- UTILS ----------
def slugify(value: str) -> str:
    """
    Convert arbitrary text to filesystem-friendly slug.
    """
    if not value:
        value = "untitled"
    value = str(value)
    value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
    value = re.sub(r'[^\w\s-]', '', value).strip().lower()
    return re.sub(r'[-\s]+', '_', value)


def save_text(path: str, content: str) -> None:
    """
    Save text content to file, creating parent directories if needed.
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content if content is not None else "")
    except Exception as e:
        print(f"[ERROR] save_text failed for {path}: {e}")


def all_files_exist(*files: str) -> bool:
    """
    Return True if all files exist; print missing ones otherwise.
    """
    missing_files = [f for f in files if not f or not os.path.exists(f)]
    if missing_files:
        print("[WARN] Missing required files:")
        for mf in missing_files:
            print(f"  Missing: {mf}")
        return False
    return True


def escape_quotes(text: str) -> str:
    """
    Escape single and double quotes for safer ffmpeg drawtext usage.
    """
    if text is None:
        return ""
    return text.replace("\\", "\\\\").replace("'", "").replace('"', '')


def format_time(t: float) -> str:
    """
    Format seconds float to SRT timestamp format.
    """
    t = max(0.0, float(t))
    hours = int(t // 3600)
    minutes = int((t % 3600) // 60)
    seconds = int(t % 60)
    milliseconds = int((t * 1000) % 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def wrap_text(text: str, max_chars: int = 40, max_lines: int = 4) -> str:
    """
    Wrap text into multiple lines with limits on characters per line and total lines.
    """
    if not text:
        return ""
    words = text.split()
    lines = []
    current_line = ""
    for word in words:
        next_len = len(current_line) + (1 if current_line else 0) + len(word)
        if next_len <= max_chars:
            current_line += (" " if current_line else "") + word
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
            if len(lines) == max_lines:
                lines[-1] = (lines[-1] + " ...") if lines else "..."
                break
    if current_line and len(lines) < max_lines:
        lines.append(current_line)
    return "\n".join(lines)


def escape(text: str) -> str:
    """
    Escape text for ffmpeg filter arguments.
    """
    return (text or "").replace("\\", "\\\\").replace("'", r"\'").replace(":", r"\:")


# ---------- NETWORK HELPERS ----------
def safe_get(url: str, headers: Optional[Dict[str, str]] = None, params: Optional[Dict[str, Any]] = None,
             timeout: float = REQUEST_TIMEOUT, max_retries: int = 2, stream: bool = False) -> Optional[requests.Response]:
    """
    Perform a GET request with retries and timeout.
    """
    headers = headers or {}
    params = params or {}
    attempt = 0
    while attempt <= max_retries:
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=timeout, stream=stream)
            return resp
        except Exception as e:
            print(f"[WARN] GET attempt {attempt+1} failed for {url}: {e}")
            attempt += 1
            time.sleep(1.0)
    return None


def safe_post(url: str, headers: Optional[Dict[str, str]] = None, json_body: Optional[Dict[str, Any]] = None,
              timeout: float = REQUEST_TIMEOUT, max_retries: int = 2) -> Optional[requests.Response]:
    """
    Perform a POST request with retries and timeout.
    """
    headers = headers or {}
    attempt = 0
    while attempt <= max_retries:
        try:
            resp = requests.post(url, headers=headers, json=json_body, timeout=timeout)
            return resp
        except Exception as e:
            print(f"[WARN] POST attempt {attempt+1} failed for {url}: {e}")
            attempt += 1
            time.sleep(1.0)
    return None


# ---------- STEP 1: Fetch News ----------
def fetch_news(language: str = "en") -> List[Dict[str, Any]]:
    """
    Fetch top headlines from NewsAPI with language filter.
    Uses /v2/top-headlines and returns up to NEWS_LIMIT articles.
    If API key is missing or request fails, returns empty list.
    NewsAPI docs indicate language parameter support on endpoints like top-headlines/everything[4].
    """
    if not NEWS_API_KEY:
        print("[ERROR] NEWS_API_KEY is missing; cannot fetch news.")
        return []

    url = "https://newsapi.org/v2/top-headlines"
    params = {
        "language": language,  # Language filter is supported per docs[4].
        "pageSize": max(1, NEWS_LIMIT)
    }
    headers = {"X-Api-Key": NEWS_API_KEY}

    resp = safe_get(url, headers=headers, params=params)
    if not resp:
        print("[ERROR] NewsAPI request failed after retries.")
        return []

    if resp.status_code == 200:
        try:
            data = resp.json()
            articles = data.get("articles", [])
            print(f"[OK] NewsAPI call success. Articles fetched: {len(articles)}")
            return articles[:NEWS_LIMIT]
        except Exception as e:
            print(f"[ERROR] Parsing NewsAPI response failed: {e}")
            return []
    else:
        print(f"[ERROR] NewsAPI error: {resp.status_code} {resp.text}")
        return []


# ---------- STEP 2: Gemini Script Generation ----------
def string_to_json_object(text: str) -> Dict[str, Any]:
    """
    Parse a text to JSON object. Try direct loads; otherwise extract first {...} block.
    """
    if not text:
        raise ValueError("Empty text; cannot parse JSON.")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in extracted block: {e}")
        raise ValueError("No JSON object found in the string.")


def build_gemini_prompt(title: str, description: str) -> str:
    """
    Build the Gemini prompt for transforming news title/description into a scripted short.
    """
    title = title or ""
    description = description or ""
    return (
        "You are a witty, engaging news scriptwriter for short-form content in simple word and Funny and Srcastic. "
        "Your job is to take a plain, boring news title and description, and turn them into something that grabs attention in a SHORTS format. "
        "The tone should match the mood of the story: "
        "Here is the news data: "
        f"TITLE: {title} "
        f"DESCRIPTION: {description} "
        "Return ONLY valid JSON with the following fields: "
        '{'
        '"script": "A conversational, engaging spoken script about the news. and Start With Intersting Title'
        'If possible try to make length: 110-140 words, enough for 50-60 seconds of natural speech. Must be interesting from start to end.", '
        '"title": "A short, catchy, clickable YouTube Shorts title (under 50 characters).", '
        '"description": "A 6-7 sentence normal summary of the news for YouTube video description.", '
        '"hashtags": ["10-15 trending, SEO-friendly hashtags related to the story, each starting with #"], '
        '"theme": "["breaking_political_news","business_economy_update","weather_alert","technology_news","sports_headlines","entertainment_celebrity_news","science_discovery","health_lifestyle"] Select Any one of Array As theme of NEWS"'
        '} '
        "Rules: "
        "- Dont Use any Emoji and Special Icon Or Special Chracter in Script, Title and Description"
        "- No markdown, no code blocks, no extra commentary — ONLY return the JSON object. "
        "- All text must be human-readable and natural. "
        "- The script must be paced to sound natural, with light humor or emotion depending on the topic. with no use of * "
        "- If Title and Description Dont Provide any Value in script than Search & Improwise than Provide Value to Script"
    )


def generate_script(title: str, description: str, f_path: str) -> Optional[Dict[str, Any]]:
    """
    Call Gemini API to generate a script JSON given title and description.
    Returns parsed JSON dict with keys: script, title, description, hashtags, theme.
    Responds gracefully to API errors and continues the pipeline by returning None.
    Gemini API response provides text in candidates[].content.parts[].text[9][12].
    """
    if not GEMINI_API_KEY:
        print("[ERROR] GEMINI_API_KEY is missing; skipping script generation.")
        return None

    prompt = build_gemini_prompt(title, description)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    try:
        resp = safe_post(url, headers=headers, json_body=payload)
        if not resp:
            print("[ERROR] Gemini API request failed after retries.")
            return None

        if resp.status_code == 200:
            try:
                data = resp.json()
                # Defensive navigation of candidates/parts/text per docs[9][12].
                candidates = data.get("candidates") or []
                text = None
                if candidates:
                    content = candidates[0].get("content") or {}
                    parts = content.get("parts") or []
                    if parts and isinstance(parts, list) and "text" in parts[0]:
                        text = parts[0]["text"]
                if not text:
                    print("[ERROR] Gemini response missing text content.")
                    save_text(os.path.join(f_path, "gemini_response_raw.json"), json.dumps(data, indent=2))
                    return None

                # Save raw for debugging
                save_text(os.path.join(f_path, "gemini_response_text.txt"), text)

                final_obj = string_to_json_object(text)
                # Validate minimal fields
                for k in ["script", "title", "description"]:
                    if k not in final_obj or not final_obj.get(k):
                        print(f"[WARN] Gemini JSON missing or empty field: {k}")
                print("[OK] Gemini API call success.")
                return final_obj
            except Exception as e:
                print(f"[ERROR] Gemini parse failed: {e}")
                save_text(os.path.join(f_path, "gemini_response_error.txt"), resp.text)
                return None
        else:
            print(f"[ERROR] Gemini API error: {resp.status_code} {resp.text}")
            return None
    except Exception as e:
        print(f"[ERROR] Gemini request exception: {e}")
        return None


# ---------- STEP 3: Text-to-Speech ----------
async def text_to_speech_async(text: str, output_path: str,
                               voice: str = DEFAULT_TTS_VOICE,
                               rate: str = DEFAULT_TTS_RATE,
                               pitch: str = DEFAULT_TTS_PITCH,
                               volume: str = DEFAULT_TTS_VOLUME) -> bool:
    """
    Generate TTS audio using edge-tts and save to output_path.
    Returns True on success, False on failure.
    edge-tts usage with Communicate(...).save is standard[10][16].
    """
    if not text:
        print("[ERROR] TTS text is empty; skipping.")
        return False

    try:
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=volume,
        )
        await communicate.save(output_path)
        print("[OK] TTS generated.")
        return True
    except Exception as e:
        print(f"[ERROR] TTS generation failed: {e}")
        return False


def text_to_speech(text: str, output_path: str) -> bool:
    """
    Synchronous wrapper for TTS.
    """
    try:
        return asyncio.run(text_to_speech_async(text, output_path))
    except RuntimeError:
        # If event loop already running (e.g., in notebooks), create a new one
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(text_to_speech_async(text, output_path))
        finally:
            loop.close()


# ---------- STEP 4: Create Subtitles ----------
def create_subtitle_with_whisper(audio_path: str, output_dir: str, silence_placeholder: str = "...") -> Optional[str]:
    """
    Transcribe audio with Whisper and create SRT subtitles chunked every ~3 words,
    inserting silence placeholders for gaps >600ms.
    Returns SRT file path on success, else None.
    """
    if not WHISPER_MODEL:
        print("[ERROR] Whisper model unavailable; skipping subtitles.")
        return None

    if not audio_path or not os.path.exists(audio_path):
        print("[ERROR] Audio file missing for transcription.")
        return None

    try:
        print("[INFO] Transcribing with Whisper...")
        result = WHISPER_MODEL.transcribe(audio_path, verbose=False)
        segments = result.get('segments') or []
        if not segments:
            print("[WARN] No segments detected by Whisper.")
            return None

        # Use first segment start time as reference
        time_offset = segments[0].get('start', 0.0) or 0.0
        srt_lines = []
        index = 1
        last_end_time = 0.0

        for segment in segments:
            seg_text = (segment.get('text') or "").strip()
            if not seg_text:
                continue

            start = float(segment.get('start', 0.0) or 0.0)
            end = float(segment.get('end', start) or start)
            if end <= start:
                end = start + 0.001

            words = seg_text.split()
            if not words:
                continue

            seg_duration = max(0.001, end - start)
            word_duration = seg_duration / max(1, len(words))

            for i in range(0, len(words), 3):
                chunk = words[i:i+3]
                if not chunk:
                    continue

                chunk_start = (start + (i * word_duration)) - time_offset
                chunk_end = chunk_start + (len(chunk) * word_duration)

                # Insert silence placeholder if gap > 600ms
                if chunk_start > last_end_time + 0.6:
                    srt_lines.append(f"{index}")
                    srt_lines.append(f"{format_time(last_end_time)} --> {format_time(chunk_start)}")
                    srt_lines.append(silence_placeholder)
                    srt_lines.append("")
                    index += 1

                srt_lines.append(f"{index}")
                srt_lines.append(f"{format_time(chunk_start)} --> {format_time(chunk_end)}")
                srt_lines.append(" ".join(chunk))
                srt_lines.append("")
                index += 1
                last_end_time = chunk_end

        srt_content = "\n".join(srt_lines)
        srt_path = os.path.join(output_dir, "subtitle.srt")
        save_text(srt_path, srt_content)
        print("[OK] Subtitles generated.")
        return srt_path
    except Exception as e:
        print(f"[ERROR] Whisper transcription failed: {e}")
        return None


# ---------- STEP 5: Download Image ----------
def download_image(image_url: str, output_path: str) -> bool:
    """
    Download image to output path. Returns True on success.
    """
    if not image_url:
        print("[WARN] No image URL provided; skipping download.")
        return False
    try:
        resp = safe_get(image_url, timeout=REQUEST_TIMEOUT, stream=True)
        if not resp:
            print("[ERROR] Image request failed after retries.")
            return False
        if resp.status_code == 200:
            with open(output_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            print("[OK] Image downloaded.")
            return True
        else:
            print(f"[ERROR] Image download failed: {resp.status_code}")
            return False
    except Exception as e:
        print(f"[ERROR] Image download exception: {e}")
        return False


def get_background_assets(news_type: str) -> Tuple[str, str]:
    """
    Select background music and image based on news type.
    Fallback to general theme if type unrecognized.
    Returns (background_music_path, background_image_path).
    """
    # Note: The original code swapped music/image paths.
    # Correcting: music -> .mp3, image -> .jpg
    default_music = "news_backgound_themes/common_theme/common_news_backgound_music.mp3"
    default_image = "news_backgound_themes/common_theme/common_news_backgound_image.jpg"

    # Extendable switch; currently always returns default assets.
    if not news_type:
        return default_music, default_image

    # Example mapping; can be extended to real assets
    theme_map = {
        "breaking_political_news": (default_music, default_image),
        "business_economy_update": (default_music, default_image),
        "weather_alert": (default_music, default_image),
        "technology_news": (default_music, default_image),
        "sports_headlines": (default_music, default_image),
        "entertainment_celebrity_news": (default_music, default_image),
        "science_discovery": (default_music, default_image),
        "health_lifestyle": (default_music, default_image),
    }
    return theme_map.get(str(news_type), (default_music, default_image))


# ---------- STEP 6: Create Video ----------
def create_final_video(image_file: str,
                       main_audio: str,
                       background_music: str,
                       subtitle_file: str,
                       output_file: str,
                       background_image: str,
                       title_text: str,
                       subtitle_text: str) -> bool:
    """
    Build and run ffmpeg pipeline to compose the vertical video.
    Returns True if ffmpeg completes successfully.
    """
    # Validate files exist
    if not all_files_exist(background_image, main_audio, background_music):
        print("[ERROR] Missing core media for ffmpeg; aborting this job.")
        return False

    # Image is optional; if not present, overlay step will fail, so require it:
    if not os.path.exists(image_file):
        print("[ERROR] Main image missing; aborting this job.")
        return False

    # Subtitles optional; if not present, omit subtitles filter
    use_subs = subtitle_file and os.path.exists(subtitle_file)

    # Prepare wrapped/escaped text
    safe_title = escape(wrap_text(title_text, max_chars=30, max_lines=2))
    safe_subtitle = escape(wrap_text(subtitle_text, max_chars=40, max_lines=6))

    # Build filter_complex dynamically
    filter_parts = [
        "[0:v]scale=1080:1920[bg];",
        "[1:v]scale=1040:800[img];",
        "[bg][img]overlay=20:150[tmp];",
        "[2:a]volume=1.0[a1];",
        "[3:a]volume=0.2[a2];",
        "[a1][a2]amix=inputs=2:duration=first:dropout_transition=2[aout];",
    ]

    if use_subs:
        # subtitles filter needs path quoted; escape handled above for drawtext
        filter_parts.append(f"[tmp]subtitles='{subtitle_file}':force_style='Alignment=2,FontName=Arial,FontSize=14,MarginV=40,PrimaryColour=&Hffffff&,OutlineColour=&H000000&,BorderStyle=3,Outline=2,Shadow=1'[subs];")
        draw_base = "[subs]"
    else:
        draw_base = "[tmp]"

    filter_parts.append(
        f"{draw_base}drawtext=text='{safe_title}':fontsize=55:fontcolor=black:font='Britannic Bold':x=80:y=1000:box=1:boxcolor=white@0.1:boxborderw=10[title];"
    )
    filter_parts.append(
        f"[title]drawtext=text='{safe_subtitle}':fontsize=45:fontcolor=black:font='Britannic':x=80:y=1200:box=1:boxcolor=white@0.1:boxborderw=10[vout]"
    )

    filter_complex = "".join(filter_parts)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-loop", "1", "-i", background_image,   # 0:v background
        "-loop", "1", "-i", image_file,         # 1:v image
        "-i", main_audio,                       # 2:a voice
        "-i", background_music,                 # 3:a music
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-tune", "stillimage",
        "-c:a", "aac",
        "-pix_fmt", "yuv420p",
        "-shortest",
        "-aspect", "9:16",
        "-y",
        output_file
    ]

    try:
        print("[INFO] Running ffmpeg to create final video...")
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[ERROR] ffmpeg failed: {result.stderr}")
            return False
        print("[OK] Final video created.")
        return True
    except Exception as e:
        print(f"[ERROR] ffmpeg invocation failed: {e}")
        return False


# ---------- MAIN FLOW ----------
def main():
    """
    Orchestrate:
    1) Fetch news
    2) For each article: script via Gemini, TTS, subtitles, image download, collect job
    3) Render videos with ffmpeg
    Errors in any step of an item will be logged and the loop continues for the next item.
    """

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Fetch news
    articles = fetch_news(language="en")  # Language filtering supported per docs[4].
    if not articles:
        print("[WARN] No articles to process.")
        return

    video_jobs: List[Dict[str, str]] = []

    for idx, article in enumerate(articles, start=1):
        try:
            print(f"\n[ITEM {idx}] Processing article...")
            # Defensive extraction
            title = article.get("title") or "Untitled"
            description = article.get("description") or ""
            image_url = article.get("urlToImage") or ""

            folder_name = slugify(title)
            folder_path = os.path.join(OUTPUT_DIR, folder_name)
            os.makedirs(folder_path, exist_ok=True)

            # Save raw article for reference
            save_text(os.path.join(folder_path, "response_article.json"), json.dumps(article, indent=2))

            # Step 2: Gemini script generation
            gemini_res = generate_script(title, description, folder_path)
            if not gemini_res:
                print("[WARN] Gemini failed; skipping this article.")
                continue

            script = gemini_res.get('script') or ""
            news_des = gemini_res.get('description') or ""
            news_title = gemini_res.get('title') or title
            theme = gemini_res.get('theme') or ""
            if isinstance(theme, list):
                theme = theme[0] if theme else ""
            bg_music, bg_image = get_background_assets(theme)

            print(f"[INFO] Selected background music: {bg_music}")
            print(f"[INFO] Selected background image: {bg_image}")
            save_text(os.path.join(folder_path, "script.txt"), script)

            # Step 3: TTS
            audio_path = os.path.join(folder_path, "audio.mp3")
            if not text_to_speech(script, audio_path):
                print("[WARN] TTS failed; skipping this article.")
                continue

            # Step 4: Subtitles
            subtitle_path = create_subtitle_with_whisper(audio_path, folder_path)
            if not subtitle_path:
                print("[WARN] Subtitles not created; will continue without subtitles.")

            # Step 5: Image
            image_path = os.path.join(folder_path, "image.jpg")
            if image_url:
                downloaded = download_image(image_url, image_path)
                if not downloaded:
                    print("[WARN] Image not downloaded; using background only.")
            # Ensure image exists to satisfy ffmpeg pipeline as written
            if not os.path.exists(image_path):
                # Create a 1x1 transparent placeholder PNG if missing
                placeholder = os.path.join(folder_path, "placeholder.png")
                try:
                    # Use ffmpeg color source to create black frame
                    subprocess.run([
                        "ffmpeg", "-f", "lavfi", "-i", "color=c=black:s=950x650", "-frames:v", "1", "-y", placeholder
                    ], capture_output=True, text=True)
                    image_path = placeholder
                    print("[INFO] Using generated placeholder image.")
                except Exception as e:
                    print(f"[WARN] Placeholder generation failed: {e}. This job may fail later.")

            # Build job record
            video_path = os.path.join(folder_path, f"{folder_name}.mp4")
            job = {
                "title": escape_quotes(news_title),
                "image": image_path.replace("\\", "/"),
                "audio": audio_path.replace("\\", "/"),
                "subtitle": (subtitle_path or "").replace("\\", "/"),
                "background_image": bg_image,
                "background_music": bg_music,
                "video": video_path.replace("\\", "/"),
                "description": escape_quotes(news_des),
            }
            video_jobs.append(job)
            print(f"[OK] Job prepared for: {job['title']}")
        except Exception as e:
            print(f"[ERROR] Unexpected error while preparing item {idx}: {e}")
            # Continue to next article

    # Render jobs
    for job in video_jobs:
        try:
            print("\n[RENDER] Starting job")
            print(f"  image: {job.get('image')}")
            print(f"  audio: {job.get('audio')}")
            print(f"  music: {job.get('background_music')}")
            print(f"  subs : {job.get('subtitle')}")
            print(f"  video: {job.get('video')}")
            print(f"  bkg  : {job.get('background_image')}")
            print(f"  title: {job.get('title')}")
            print(f"  desc : {job.get('description')}")

            # Subtitles are optional; verify core files
            if not all_files_exist(job.get("image"), job.get("audio"), job.get("background_music"), job.get("background_image")):
                print(f"[WARN] Skipping render due to missing required files for: {job.get('title')}")
                continue

            ok = create_final_video(
                image_file=job["image"],
                main_audio=job["audio"],
                background_music=job["background_music"],
                subtitle_file=job["subtitle"],
                output_file=job["video"],
                background_image=job["background_image"],
                title_text=job["title"],
                subtitle_text=job["description"]
            )
            if not ok:
                print(f"[WARN] Render failed for: {job.get('title')}")
        except Exception as e:
            print(f"[ERROR] Unexpected error during render: {e}")
            # Continue to next job


if __name__ == "__main__":
    main()
