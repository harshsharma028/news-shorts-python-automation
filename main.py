import os
import re
import json
import requests
import asyncio
import edge_tts
import whisper
import subprocess
import unicodedata
import random

# ================== CONFIG ==================
NEWS_API_KEY = "16f548b5b2ca42fa902ca51183f1673d"
GEMINI_API_KEY = "AIzaSyCPYL0FGu1u-Foq0IjwcsWsbsa6WFISo7M"
# BACKGROUND_MUSIC = "background.mp3"  # Path to your background music file
OUTPUT_DIR = "final_youtube_shots"
WHISPER_MODEL = whisper.load_model("small")
NEWS_LIMIT = 1

# TTS - CONFIG
# VOICE = "en-US-AndrewNeural"  # Change to AriaNeural if you want female anchor
# RATE = "+10%"               # Slightly slower for clarity
# PITCH = "-5Hz"             # Slightly deeper
# =============================================

# ---------- UTILS ----------
def slugify(value):
    value = str(value)
    value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
    value = re.sub(r'[^\w\s-]', '', value).strip().lower()
    return re.sub(r'[-\s]+', '_', value)

def save_text(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

# ---------- STEP 1: Fetch News ----------
def fetch_news():
    url = f"https://newsapi.org/v2/top-headlines?language=en&apiKey={NEWS_API_KEY}"
    response = requests.get(url)
    if response.status_code == 200:
        articals = response.json().get("articles", []) 
        print(" \n NEWS API Call Sccess................... \n")
        return articals[:NEWS_LIMIT]
    else:
        print("Error fetching news:", response.status_code, response.text)
        return []

# ---------- STEP 2: Gemini Script Generation ----------
def generate_script(title, description,f_path):
    prompt = (
    "You are a witty, engaging news scriptwriter for short-form content. "
    "Your job is to take a plain, boring news title and description, and turn them into something that grabs attention in a SHORTS format. "
    "The tone should match the mood of the story: "
    "- If the story is absurd or weird make it sarcastic, funny, or tangy "
    "- If the story is sad make it emotional and heartfelt "
    "- If the story is serious make it powerful and impactful "
    "- If the story is about sports make it energetic and thrilling "
    "- If the story is political make it sharp and bold "
    "Here is the news data: "
    f"TITLE: {title} "
    f"DESCRIPTION: {description} "
    "Return ONLY valid JSON with the following fields: "
    '{'
    '"script": "A conversational, engaging spoken script about the news. and Start With ClickBeat Line of The News '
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
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    try:
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code == 200:
            final_response = string_to_json_object(response.json()["candidates"][0]["content"]["parts"][0]["text"])
            save_text(os.path.join(f_path, "gemini_response_json.json"), response.json()["candidates"][0]["content"]["parts"][0]["text"])
            print(" \n GEMINI API Call Sccess................... \n")
            return final_response
        else:
            print("Gemini API error:", response.status_code, response.text)
            return "Unable to generate script."
    except Exception as e:
        print(" Gemini request failed:", e)
        return "Error generating script."

def string_to_json_object(text):
    try:
        # Try parsing directly first
        return json.loads(text)
    except json.JSONDecodeError:
        # If direct parsing fails, try extracting the JSON part
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                raise ValueError("Invalid JSON format in extracted part.")
        else:
            raise ValueError("No JSON object found in the string.")

# ---------- STEP 3: Text-to-Speech ----------
async def text_to_speech_async(text, output_path, voice="hi-IN-SwaraNeural",rate='+20%', pitch = "-5Hz",volume = "+10%",):
    communicate = edge_tts.Communicate(
        text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        volume = volume,
    )
    print(" \n TTS Done................... \n")
    await communicate.save(output_path)

def text_to_speech(text, output_path):
    asyncio.run(text_to_speech_async(text, output_path))

# ---------- STEP 4: Create Subtitles ----------
def format_time(t):
    hours = int(t // 3600)
    minutes = int((t % 3600) // 60)
    seconds = int(t % 60)
    milliseconds = int((t * 1000) % 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"

def create_subtitle_with_whisper(audio_path, output_dir,silence_placeholder="..."):
    model = whisper.load_model("small")
    print("Transcribing...")
    result = model.transcribe(audio_path, verbose=False)

    srt_content = ""
    index = 1

    time_offset = result['segments'][0]['start']
    last_end_time = 0.0  # Track end of previous chunk

    for segment in result['segments']:
        words = segment['text'].strip().split()
        word_count = len(words)
        segment_duration = segment['end'] - segment['start']
        word_duration = segment_duration / max(1, word_count)

        for i in range(0, word_count, 3):
            chunk = words[i:i+3]
            if not chunk:
                continue

            start_time = segment['start'] + (i * word_duration) - time_offset
            end_time = start_time + (len(chunk) * word_duration)

            # Check for gap between last_end_time and this start_time
            if start_time > last_end_time + 0.6:  # gap > 600ms
                srt_content += f"{index}\n"
                srt_content += f"{format_time(last_end_time)} --> {format_time(start_time)}\n"
                srt_content += f"{silence_placeholder}\n\n"
                index += 1

            srt_content += f"{index}\n"
            srt_content += f"{format_time(start_time)} --> {format_time(end_time)}\n"
            srt_content += f"{' '.join(chunk)}\n\n"
            index += 1
            last_end_time = end_time  # Update end time

    srt_path = os.path.join(output_dir, "subtitle.srt")
    save_text(srt_path, srt_content)
    print(" \n Subtitle Done................... \n")
    return srt_path

# ---------- STEP 5: Download Image ----------
def download_image(image_url, output_path):
    try:
        response = requests.get(image_url, stream=True)
        if response.status_code == 200:
            with open(output_path, "wb") as f:
                f.write(response.content)
            print(" \n Image Downalod Done................... \n")
        else:
            print(" Failed to download image:", response.status_code)
    except Exception as e:
        print("Image download error:", e)
        
        
def get_background_assets(news_type: str):
    chosen_image = "news_backgound_themes/general_theme/general_theme_backgound_music.mp3"
    chosen_music = "news_backgound_themes/general_theme/general_theme_backgound_image.jpg"
    return chosen_image, chosen_music

    # news_assets = {
    #     "breaking_news": {
    #         "images": [
    #             "assets/images/breaking1.jpg",
    #             "assets/images/breaking2.jpg",
    #             "assets/images/breaking3.jpg"
    #         ],
    #         "music": [
    #             "assets/music/breaking1.mp3",
    #             "assets/music/breaking2.mp3",
    #             "assets/music/breaking3.mp3"
    #         ]
    #     },
    #     "sports": {
    #         "images": [
    #             "assets/images/sports1.jpg",
    #             "assets/images/sports2.jpg",
    #             "assets/images/sports3.jpg"
    #         ],
    #         "music": [
    #             "assets/music/sports1.mp3",
    #             "assets/music/sports2.mp3",
    #             "assets/music/sports3.mp3"
    #         ]
    #     },
    #     "politics": {
    #         "images": [
    #             "assets/images/politics1.jpg",
    #             "assets/images/politics2.jpg",
    #             "assets/images/politics3.jpg"
    #         ],
    #         "music": [
    #             "assets/music/politics1.mp3",
    #             "assets/music/politics2.mp3",
    #             "assets/music/politics3.mp3"
    #         ]
    #     },
    # }
    
    # if news_type not in news_assets:
    #     chosen_image = "news_backgound_themes/general_theme/general_theme_backgound_music.mp3"
    #     chosen_music = "news_backgound_themes/general_theme/general_theme_backgound_image.jpg"
    #     raise ValueError(f"Unknown news type: {news_type}")
    
    # chosen_image = random.choice(news_assets[news_type]["images"])
    # chosen_music = random.choice(news_assets[news_type]["music"])
    
    # return chosen_image, chosen_music


# ---------- STEP 6: Create Video ----------
def wrap_text(text, max_chars=40, max_lines=4):
    words = text.split()
    lines = []
    current_line = ""
    for word in words:
        if len(current_line + " " + word) <= max_chars:
            current_line += " " + word if current_line else word
        else:
            lines.append(current_line)
            current_line = word
            if len(lines) == max_lines:
                lines[-1] += " ..."
                break
    if current_line and len(lines) < max_lines:
        lines.append(current_line)
    return "\n".join(lines)

def escape(text):
    return text.replace("'", r"\'").replace(":", r'\:')

def create_final_video(image_file, main_audio, background_music, subtitle_file, output_file, background_image,
                       title_text, subtitle_text):
    # Wrap and escape title & subtitle
    safe_title = escape(wrap_text(title_text, max_chars=30, max_lines=2))
    safe_subtitle = escape(wrap_text(subtitle_text, max_chars=45, max_lines=6))

    command = [
        "ffmpeg",
        "-loop", "1", "-i", background_image,   # loop background
        "-loop", "1", "-i", image_file,          # loop main image
        "-i", main_audio,
        "-i", background_music,
        "-filter_complex",
        "[0:v]scale=1080:1920[bg];"
        "[1:v]scale=950:650[img];"
        "[bg][img]overlay=60:250[tmp];"
        "[2:a]volume=1.0[a1];"
        "[3:a]volume=0.2[a2];"
        "[a1][a2]amix=inputs=2:duration=first:dropout_transition=2[aout];"
        "[tmp]subtitles='" + subtitle_file + 
        "':force_style='Alignment=2,FontName=Arial,FontSize=14,MarginV=40,PrimaryColour=&Hffffff&,OutlineColour=&H000000&,BorderStyle=3,Outline=2,Shadow=1'[subs];"
        "[subs]drawtext=text='" + safe_title + "':fontsize=55:fontcolor=white:font='Poppins Bold':x=80:y=1000:box=1:boxcolor=black@0.6:boxborderw=10[title];"
        "[title]drawtext=text='" + safe_subtitle + "':fontsize=45:fontcolor=white:font='Poppins Bold':x=80:y=1200:box=1:boxcolor=black@0.7:boxborderw=10[vout]",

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

    subprocess.run(command)
    
def all_files_exist(*files):
    missing_files = [f for f in files if not os.path.exists(f)]
    if missing_files:
        print("Missing required files:")
        for mf in missing_files:
            print("   Missing File", mf)
        return False
    return True

def escape_quotes(text):
    return text.replace("'", "\\'").replace('"', '\\"')


# ---------- MAIN FLOW ----------
def main():
    articles = fetch_news()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    video_jobs = []          

    for article in articles:
        title = article.get("title", "Untitled")
        description = article.get("description", "")
        image_url = article.get("urlToImage", "")

        folder_name = slugify(title)
        folder_path = os.path.join(OUTPUT_DIR, folder_name)
        os.makedirs(folder_path, exist_ok=True)

        # Save raw response
        save_text(os.path.join(folder_path, "responseJSON.txt"), json.dumps(article, indent=2))

        # Generate script
        full_gemini_api_res = generate_script(title, description,folder_path)
        script = full_gemini_api_res['script']
        news_des = full_gemini_api_res['description']
        news_title = full_gemini_api_res['title']
        background_music_file, background_image_file = get_background_assets(full_gemini_api_res['theme'])
        
        print("Sected background_music_file.... \n",background_music_file)
        print("Sected background_image_file.... \n",background_image_file)
        save_text(os.path.join(folder_path, "script.txt"), script)

        # TTS audio
        audio_path = os.path.join(folder_path, "audio.mp3")
        text_to_speech(script, audio_path)

        # Subtitles
        subtitle_path = create_subtitle_with_whisper(audio_path, folder_path)

        # Image
        image_path = os.path.join(folder_path, "image.jpg")
        if image_url:
            download_image(image_url, image_path)

        # Final video
        video_path = os.path.join(folder_path, "final_video.mp4")
        
        # save job details
        video_jobs.append({
            "title": escape_quotes(news_title),
            "image": image_path.replace("\\", "/"),
            "audio": audio_path.replace("\\", "/"),
            "subtitle": subtitle_path.replace("\\", "/"),
            "background_image": background_image_file,
            "background_music": background_music_file,
            "video": video_path.replace("\\", "/"),
            "description": escape_quotes(news_des)
        })
    
    for job in video_jobs:
        
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['image'])
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['audio'])
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['background_music'])
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['subtitle'])
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['video'])
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['background_image'])
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['title'])
        print("/n /n /n JOB ---------------------------------------------------------------- /n/n/n", job['description'])
        if os.path.exists(job["image"]) and os.path.exists(job["audio"]) and os.path.exists(job["subtitle"]):
            create_final_video(job["image"], job["audio"], job["background_music"], job["subtitle"], job["video"],job["background_image"],job["title"], job["description"])
        else :
            print(f" Skipping {job['title']}  missing files")

if __name__ == "__main__":
    main()
