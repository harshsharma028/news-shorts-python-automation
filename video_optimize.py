import subprocess
import os

def escape(text: str) -> str:
    """
    Escape text for ffmpeg filter arguments.
    """
    return (text or "").replace("\\", "\\\\").replace("'", r"\'").replace(":", r"\:")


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



def escape_quotes(text: str) -> str:
    """
    Escape single and double quotes for safer ffmpeg drawtext usage.
    """
    if text is None:
        return ""
    return text.replace("\\", "\\\\").replace("'", "").replace('"', '')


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

create_final_video(
                image_file="final_youtube_shots/photos_historic_flash_floods_hit_milwaukee_as_midwest_faces_heavy_rains_threat_axios/image.jpg",
                main_audio="final_youtube_shots/colorado_prison_evacuated_as_growing_wildfire_becomes_one_of_the_largest_in_state_history_cnn/audio.mp3",
                background_music="news_backgound_themes/common_theme/common_news_backgound_music.mp3",
                subtitle_file="final_youtube_shots/colorado_prison_evacuated_as_growing_wildfire_becomes_one_of_the_largest_in_state_history_cnn/subtitle.srt",
                output_file="New_Video_setup1.mp4",
                background_image="Untitled design (1).jpg",
                title_text="Prison Break! (Fire Edition)",
                subtitle_text="A significant incident is unfolding in Colorado as one of the states largest wildfires continues its rapid expansion. This massive blaze forced the complete evacuation of a Colorado prison, relocating inmates for their safety. The wildfires intensity is fueled by gusty winds and critically low humidity, making containment efforts challenging. Authorities have issued urgent warnings to residents in remote areas, advising them to prepare for potential evacuation orders. This escalating situation highlights the severe impact of natural disasters on communities and infrastructure. Officials are closely monitoring the fires progression and its potential threat to more residential zones. Stay tuned for further updates on this developing crisis."
            )
