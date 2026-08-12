import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import requests
import streamlit as st
import yt_dlp
from dotenv import load_dotenv


# ============================================================
# CONFIGURATION
# ============================================================

APP_TITLE = "AI Video Analysis Engine"
API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
MODEL_NAME = "accounts/fireworks/models/minimax-m3"
MAX_UPLOAD_MB = 200
MAX_FRAMES = 64
TEMP_DIR = Path.cwd() / "Videos"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

STYLE_NAMES = [
    "Formal",
    "Sarcastic",
    "Humorous Tech",
    "Humorous Non-Tech",
]

LANGUAGES = sorted(
    [
        "English", "Bengali", "Spanish", "French", "German", "Hindi", "Arabic",
        "Portuguese", "Russian", "Japanese", "Chinese", "Urdu", "Indonesian",
        "Italian", "Korean", "Turkish", "Vietnamese", "Tamil", "Telugu",
        "Marathi", "Dutch", "Thai", "Gujarati", "Polish", "Ukrainian",
        "Malayalam", "Kannada", "Oriya", "Punjabi", "Romanian", "Bhojpuri",
        "Azerbaijani", "Persian", "Maithili", "Hausa", "Burmese",
        "Serbo-Croatian", "Uzbek", "Yoruba", "Amharic", "Sindhi", "Igbo",
        "Nepali", "Sinhala", "Khmer", "Somali", "Assamese", "Cebuano",
        "Greek", "Czech", "Swedish", "Hungarian", "Belarusian", "Zulu",
        "Bulgarian", "Danish", "Finnish", "Slovak", "Norwegian", "Hebrew",
        "Lithuanian", "Slovenian", "Latvian", "Estonian", "Macedonian",
        "Georgian", "Albanian", "Armenian", "Icelandic", "Maltese", "Malay",
        "Swahili", "Tagalog", "Afrikaans", "Basque", "Catalan", "Esperanto",
        "Galician", "Haitian Creole", "Irish", "Javanese", "Latin", "Maori",
        "Mongolian", "Sundanese", "Tajik", "Tatar", "Tibetan", "Turkmen",
        "Welsh", "Yiddish", "Bosnian", "Croatian", "Serbian", "Fijian",
        "Hmong", "Kazakh", "Kurdish", "Lao", "Luxembourgish", "Malagasy",
        "Pashto", "Samoan", "Shona", "Uyghur", "Xhosa",
    ]
)



LANGUAGE_NATIVE_NAMES = {
    "English": "English",
    "Bengali": "Bengali (Bangla / বাংলা)",
    "Spanish": "Spanish (Español)",
    "French": "French (Français)",
    "German": "German (Deutsch)",
    "Hindi": "Hindi (हिन्दी)",
    "Arabic": "Arabic (العربية)",
    "Portuguese": "Portuguese (Português)",
    "Russian": "Russian (Русский)",
    "Japanese": "Japanese (日本語)",
    "Chinese": "Simplified Chinese (中文 / 简体中文)",
    "Urdu": "Urdu (اردو)",
    "Italian": "Italian (Italiano)",
    "Korean": "Korean (한국어)",
    "Turkish": "Turkish (Türkçe)",
    "Dutch": "Dutch (Nederlands)",
    "Greek": "Greek (Ελληνικά)",
    "Hebrew": "Hebrew (עברית)",
    "Persian": "Persian (فارسی)",
    "Thai": "Thai (ไทย)",
    "Vietnamese": "Vietnamese (Tiếng Việt)",
    "Indonesian": "Indonesian (Bahasa Indonesia)",
    "Malay": "Malay (Bahasa Melayu)",
    "Swedish": "Swedish (Svenska)",
    "Danish": "Danish (Dansk)",
    "Finnish": "Finnish (Suomi)",
    "Norwegian": "Norwegian (Norsk)",
    "Polish": "Polish (Polski)",
    "Czech": "Czech (Čeština)",
    "Hungarian": "Hungarian (Magyar)",
    "Romanian": "Romanian (Română)",
    "Ukrainian": "Ukrainian (Українська)",
    "Bulgarian": "Bulgarian (Български)",
    "Serbian": "Serbian (Српски)",
    "Croatian": "Croatian (Hrvatski)",
    "Slovak": "Slovak (Slovenčina)",
    "Slovenian": "Slovenian (Slovenščina)",
    "Lithuanian": "Lithuanian (Lietuvių)",
    "Latvian": "Latvian (Latviešu)",
    "Estonian": "Estonian (Eesti)",
    "Georgian": "Georgian (ქართული)",
    "Armenian": "Armenian (Հայերեն)",
    "Albanian": "Albanian (Shqip)",
    "Mongolian": "Mongolian (Монгол)",
    "Nepali": "Nepali (नेपाली)",
    "Sinhala": "Sinhala (සිංහල)",
    "Assamese": "Assamese (অসমীয়া)",
    "Punjabi": "Punjabi (ਪੰਜਾਬੀ)",
    "Gujarati": "Gujarati (ગુજરાતી)",
    "Tamil": "Tamil (தமிழ்)",
    "Telugu": "Telugu (తెలుగు)",
    "Kannada": "Kannada (ಕನ್ನಡ)",
    "Malayalam": "Malayalam (മലയാളം)",
    "Marathi": "Marathi (मराठी)",
    "Oriya": "Odia (ଓଡ଼ିଆ)",
    "Burmese": "Burmese (မြန်မာ)",
    "Khmer": "Khmer (ខ្មែរ)",
    "Lao": "Lao (ລາວ)",
    "Pashto": "Pashto (پښتو)",
    "Kurdish": "Kurdish",
    "Swahili": "Swahili",
    "Afrikaans": "Afrikaans",
    "Tagalog": "Tagalog",
    "Welsh": "Welsh",
    "Irish": "Irish",
    "Yiddish": "Yiddish",
}


def get_language_instruction(target_language: str) -> str:
    label = LANGUAGE_NATIVE_NAMES.get(target_language, target_language)
    if target_language == "English":
        return (
            "Write every caption in English. Do not translate the captions into "
            "another language."
        )

    return (
        f"TARGET OUTPUT LANGUAGE: {label}. "
        f"EVERY GENERATED CAPTION TEXT MUST BE WRITTEN ENTIRELY IN {label}. "
        "Do NOT answer in English. Do NOT mix English sentences into the caption. "
        "The JSON property names may stay in English, but every 'text' value must be "
        "in the requested target language. Proper nouns, product names, and "
        "unavoidable technical names may remain unchanged."
    )


# ============================================================
# ENVIRONMENT / HELPERS
# ============================================================

load_dotenv()
API_KEY = os.getenv("FIREWORKS_API_KEY")

TEMP_DIR.mkdir(parents=True, exist_ok=True)


def clean_json_text(text: str) -> str:
    """Remove common Markdown wrappers before JSON parsing."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def clamp_confidence(value: Any, default: float = 0.85) -> float:
    try:
        score = float(value)
        if score > 1:
            score /= 100
        return max(0.0, min(1.0, score))
    except (TypeError, ValueError):
        return default


def normalize_results(raw: Any) -> dict[str, dict[str, Any]]:
    """Normalize model output into the four required styles."""
    if isinstance(raw, dict) and "results" in raw and isinstance(raw["results"], dict):
        raw = raw["results"]

    if not isinstance(raw, dict):
        raw = {}

    normalized: dict[str, dict[str, Any]] = {}

    for style in STYLE_NAMES:
        item = raw.get(style, {})

        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
            confidence = clamp_confidence(item.get("confidence", 0.85))
        else:
            text = str(item).strip()
            confidence = 0.85

        normalized[style] = {
            "text": text or "No caption was returned.",
            "confidence": confidence,
        }

    return normalized


def fallback_result(
    message: str,
    processing_time: float = 0.0,
    target_language: str | None = None,
) -> dict[str, Any]:
    return {
        "status": "API_FAILED",
        "target_language": target_language,
        "processing_time_seconds": round(processing_time, 2),
        "results": {
            style: {
                "text": message,
                "confidence": 0.0,
            }
            for style in STYLE_NAMES
        },
    }


def api_key_is_valid() -> bool:
    return bool(API_KEY and len(API_KEY.strip()) >= 20)


# ============================================================
# VIDEO INPUT / DOWNLOAD
# ============================================================

def download_cloud_video(url: str, index: int = 0) -> str | None:
    """
    Try Google Drive, yt-dlp, then direct HTTP streaming.
    Returns the downloaded local path or None.
    """
    output_path = TEMP_DIR / f"cloud_input_{index}.mp4"

    if output_path.exists():
        try:
            output_path.unlink()
        except OSError:
            pass

    # Google Drive
    if "drive.google.com" in url:
        try:
            match = re.search(r"/d/([a-zA-Z0-9_-]+)", url)
            if match:
                file_id = match.group(1)
                direct_url = f"https://docs.google.com/uc?export=download&id={file_id}"
                response = requests.get(direct_url, stream=True, timeout=90)
                response.raise_for_status()

                with output_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)

                if output_path.exists() and output_path.stat().st_size > 0:
                    return str(output_path)
        except Exception:
            pass

    # yt-dlp
    try:
        ydl_opts = {
            "format": "best[ext=mp4]/best",
            "outtmpl": str(output_path),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        if output_path.exists():
            return str(output_path)
    except Exception:
        pass

    # Direct URL
    try:
        response = requests.get(url, stream=True, timeout=90)
        response.raise_for_status()

        with output_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)

        if output_path.exists() and output_path.stat().st_size > 0:
            return str(output_path)
    except Exception:
        pass

    return None


# ============================================================
# VIDEO FRAME EXTRACTION
# ============================================================

def extract_video_frames(video_path: str, max_frames: int = MAX_FRAMES) -> list[str]:
    """
    Sample representative frames and convert them to base64 JPEG strings.
    """
    cap = cv2.VideoCapture(video_path)

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []

        sample_count = min(max_frames, total_frames)
        interval = max(1, total_frames // sample_count)

        frames: list[str] = []

        for index in range(sample_count):
            frame_number = min(index * interval, total_frames - 1)

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = cap.read()

            if not ok:
                continue

            frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            encoded_ok, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 82],
            )

            if not encoded_ok:
                continue

            frames.append(base64.b64encode(buffer).decode("utf-8"))

        return frames
    finally:
        cap.release()


# ============================================================
# FIREWORKS / MINIMAX M3
# ============================================================

def request_minimax(frames_base64: list[str], target_language: str) -> dict[str, Any]:
    language_lock = get_language_instruction(target_language)

    prompt = f"""
You are generating captions for a video. Treat the target language as a HARD output constraint.

{language_lock}

Analyze all supplied video frames as one continuous scene.

Generate exactly four distinct caption variations:
1. Formal
2. Sarcastic
3. Humorous Tech
4. Humorous Non-Tech

CONTENT RULES:
- Keep every caption grounded in what is visibly supported by the frames.
- Keep each caption under 80 words.
- Do not invent names, actions, locations, objects, or events.
- The four styles must be meaningfully different.
- Return ONLY valid JSON.

LANGUAGE RULES:
- Every caption "text" value MUST be in the requested target language.
- Never switch to English because the video contains English speech or text.
- Never mix English sentences into a non-English caption.
- The style keys must remain exactly:
  "Formal", "Sarcastic", "Humorous Tech", "Humorous Non-Tech".

Use exactly this JSON structure:

{{
  "Formal": {{"text": "...", "confidence": 0.00}},
  "Sarcastic": {{"text": "...", "confidence": 0.00}},
  "Humorous Tech": {{"text": "...", "confidence": 0.00}},
  "Humorous Non-Tech": {{"text": "...", "confidence": 0.00}}
}}

Confidence must be a number from 0.0 to 1.0 and represent confidence in visual grounding.

FINAL LANGUAGE CHECK:
Before returning the JSON, internally verify that all four "text" values are written in the requested target language. Rewrite any caption that is not in that language.
""".strip()

    final_language_lock = (
        f"FINAL INSTRUCTION: Return all four caption text values ONLY in "
        f"{LANGUAGE_NATIVE_NAMES.get(target_language, target_language)}. "
        "Do not return English caption sentences."
    )

    content = [{"type": "text", "text": prompt}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{frame}"},
        }
        for frame in frames_base64
    )
    content.append({"type": "text", "text": final_language_lock})

    payload = {
        "model": MODEL_NAME,
        "max_tokens": 1400,
        "temperature": 0.25,
        "top_p": 1,
        "top_k": 40,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }

    last_error = "Unknown API error"

    for attempt in range(3):
        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=450,
            )

            if response.status_code != 200:
                last_error = f"API returned HTTP {response.status_code}"
                try:
                    error_body = response.json()
                    message = error_body.get("error", {}).get("message")
                    if message:
                        last_error = str(message)
                except Exception:
                    pass

                if attempt < 2:
                    time.sleep(1.2)
                    continue

                return {"ok": False, "error": last_error}

            body = response.json()
            choices = body.get("choices", [])

            if not choices:
                last_error = "The API returned no choices."
                if attempt < 2:
                    time.sleep(1.2)
                    continue
                return {"ok": False, "error": last_error}

            message = choices[0].get("message", {})
            content_text = message.get("content", "")

            if not content_text:
                last_error = "The API returned an empty response."
                if attempt < 2:
                    time.sleep(1.2)
                    continue
                return {"ok": False, "error": last_error}

            parsed = json.loads(clean_json_text(content_text))
            return {"ok": True, "data": normalize_results(parsed)}

        except json.JSONDecodeError:
            last_error = "The AI response was not valid JSON."
        except requests.RequestException as exc:
            last_error = f"Network/API request failed: {exc}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < 2:
            time.sleep(1.2)

    return {"ok": False, "error": last_error}

def analyze_video(video_path: str, target_language: str) -> dict[str, Any]:
    started = time.perf_counter()

    if not api_key_is_valid():
        elapsed = time.perf_counter() - started
        return fallback_result(
            "AI analysis is unavailable because the Fireworks API key is not configured.",
            elapsed,
            target_language,
        )

    path = Path(video_path)

    if not path.exists():
        elapsed = time.perf_counter() - started
        return fallback_result(
            "The selected video could not be found.",
            elapsed,
            target_language,
        )

    if path.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
        elapsed = time.perf_counter() - started
        return fallback_result(
            f"The video exceeds the {MAX_UPLOAD_MB} MB file limit.",
            elapsed,
            target_language,
        )

    try:
        frames = extract_video_frames(str(path))

        if not frames:
            elapsed = time.perf_counter() - started
            return fallback_result(
                "No usable video frames could be extracted.",
                elapsed,
                target_language,
            )

        api_result = request_minimax(frames, target_language)
        elapsed = time.perf_counter() - started

        if not api_result.get("ok"):
            return fallback_result(
                str(api_result.get("error", "AI analysis failed.")),
                elapsed,
                target_language,
            )

        return {
            "status": "API_SUCCESS",
            "target_language": target_language,
            "processing_time_seconds": round(elapsed, 2),
            "results": api_result["data"],
        }

    except Exception as exc:
        elapsed = time.perf_counter() - started
        return fallback_result(
            f"Analysis failed: {exc}",
            elapsed,
            target_language,
        )


# ============================================================
# JSON EXPORT
# ============================================================

def generate_json_for_local_videos() -> None:
    """Generate the normal batch JSON using English only."""
    target_language = "English"

    videos = sorted(
        file
        for file in TEMP_DIR.iterdir()
        if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS
    )

    output: dict[str, Any] = {}

    for video in videos:
        # Pass the actual file path so batch generation works reliably.
        output[video.name] = analyze_video(str(video), target_language)

    with open("final_results.json", "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)

    print(
        f"Generated final_results.json for {len(videos)} local video(s) in English."
    )


# ============================================================
# PREMIUM UI
# ============================================================

def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --accent: #f63366;
            --accent-soft: #fff0f4;
            --ink: #171923;
            --muted: #667085;
            --border: #e9e7ee;
            --surface: #ffffff;
            --page: #f7f8fc;
            --success: #16845b;
            --success-soft: #e9f8f1;
        }

        .stApp {
            background:
                radial-gradient(circle at 82% 8%, rgba(246, 51, 102, 0.08), transparent 26%),
                radial-gradient(circle at 18% 20%, rgba(119, 89, 255, 0.07), transparent 24%),
                var(--page);
        }

        .block-container {
            max-width: 1480px;
            padding: 2.2rem 2.6rem 3.5rem;
        }

        .hero {
            background: linear-gradient(135deg, #ffffff 0%, #fffafd 52%, #f8f7ff 100%);
            border: 1px solid rgba(255,255,255,.85);
            border-radius: 28px;
            padding: 34px 38px 30px;
            box-shadow: 0 18px 50px rgba(32, 27, 54, 0.07);
            margin-bottom: 26px;
        }

        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 11px;
            border-radius: 999px;
            background: var(--accent-soft);
            color: var(--accent);
            font-size: 0.78rem;
            font-weight: 750;
            letter-spacing: .02em;
            margin-bottom: 14px;
        }

        .hero h1 {
            margin: 0;
            color: var(--ink);
            font-size: clamp(2.25rem, 4vw, 4rem);
            line-height: 1.02;
            letter-spacing: -0.045em;
            font-weight: 850;
        }

        .hero p {
            margin: 15px 0 0;
            color: var(--muted);
            max-width: 880px;
            font-size: 1.04rem;
            line-height: 1.65;
        }

        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 9px;
            margin-top: 20px;
        }

        .pill {
            padding: 8px 12px;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: #ffffff;
            color: #545c6e;
            font-size: 0.82rem;
            font-weight: 650;
        }

        .section-title {
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: -.02em;
            color: var(--ink);
            margin: 6px 0 12px;
        }

        .section-subtitle {
            color: var(--muted);
            font-size: .92rem;
            margin-bottom: 17px;
        }

        .panel {
            background: rgba(255,255,255,.86);
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 21px 22px;
            box-shadow: 0 10px 28px rgba(31, 35, 52, 0.04);
            margin-bottom: 16px;
        }

        .report-head {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 20px;
            padding: 0 2px 14px;
            border-bottom: 1px solid #eeeef2;
            margin-bottom: 16px;
        }

        .report-name {
            color: var(--ink);
            font-size: 1.18rem;
            font-weight: 800;
            letter-spacing: -.02em;
        }

        .report-meta {
            margin-top: 5px;
            color: var(--muted);
            font-size: .86rem;
        }

        .status {
            display: inline-flex;
            align-items: center;
            padding: 7px 11px;
            border-radius: 999px;
            font-size: .75rem;
            font-weight: 800;
            white-space: nowrap;
        }

        .status-ok {
            color: var(--success);
            background: var(--success-soft);
        }

        .status-error {
            color: #b42318;
            background: #fff1ef;
        }

        .caption-card {
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 18px 19px 16px;
            background: #ffffff;
            box-shadow: 0 8px 22px rgba(40, 35, 60, .035);
            margin-bottom: 12px;
        }

        .caption-title {
            color: var(--ink);
            font-size: .96rem;
            font-weight: 800;
            margin-bottom: 10px;
        }

        .caption-text {
            color: #303747;
            font-size: .96rem;
            line-height: 1.72;
        }

        .confidence-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin-top: 15px;
            color: #687084;
            font-size: .78rem;
            font-weight: 700;
        }

        .confidence-row strong {
            color: var(--accent);
            font-size: .8rem;
        }

        .confidence-track {
            height: 7px;
            border-radius: 999px;
            background: #f0eff4;
            overflow: hidden;
            margin-top: 13px;
        }

        .confidence-fill {
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, #f63366, #ff6d92);
        }

        .time-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 7px 10px;
            border-radius: 999px;
            background: #f7f5fb;
            color: #5e6475;
            font-size: .79rem;
            font-weight: 700;
        }

        div[data-testid="stFileUploader"] {
            background: #fafafe;
            border: 1px dashed #d7d5df;
            border-radius: 17px;
            padding: 7px;
        }

        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 13px;
            min-height: 46px;
            font-weight: 750;
        }

        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #f63366, #ff4a79);
            border: 0;
            color: white;
            box-shadow: 0 10px 22px rgba(246, 51, 102, .22);
        }

        div.stButton > button[kind="primary"]:hover {
            filter: brightness(.98);
        }

        .sidebar-note {
            color: #707788;
            font-size: .79rem;
            line-height: 1.55;
            padding-top: 6px;
        }

        .empty-state {
            padding: 42px 24px;
            text-align: center;
            background: rgba(255,255,255,.7);
            border: 1px dashed #d9d7df;
            border-radius: 22px;
        }

        .empty-state h3 {
            color: var(--ink);
            margin: 0 0 7px;
        }

        .empty-state p {
            color: var(--muted);
            margin: 0 auto;
            max-width: 520px;
            line-height: 1.6;
        }

        @media (max-width: 900px) {
            .block-container {
                padding: 1.1rem 1rem 2.5rem;
            }
            .hero {
                padding: 25px 22px;
                border-radius: 22px;
            }
            .hero h1 {
                font-size: 2.45rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_confidence(confidence: float) -> None:
    pct = int(round(clamp_confidence(confidence) * 100))
    st.markdown(
        f"""
        <div class="confidence-track">
            <div class="confidence-fill" style="width:{pct}%"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_caption_card(style: str, item: dict[str, Any]) -> None:
    confidence = clamp_confidence(item.get("confidence", 0.85))
    pct = int(round(confidence * 100))
    text = str(item.get("text", "No caption was returned.")).strip()

    st.markdown(
        f"""
        <div class="caption-card">
            <div class="caption-title">{style}</div>
            <div class="caption-text">{text}</div>
            <div class="confidence-row">
                <span>Confidence</span>
                <strong>{pct}%</strong>
            </div>
            <div class="confidence-track">
                <div class="confidence-fill" style="width:{pct}%"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_report(video_name: str, report: dict[str, Any]) -> None:
    ok = report.get("status") == "API_SUCCESS"
    language = report.get("target_language") or "Unavailable"
    processing_time = float(report.get("processing_time_seconds", 0.0))

    status_text = "Analysis complete" if ok else "Analysis unavailable"
    status_class = "status-ok" if ok else "status-error"

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="report-head">
            <div>
                <div class="report-name">🎬 {video_name}</div>
                <div class="report-meta">Language: {language}</div>
            </div>
            <div style="display:flex;align-items:center;gap:9px;flex-wrap:wrap;justify-content:flex-end;">
                <span class="time-chip">⏱ {processing_time:.2f}s</span>
                <span class="status {status_class}">{"✓" if ok else "!"} {status_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for style in STYLE_NAMES:
        render_caption_card(style, report.get("results", {}).get(style, {}))

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# STREAMLIT APP
# ============================================================

def run_web_app() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_styles()

    if "data" not in st.session_state:
        st.session_state.data = {}

    if "analysis_language" not in st.session_state:
        st.session_state.analysis_language = None

    # Sidebar
    with st.sidebar:
        st.markdown("## 🎛 Analysis")
        st.caption("Configure your video analysis.")

        target_language = st.selectbox(
            "Target language",
            LANGUAGES,
            index=LANGUAGES.index("English"),
        )

        previous_language = st.session_state.get("analysis_language")
        if (
            previous_language is not None
            and previous_language != target_language
            and st.session_state.data
        ):
            st.session_state.data = {}
            try:
                Path("web_results.json").unlink(missing_ok=True)
            except OSError:
                pass

        source_mode = st.radio(
            "Video source",
            ["Upload / Local Batch", "Cloud / Social URL"],
        )

        st.divider()
        st.caption(
            f"All generated captions will be written in **{LANGUAGE_NATIVE_NAMES.get(target_language, target_language)}**."
        )

        if source_mode == "Upload / Local Batch":
            local_videos = sorted(
                file.name
                for file in TEMP_DIR.iterdir()
                if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS
            )

            selected_videos = st.multiselect(
                "Local videos",
                local_videos,
                default=local_videos,
                help="Choose videos already present in the Videos folder.",
            )

            uploaded = st.file_uploader(
                "Add videos",
                type=list(VIDEO_EXTENSIONS),
                accept_multiple_files=True,
                help=f"Maximum {MAX_UPLOAD_MB} MB per file.",
            )

            st.caption(
                f"Supports MP4, AVI, MOV, MKV • up to {MAX_UPLOAD_MB} MB per file"
            )

            start = st.button(
                "✨ Start Analysis",
                type="primary",
                use_container_width=True,
            )

            if st.button("⏹ Stop Code", use_container_width=True):
                os._exit(0)

            if not api_key_is_valid():
                st.warning("API key is not configured in .env.")

            if start:
                paths_to_analyze: list[str] = []

                if uploaded:
                    for file_buffer in uploaded:
                        save_path = TEMP_DIR / file_buffer.name
                        save_path.write_bytes(file_buffer.getbuffer())
                        paths_to_analyze.append(str(save_path))

                for name in selected_videos:
                    if name not in [Path(p).name for p in paths_to_analyze]:
                        paths_to_analyze.append(str(TEMP_DIR / name))

                if not paths_to_analyze:
                    st.error("Select or upload at least one video.")
                else:
                    progress = st.progress(0)
                    status_box = st.empty()
                    results: dict[str, Any] = {}

                    for index, video_path in enumerate(paths_to_analyze, start=1):
                        name = Path(video_path).name
                        status_box.info(f"Analyzing {index} of {len(paths_to_analyze)} — {name}")

                        results[name] = analyze_video(video_path, target_language)
                        progress.progress(index / len(paths_to_analyze))

                    st.session_state.data = results
                    st.session_state.analysis_language = target_language

                    with open("web_results.json", "w", encoding="utf-8") as handle:
                        json.dump(results, handle, indent=2, ensure_ascii=False)

                    status_box.success(
                        f"Completed {len(results)} video analysis job(s)."
                    )

        else:
            st.markdown("#### Video links")
            urls_text = st.text_area(
                "Paste one video URL per line",
                height=155,
                placeholder=(
                    "https://...\n"
                    "https://..."
                ),
                label_visibility="collapsed",
            )

            st.caption("Google Drive, supported social/video URLs, and direct links")

            fetch = st.button(
                "✨ Fetch & Analyze",
                type="primary",
                use_container_width=True,
            )

            if st.button("⏹ Stop Code", use_container_width=True):
                os._exit(0)

            if not api_key_is_valid():
                st.warning("API key is not configured in .env.")

            if fetch:
                urls = [line.strip() for line in urls_text.splitlines() if line.strip()]

                if not urls:
                    st.error("Enter at least one valid video URL.")
                else:
                    progress = st.progress(0)
                    status_box = st.empty()
                    results: dict[str, Any] = {}

                    for index, url in enumerate(urls, start=1):
                        status_box.info(f"Downloading {index} of {len(urls)}")

                        downloaded = download_cloud_video(url, index=index)

                        if not downloaded:
                            results[url] = fallback_result(
                                "The video could not be downloaded.",
                                target_language=target_language,
                            )
                        else:
                            try:
                                results[url] = analyze_video(
                                    downloaded,
                                    target_language,
                                )
                            finally:
                                try:
                                    Path(downloaded).unlink(missing_ok=True)
                                except OSError:
                                    pass

                        progress.progress(index / len(urls))

                    st.session_state.data = results
                    st.session_state.analysis_language = target_language

                    with open("web_results.json", "w", encoding="utf-8") as handle:
                        json.dump(results, handle, indent=2, ensure_ascii=False)

                    status_box.success(
                        f"Completed {len(results)} video analysis job(s)."
                    )

    # Hero
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">✦ MULTIMODAL VIDEO INTELLIGENCE</div>
            <h1>AI Video Analysis Engine</h1>
            <p>
                Turn video into polished, multilingual captions with four distinct
                writing styles and a transparent visual-grounding confidence score.
            </p>
            <div class="pill-row">
                <span class="pill">MiniMax M3</span>
                <span class="pill">64-frame sampling</span>
                <span class="pill">4 caption styles</span>
                <span class="pill">100+ languages</span>
                <span class="pill">200 MB upload guard</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.data:
        st.markdown(
            """
            <div class="empty-state">
                <h3>Ready when you are</h3>
                <p>
                    Choose a local video or paste a supported video URL from the
                    sidebar, then start the analysis to see your four caption styles.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    col_left, col_right = st.columns([0.82, 1.65], gap="large")

    with col_left:
        st.markdown('<div class="section-title">1. Source</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Your selected inputs for this session.</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown("**Current session**")
            st.write(f"{len(st.session_state.data)} report(s)")
            active_language = st.session_state.get("analysis_language") or target_language
            st.write(f"Language: **{active_language}**")
            st.write("JSON results are saved automatically.")

        json_bytes = json.dumps(
            st.session_state.data,
            indent=2,
            ensure_ascii=False,
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Results JSON",
            data=json_bytes,
            file_name="web_results.json",
            mime="application/json",
            use_container_width=True,
        )

    with col_right:
        st.markdown('<div class="section-title">2. Analysis reports</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Clean results with confidence and processing time.</div>',
            unsafe_allow_html=True,
        )

        for video_name, report in st.session_state.data.items():
            render_report(video_name, report)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].lower() == "generate_json":
        generate_json_for_local_videos()
    else:
        run_web_app()