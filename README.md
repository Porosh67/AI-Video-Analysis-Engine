# AI Video Analysis Engine

Premium Streamlit-based AI video analysis application powered by Fireworks AI MiniMax M3.

## Features

- Local video analysis
- Batch video processing
- Video upload support up to 200 MB per file
- Google Drive video URL support
- Supported video/social URLs through yt-dlp
- Direct video URL fallback download
- OpenCV representative frame sampling
- Up to 64 sampled frames by default for faster analysis
- Fireworks AI MiniMax M3 multimodal analysis
- Four caption styles:
  - Formal
  - Sarcastic
  - Humorous Tech
  - Humorous Non-Tech
- 100+ target languages in the web application
- Language-aware web analysis
- Confidence score displayed below each caption
- Confidence progress bar
- Processing time displayed for each report
- API retry and fallback handling
- Clean JSON export
- Premium Streamlit interface
- VS Code Run and Debug configurations

---

## JSON Behavior

### `web_results.json`

This is the language-aware web result.

The language selected in the Streamlit sidebar is used for the AI analysis.

Example:

```text
Bengali selected
        ↓
Bengali captions
        ↓
web_results.json
```

The selected language is also stored in the JSON result.

### `final_results.json`

This is the normal batch JSON.
The Generate JSON debug option always uses:

**English**

It does not depend on the web application's language selector.
This option is intended for normal/local batch JSON generation.

## Project Structure

```text
Hackathon_Project_2/
│
├── .streamlit/
│   └── config.toml
│
├── .vscode/
│   ├── launch.json
│   └── settings.json
│
├── Videos/
│   └── video files
│
├── .env
├── .gitignore
├── main_code.py
├── requirements.txt
├── README.md
├── final_results.json
└── web_results.json
```

## Fireworks AI Configuration

The application uses the Fireworks AI OpenAI-compatible Chat Completions API.

### API Endpoint
`https://api.fireworks.ai/inference/v1/chat/completions`

### Model
`accounts/fireworks/models/minimax-m3`

### Environment Variable
Keep the existing `.env` file in the project root:

```env
FIREWORKS_API_KEY=YOUR_FIREWORKS_API_KEY
```

Do not commit `.env` to Git.
The application loads the API key using `python-dotenv`.

## Installation

Open the project folder in VS Code and run:

```bash
pip install -r requirements.txt
```

## Normal Run

Run the Streamlit application with:

```bash
python -m streamlit run main_code.py
```

The application should open in the browser.
Default local address: `http://localhost:8501`

## VS Code Run and Debug

The project contains exactly two debug options.

### 1. Generate JSON

**Runs:**
```bash
main_code.py generate_json
```

**Behavior:**
```text
Videos/
   ↓
Local video analysis
   ↓
English captions
   ↓
final_results.json
```

This option always uses English.
It does not use the web application's language selector.

### 2. Run Web App

**Runs:**
```bash
python -m streamlit run main_code.py
```

**Behavior:**
```text
Open Streamlit UI
        ↓
Select language
        ↓
Select/upload video
        ↓
Start analysis
        ↓
Generate captions
        ↓
web_results.json
```

## Video Sources

The application supports local and remote video sources.

### Local Videos

Supported formats:
- `.mp4`
- `.avi`
- `.mov`
- `.mkv`

Videos inside the `Videos` folder can be selected for batch analysis.

### Uploaded Videos

Users can upload additional videos directly through the Streamlit interface.
Maximum upload size: **200 MB per file**

### Cloud / Social URLs

Supported approaches include:
- Google Drive URLs
- URLs supported by `yt-dlp`
- Direct video URLs

The application uses multiple download methods with fallback handling.

## Processing Pipeline

```text
Video Input
      ↓
Local File / Upload / URL
      ↓
Download When Required
      ↓
Video Validation
      ↓
Representative Frame Sampling
      ↓
Base64 Image Encoding
      ↓
Fireworks AI MiniMax M3
      ↓
Structured JSON Response
      ↓
Result Normalization
      ↓
Caption Generation
      ↓
Confidence Score
      ↓
Processing Time
      ↓
Streamlit UI
      ↓
JSON Export
```

## Caption Styles

Every successful analysis generates four caption variations.

- **Formal:** Professional and descriptive caption.
- **Sarcastic:** Witty and sarcastic caption.
- **Humorous Tech:** Humorous caption with a technology-oriented style.
- **Humorous Non-Tech:** General creative and humorous caption.

## Confidence Score

The confidence score is displayed below the generated caption.

**Layout:**

Formal

Generated caption text goes here.

Confidence                         87%
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The confidence value is stored in JSON as a number between `0.0` and `1.0`.
Example: `"confidence": 0.87`

The confidence value represents the model's reported confidence in the visual grounding of the generated caption.
It should not be interpreted as a calibrated probability.

## Processing Time

Processing time is intentionally shown because it is useful to the user.
Example: `6.58s`

The processing time is also stored in the JSON: `"processing_time_seconds": 6.58`

## JSON Output

The exported JSON is intentionally kept clean and focused on application results.

Example:

```json
{
  "Video 2.mp4": {
    "status": "API_SUCCESS",
    "target_language": "English",
    "processing_time_seconds": 6.58,
    "results": {
      "Formal": {
        "text": "Example caption.",
        "confidence": 0.87
      },
      "Sarcastic": {
        "text": "Example caption.",
        "confidence": 0.91
      },
      "Humorous Tech": {
        "text": "Example caption.",
        "confidence": 0.89
      },
      "Humorous Non-Tech": {
        "text": "Example caption.",
        "confidence": 0.90
      }
    }
  }
}
```

## JSON Privacy / Cleanup

The application intentionally does not export unnecessary internal information.
The JSON does not include:
- API keys
- API tokens
- Input token counts
- Output token counts
- Cached token counts
- API endpoint information
- Internal model identifiers
- Internal frame counts
- Other unnecessary infrastructure metadata

Only useful application-level result information is exported.

## Error Handling

The application includes handling for:
- Missing API key
- Invalid API key configuration
- Missing video files
- Videos larger than 200 MB
- Empty or corrupted videos
- Failed frame extraction
- API failures
- Network failures
- Invalid JSON responses
- Failed URL downloads

When an analysis fails, the application returns a structured result instead of crashing the entire application.

## Security

- API key is loaded from `.env`
- `.env` should remain private
- `.env` should not be committed to Git
- `.gitignore` should remain in place
- Internal API infrastructure is not displayed to users
- Temporary downloaded files are removed after processing when possible

## Main Files

### `main_code.py`
Contains the complete application logic:
- Streamlit interface
- Video selection
- File upload
- Batch processing
- URL downloading
- Video validation
- Frame extraction
- Fireworks AI integration
- MiniMax M3 request handling
- Retry logic
- Error handling
- Caption generation
- Confidence scoring
- Processing time measurement
- JSON generation
- Result display

### `.streamlit/config.toml`
Contains Streamlit configuration including:
- Theme
- Server settings
- 200 MB upload limit
- Browser behavior

Important configuration:

```toml
[theme]
primaryColor = "#F63366"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
maxUploadSize = 200
headless = false
```

### `.vscode/launch.json`
Contains exactly two debug configurations:
1. Generate JSON
2. Run Web App

### `.vscode/settings.json`
Contains Code Runner settings for launching the Streamlit application.

### `requirements.txt`
Contains the Python dependencies required by the project.

## Technology Stack

- Python
- Streamlit
- OpenCV
- Requests
- python-dotenv
- yt-dlp
- Fireworks AI
- MiniMax M3
- JSON
- Base64

## Application Goal

The goal of this project is to provide a polished AI-powered video analysis experience that can accept videos from multiple sources, analyze visual content using multimodal AI, generate multilingual captions in four different styles, display confidence clearly, show processing time, and export clean structured JSON results.
The interface is intentionally focused on the product experience rather than exposing unnecessary backend or infrastructure information.