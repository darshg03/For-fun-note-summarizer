import base64
import html as html_lib
import http.server
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import urllib.parse
import cv2
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from youtube_transcript_api import YouTubeTranscriptApi

PORT = 8765
LATEST_HTML = "<h2>No notes extracted yet—click the purple dot on YouTube first!</h2>"

print("Loading local Llama 3.2 model onto Mac GPU...")
MODEL_PATH = hf_hub_download(
    repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
    filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf",
)
llm = Llama(model_path=MODEL_PATH, n_ctx=8192, n_gpu_layers=-1, verbose=False)


def extract_youtube_id(url: str):
    for p in (
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"youtube\.com\/shorts\/([0-9A-Za-z_-]{11})",
    ):
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def fmt_ts(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def get_transcript(video_id: str, max_chars: int = 14000) -> str:
    try:
        entries = YouTubeTranscriptApi().fetch(video_id)
        lines, total = [], 0
        for e in entries:
            line = f"[{fmt_ts(e.start)}] {e.text.replace(chr(10), ' ').strip()}"
            lines.append(line)
            total += len(line)
            if total >= max_chars:
                break
        return "\n".join(lines)
    except Exception as e:
        print("Transcript error:", e)
        return ""


def grab_video_frames(watch_url: str, timestamps_sec: list[int]) -> list[str]:
    """Uses your .venv's yt-dlp directly + OpenCV to capture exact video frames."""
    if not timestamps_sec:
        return []
    tmp_dir = tempfile.mkdtemp()
    vid_path = os.path.join(tmp_dir, "video.mp4")
    images = []
    try:
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "-f",
                "18/best[ext=mp4][height<=480]/worst[ext=mp4]",
                "-o",
                vid_path,
                watch_url,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if not os.path.exists(vid_path):
            print("yt-dlp error:", res.stderr[-300:])
            return []

        cap = cv2.VideoCapture(vid_path)
        for sec in timestamps_sec[:4]:
            cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
            ok, frame = cap.read()
            if ok:
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                b64 = base64.b64encode(buf).decode("utf-8")
                images.append(f"data:image/jpeg;base64,{b64}")
            else:
                images.append("")
        cap.release()
    except Exception as e:
        print("Frame grab error:", e)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return images


def build_notes_page(video_title: str, watch_url: str, notes_text: str, diagrams: list[dict]) -> str:
    safe_title = html_lib.escape(video_title or "YouTube Study Notes")
    safe_notes = html_lib.escape(notes_text)
    diag_blocks = []
    for d in diagrams:
        cap = html_lib.escape(f"[{d['timestamp']}] {d['label']}")
        jump_url = f"{watch_url}&t={d['seconds']}s"
        img_tag = (
            f'<img src="{d["image"]}" />'
            if d.get("image")
            else '<div style="font-size:12px;color:#a1a1aa;margin-top:6px;">(Frame preview unavailable—click timestamp above to jump directly to this visual)</div>'
        )
        diag_blocks.append(
            f'<div class="card"><div class="cap"><a href="{jump_url}" target="_blank" style="color:#a5b4fc;text-decoration:none;">{cap} ↗</a></div>{img_tag}</div>'
        )
    diags_html = (
        f'<h2>Key Visuals & Diagram Moments</h2><div class="grid">{"".join(diag_blocks)}</div>'
        if diag_blocks
        else ""
    )

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{safe_title} - Sidekick Notes</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f0f12; color: #f4f4f5; max-width: 860px; margin: 32px auto; padding: 0 20px; line-height: 1.6; }}
    .bar {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid #27272a; padding-bottom: 14px; margin-bottom: 20px; }}
    h1 {{ font-size: 20px; margin: 0; color: #a5b4fc; }}
    h2 {{ font-size: 17px; margin-top: 28px; color: #a5b4fc; }}
    button {{ background: #6366f1; color: white; border: none; border-radius: 8px; padding: 8px 14px; font-weight: 600; cursor: pointer; }}
    .notes {{ background: #18181b; border: 1px solid #27272a; border-radius: 12px; padding: 20px; white-space: pre-wrap; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-top: 12px; }}
    .card {{ background: #18181b; border: 1px solid #27272a; border-radius: 10px; padding: 12px; }}
    .cap {{ font-size: 13px; font-weight: 600; color: #c7d2fe; margin-bottom: 8px; }}
    img {{ width: 100%; border-radius: 6px; }}
  </style>
</head>
<body>
  <div class="bar">
    <h1>{safe_title}</h1>
    <button id="cp">Copy All Notes</button>
  </div>
  <div class="notes" id="txt">{safe_notes}</div>
  {diags_html}
  <script>
    document.getElementById("cp").onclick = () => {{
      navigator.clipboard.writeText(document.getElementById("txt").innerText);
      document.getElementById("cp").textContent = "Copied!";
      setTimeout(() => document.getElementById("cp").textContent = "Copy All Notes", 1500);
    }};
  </script>
</body>
</html>"""


def process_video(video_url: str, video_title: str):
    global LATEST_HTML
    vid_id = extract_youtube_id(video_url)
    if not vid_id:
        return False, "Not a YouTube video URL."

    transcript = get_transcript(vid_id)
    if not transcript:
        return False, "No captions/subtitles found on this video."

    # 1. Extract ALL important key points
    sys_prompt = (
        "You are an exhaustive study note extractor. Do NOT write a short summary.\n"
        "Extract EVERY important fact, concept, formula, step, rule, and example from the transcript.\n"
        "Organize cleanly by topic section with exact timestamps like [01:24] and clear bullet points."
    )
    out = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Video: {video_title}\n\nTranscript:\n{transcript}"},
        ],
        temperature=0.2,
        max_tokens=950,
    )
    notes_text = out["choices"][0]["message"]["content"].strip()

    # 2. Pick 4 important timestamps where key visual concepts, diagrams, or examples appear
    diag_out = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "Pick 4 important timestamps from the transcript where the main visual concepts, diagrams, or examples are shown.\n"
                    "You MUST output 4 lines in this exact format (one per line, no extra text):\n"
                    "MM:SS | Short title of visual/concept"
                ),
            },
            {"role": "user", "content": transcript[:10000]},
        ],
        temperature=0.1,
        max_tokens=160,
    )
    raw_diags = diag_out["choices"][0]["message"]["content"].strip()

    parsed_diags, seconds_list = [], []
    for line in raw_diags.splitlines():
        m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*\|\s*(.+)$", line)
        if m:
            mins, secs, label = int(m.group(1)), int(m.group(2)), m.group(3).strip()
            total_sec = mins * 60 + secs
            seconds_list.append(total_sec)
            parsed_diags.append(
                {"timestamp": f"{mins:02d}:{secs:02d}", "seconds": total_sec, "label": label, "image": ""}
            )

    # 3. Grab actual video frames using the guaranteed-valid watch URL
    watch_url = urllib.parse.urlunparse(("https", "youtube.com", "/watch", "", f"v={vid_id}", ""))
    frames = grab_video_frames(watch_url, seconds_list)
    for i, img_data in enumerate(frames):
        if i < len(parsed_diags):
            parsed_diags[i]["image"] = img_data

    LATEST_HTML = build_notes_page(video_title, watch_url, notes_text, parsed_diags)

    # 4. Open the finished notes page in a BACKGROUND Chrome tab (-g keeps YouTube focused!)
    subprocess.Popen(["open", "-g", "-a", "Google Chrome", f"http://localhost:{PORT}/view"])
    return True, "Notes opened in background tab!"


class SidekickHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/view":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(LATEST_HTML.encode("utf-8"))
        elif parsed.path == "/trigger":
            qs = urllib.parse.parse_qs(parsed.query)
            vid_url = qs.get("url", [""])[0]
            vid_title = qs.get("title", ["YouTube Notes"])[0]
            process_video(vid_url, vid_title)
            gif = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")
            self.send_response(200)
            self.send_header("Content-Type", "image/gif")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(gif)

    def log_message(self, format, *args):
        pass


print(f"Sidekick Silent YouTube Dot Engine running on port {PORT}...")
with socketserver.TCPServer(("", PORT), SidekickHandler) as httpd:
    httpd.serve_forever()
