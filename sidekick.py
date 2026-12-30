import base64
import html as html_lib
import http.server
import json
import re
import socketserver
import subprocess
import urllib.parse
import cv2
import numpy as np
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


def get_transcript_entries(video_id: str):
    try:
        return list(YouTubeTranscriptApi().fetch(video_id))
    except Exception as e:
        print("Transcript error:", e)
        return []


def skin_ratio_of(bgr_img) -> float:
    """Returns fraction of skin-tone pixels in an image region."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 22, 55], dtype=np.uint8)
    upper_skin = np.array([24, 185, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    return float(np.mean(mask > 0))


def filter_real_diagrams(snapshots: list[dict], transcript_entries) -> list[dict]:
    """Keeps real diagrams & auto-cropped split-screens while skipping talking heads and end-cards."""
    if not snapshots:
        return []

    max_sec = max(int(s.get("seconds", 0)) for s in snapshots)
    scored_frames = []
    kept_grays = []

    for s in snapshots:
        sec = int(s.get("seconds", 0))
        # Skip intro cards (first 12s) and outro/sponsor end-cards (last 18s if video > 45s)
        if sec < 12 or (max_sec > 45 and sec > max_sec - 18):
            continue

        img_url = s.get("image", "")
        if "," not in img_url:
            continue
        try:
            raw = base64.b64decode(img_url.split(",", 1)[1])
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            h, w = frame.shape[:2]
            left_half = frame[:, : w // 2]
            right_half = frame[:, w // 2 :]
            left_skin = skin_ratio_of(left_half)
            right_skin = skin_ratio_of(right_half)
            total_skin = (left_skin + right_skin) / 2.0

            # Case A: Split-screen (presenter on left, diagram/equations on right) -> auto-crop right half
            if left_skin > 0.032 and right_skin < 0.015:
                frame = right_half
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            # Case B: Reverse split-screen (presenter on right, diagram on left) -> auto-crop left half
            elif right_skin > 0.032 and left_skin < 0.015:
                frame = left_half
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            # Case C: Full-screen talking head -> reject
            elif total_skin > 0.032:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            norm_gray = cv2.resize(gray, (320, 180))

            # Reject duplicate or near-identical slides
            if any(np.mean(cv2.absdiff(norm_gray, prev)) < 16.0 for prev in kept_grays):
                continue

            edges = cv2.Canny(gray, 80, 180)
            edge_density = float(np.mean(edges > 0))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            if edge_density < 0.012 or edge_density > 0.28 or sharpness < 80:
                continue

            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            bg_uniformity = float(np.max(hist) / gray.size)
            total_score = (edge_density * 100.0) + (bg_uniformity * 25.0)

            kept_grays.append(norm_gray)

            nearby_words = [
                e.text.replace("\n", " ").strip()
                for e in transcript_entries
                if abs(e.start - sec) <= 6
            ]
            context_line = " ".join(nearby_words)[:110] or f"Diagram at {fmt_ts(sec)}"

            scored_frames.append({
                "score": total_score,
                "seconds": sec,
                "image": img_url,
                "label": context_line,
            })
        except Exception:
            continue

    scored_frames.sort(key=lambda x: x["score"], reverse=True)
    top = scored_frames[:6]
    top.sort(key=lambda x: x["seconds"])
    return top


def build_notes_page(video_title: str, watch_url: str, notes_text: str, diagrams: list[dict]) -> str:
    safe_title = html_lib.escape(video_title or "YouTube Study Notes")
    safe_notes = html_lib.escape(notes_text)
    diag_blocks = []
    for d in diagrams:
        sec = int(d.get("seconds", 0))
        ts = fmt_ts(sec)
        label = html_lib.escape(d.get("label") or f"Diagram at {ts}")
        jump_url = f"{watch_url}&t={sec}s"
        diag_blocks.append(
            f'<div class="card"><div class="cap"><a href="{jump_url}" target="_blank" style="color:#a5b4fc;text-decoration:none;">[{ts}] {label} ↗</a></div><img src="{d["image"]}" /></div>'
        )
    diags_html = (
        f'<h2>Extracted Diagrams & Visuals ({len(diag_blocks)})</h2><div class="grid">{"".join(diag_blocks)}</div>'
        if diag_blocks
        else '<h2>Extracted Diagrams & Visuals</h2><p style="color:#a1a1aa;font-size:13px;">No clean diagram slides were detected in the recorded frames.</p>'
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


def process_video(video_url: str, video_title: str, snapshots: list[dict]):
    global LATEST_HTML
    vid_id = extract_youtube_id(video_url)
    if not vid_id:
        return False

    entries = get_transcript_entries(vid_id)
    if not entries:
        return False

    lines, total = [], 0
    for e in entries:
        line = f"[{fmt_ts(e.start)}] {e.text.replace(chr(10), ' ').strip()}"
        lines.append(line)
        total += len(line)
        if total >= 14000:
            break
    transcript = "\n".join(lines)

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

    real_diagrams = filter_real_diagrams(snapshots, entries)
    watch_url = urllib.parse.urlunparse(("https", "youtube.com", "/watch", "", f"v={vid_id}", ""))
    LATEST_HTML = build_notes_page(video_title, watch_url, notes_text, real_diagrams)

    # Open finished notes + sorted diagrams in a BACKGROUND Chrome tab (-g keeps YouTube focused)
    subprocess.Popen(["open", "-g", "-a", "Google Chrome", f"http://localhost:{PORT}/view"])
    return True


class SidekickHandler(http.server.BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/view"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(LATEST_HTML.encode("utf-8"))

    def do_POST(self):
        if self.path == "/trigger":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            process_video(
                body.get("url", ""),
                body.get("title", "YouTube Notes"),
                body.get("snapshots", []),
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b"ok")

    def log_message(self, format, *args):
        pass


print(f"Sidekick Smart Diagram + Notes Engine running on port {PORT}...")
with socketserver.TCPServer(("", PORT), SidekickHandler) as httpd:
    httpd.serve_forever()
