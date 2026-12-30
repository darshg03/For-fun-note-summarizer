import base64
import html as html_lib
import http.server
import json
import os
import re
import socketserver
import subprocess
import tempfile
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


def ocr_frame(bgr_img) -> str:
    """Uses built-in macOS Vision OCR to read titles, labels, and formulas inside a diagram frame."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    try:
        cv2.imwrite(tmp.name, bgr_img)
        tmp.close()
        swift_code = f'''
        import Vision
        import AppKit
        let url = URL(fileURLWithPath: "{tmp.name}")
        if let img = NSImage(contentsOf: url),
           let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {{
            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .accurate
            let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
            try? handler.perform([req])
            let lines = (req.results ?? []).compactMap {{ $0.topCandidates(1).first?.string }}
            print(lines.joined(separator: " | "))
        }}
        '''
        return subprocess.check_output(["swift", "-e", swift_code], text=True, timeout=6).strip()
    except Exception:
        return ""
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)


def explain_single_diagram(slide_text: str, spoken_context: str, ts: str) -> str:
    """Asks Llama 3.2 to explain one specific diagram clearly in 2-3 short sentences."""
    try:
        out = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a clear, concise tutor explaining a single diagram from an educational video. "
                        "Using the text shown on the slide and what the speaker said at that moment, explain what this diagram shows and why it matters in 2-3 short, plain sentences."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Timestamp: [{ts}]\nText on Diagram Slide: {slide_text or '(Visual diagram)'}\nSpeaker Explanation: {spoken_context}",
                },
            ],
            temperature=0.2,
            max_tokens=140,
        )
        return out["choices"][0]["message"]["content"].strip()
    except Exception:
        return spoken_context


def skin_ratio_of(bgr_img) -> float:
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 22, 55], dtype=np.uint8)
    upper_skin = np.array([24, 185, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    return float(np.mean(mask > 0))


def filter_and_explain_diagrams(snapshots: list[dict], transcript_entries) -> list[dict]:
    """Filters real diagrams, auto-crops split-screens, and generates a tailored explanation for each one."""
    if not snapshots:
        return []

    max_sec = max(int(s.get("seconds", 0)) for s in snapshots)
    scored_frames = []
    kept_grays = []

    for s in snapshots:
        sec = int(s.get("seconds", 0))
        if sec < 10 or (max_sec > 45 and sec > max_sec - 15):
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

            if left_skin > 0.032 and right_skin < 0.015:
                frame = right_half
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            elif right_skin > 0.032 and left_skin < 0.015:
                frame = left_half
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            elif total_skin > 0.032:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            norm_gray = cv2.resize(gray, (320, 180))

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
            scored_frames.append({
                "score": total_score,
                "seconds": sec,
                "image": img_url,
                "frame": frame,
            })
        except Exception:
            continue

    scored_frames.sort(key=lambda x: x["score"], reverse=True)
    top = scored_frames[:6]
    top.sort(key=lambda x: x["seconds"])

    # Now generate a dedicated title + explanation for each kept diagram one by one
    explained = []
    for idx, item in enumerate(top, start=1):
        sec = item["seconds"]
        ts = fmt_ts(sec)
        slide_text = ocr_frame(item["frame"])
        spoken = " ".join(
            e.text.replace("\n", " ").strip()
            for e in transcript_entries
            if abs(e.start - sec) <= 10
        )
        title_snippet = (slide_text.split("|")[0].strip() if slide_text else "") or f"Diagram #{idx}"
        explanation = explain_single_diagram(slide_text, spoken, ts)
        explained.append({
            "num": idx,
            "seconds": sec,
            "title": title_snippet[:65],
            "image": item["image"],
            "explanation": explanation,
        })

    return explained


def build_notes_page(video_title: str, watch_url: str, notes_text: str, diagrams: list[dict]) -> str:
    safe_title = html_lib.escape(video_title or "YouTube Study Notes")
    safe_notes = html_lib.escape(notes_text)
    diag_blocks = []
    for d in diagrams:
        sec = int(d.get("seconds", 0))
        ts = fmt_ts(sec)
        heading = html_lib.escape(f"Diagram {d['num']} [{ts}] — {d['title']}")
        explanation = html_lib.escape(d["explanation"])
        jump_url = f"{watch_url}&t={sec}s"
        diag_blocks.append(
            f'<div class="card">'
            f'<div class="cap"><a href="{jump_url}" target="_blank" style="color:#a5b4fc;text-decoration:none;">{heading} ↗</a></div>'
            f'<img src="{d["image"]}" />'
            f'<div class="exp">{explanation}</div>'
            f'</div>'
        )
    diags_html = (
        f'<h2>Diagram-by-Diagram Breakdown ({len(diag_blocks)})</h2><div class="grid">{"".join(diag_blocks)}</div>'
        if diag_blocks
        else '<h2>Diagram-by-Diagram Breakdown</h2><p style="color:#a1a1aa;font-size:13px;">No clean diagram slides were detected in the recorded frames.</p>'
    )

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{safe_title} - Sidekick Notes</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f0f12; color: #f4f4f5; max-width: 880px; margin: 32px auto; padding: 0 20px; line-height: 1.6; }}
    .bar {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid #27272a; padding-bottom: 14px; margin-bottom: 20px; }}
    h1 {{ font-size: 20px; margin: 0; color: #a5b4fc; }}
    h2 {{ font-size: 17px; margin-top: 28px; color: #a5b4fc; }}
    button {{ background: #6366f1; color: white; border: none; border-radius: 8px; padding: 8px 14px; font-weight: 600; cursor: pointer; }}
    .notes {{ background: #18181b; border: 1px solid #27272a; border-radius: 12px; padding: 20px; white-space: pre-wrap; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 18px; margin-top: 12px; }}
    .card {{ background: #18181b; border: 1px solid #27272a; border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
    .cap {{ font-size: 14px; font-weight: 700; color: #c7d2fe; }}
    img {{ width: 100%; border-radius: 6px; border: 1px solid #27272a; }}
    .exp {{ font-size: 13px; color: #e4e4e7; background: #09090b; padding: 10px 12px; border-radius: 8px; border-left: 3px solid #6366f1; }}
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
      const notes = document.getElementById("txt").innerText;
      const exps = [...document.querySelectorAll(".card")].map(c => c.innerText).join("\\n\\n");
      navigator.clipboard.writeText(notes + "\\n\\n--- DIAGRAMS ---\\n\\n" + exps);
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

    explained_diagrams = filter_and_explain_diagrams(snapshots, entries)
    watch_url = urllib.parse.urlunparse(("https", "youtube.com", "/watch", "", f"v={vid_id}", ""))
    LATEST_HTML = build_notes_page(video_title, watch_url, notes_text, explained_diagrams)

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


print(f"Sidekick Diagram-by-Diagram Explainer running on port {PORT}...")
with socketserver.TCPServer(("", PORT), SidekickHandler) as httpd:
    httpd.serve_forever()
