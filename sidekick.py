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
CURRENT_VIDEO = {"title": "", "transcript": "", "notes": ""}
VIDEO_CHAT_HISTORY = []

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


def format_notes_html(raw_md: str) -> str:
    """Converts markdown headings, bold text, and bullets into clean, readable HTML."""
    lines = raw_md.splitlines()
    html_parts = []
    in_list = False

    for line in lines:
        s = line.strip()
        if not s:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            continue

        # Escape HTML first, then apply clean bold formatting
        esc = html_lib.escape(s)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)

        # Heading lines (### Title or **Standalone Title**)
        if s.startswith("#") or (s.startswith("**") and s.endswith("**") and len(s) < 80):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            clean_h = re.sub(r"^#+\s*", "", esc).replace("<strong>", "").replace("</strong>", "")
            html_parts.append(f"<h3>{clean_h}</h3>")
        elif s.startswith(("- ", "* ", "• ")):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            item = re.sub(r"^[-*•]\s+", "", esc)
            html_parts.append(f"<li>{item}</li>")
        else:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<p>{esc}</p>")

    if in_list:
        html_parts.append("</ul>")
    return "\n".join(html_parts)


def ocr_frame(bgr_img) -> str:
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
        return subprocess.check_output(["swift", "-e", swift_code], text=True, timeout=8).strip()
    except Exception:
        return ""
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)


def explain_single_diagram(slide_text: str, spoken_context: str, ts: str, idx: int) -> tuple[str, str]:
    try:
        out = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You explain a single diagram from an educational video.\n"
                        "Output in this exact format:\n"
                        "TITLE: <3 to 5 word title for this diagram>\n"
                        "EXPLANATION: <2 to 3 clear, accurate sentences explaining what the diagram shows using both the slide text and speaker context>"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Timestamp: [{ts}]\nSlide Text: {slide_text or '(Visual diagram)'}\nSpoken Context: {spoken_context}",
                },
            ],
            temperature=0.2,
            max_tokens=160,
        )
        raw = out["choices"][0]["message"]["content"].strip()
        title_m = re.search(r"TITLE:\s*(.+)", raw)
        exp_m = re.search(r"EXPLANATION:\s*(.+)", raw, flags=re.DOTALL)
        title = title_m.group(1).strip() if title_m else f"Visual Concept #{idx}"
        exp = exp_m.group(1).strip() if exp_m else raw
        return title[:60], exp
    except Exception:
        return f"Visual Concept #{idx}", spoken_context


def skin_ratio_of(bgr_img) -> float:
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 22, 55], dtype=np.uint8)
    upper_skin = np.array([24, 185, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    return float(np.mean(mask > 0))


def filter_and_explain_diagrams(snapshots: list[dict], transcript_entries) -> list[dict]:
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
        title, explanation = explain_single_diagram(slide_text, spoken, ts, idx)
        explained.append({
            "num": idx,
            "seconds": sec,
            "title": title,
            "image": item["image"],
            "explanation": explanation,
        })

    return explained


def answer_video_question(question: str) -> str:
    global VIDEO_CHAT_HISTORY
    if question.strip().lower() == "__reset__":
        VIDEO_CHAT_HISTORY = []
        return "Started a new chat about this video!"

    system_prompt = (
        f"You are Sidekick, a smart study tutor helping the user understand the YouTube video: \"{CURRENT_VIDEO['title']}\".\n"
        "HOW TO ANSWER:\n"
        "1. Combine information from the video transcript & notes below WITH your own general knowledge (physics, math, coding, science, history) to give complete, accurate answers.\n"
        "2. Expand with clear intuition and concrete examples when helpful.\n"
        "3. Keep explanations structured and easy to follow.\n\n"
        f"--- STUDY NOTES ---\n{CURRENT_VIDEO['notes'][:3500]}\n\n"
        f"--- VIDEO CONTENT ---\n{CURRENT_VIDEO['transcript'][:6500]}"
    )

    VIDEO_CHAT_HISTORY.append({"role": "user", "content": question})
    VIDEO_CHAT_HISTORY = VIDEO_CHAT_HISTORY[-8:]

    try:
        out = llm.create_chat_completion(
            messages=[{"role": "system", "content": system_prompt}] + VIDEO_CHAT_HISTORY,
            temperature=0.3,
            max_tokens=420,
        )
        reply = out["choices"][0]["message"]["content"].strip()
        VIDEO_CHAT_HISTORY.append({"role": "assistant", "content": reply})
        return reply
    except Exception as e:
        print("Chat error:", e)
        return "Sorry, I hit a snag answering that—try asking again."


def build_notes_page(video_title: str, watch_url: str, notes_html_body: str, diagrams: list[dict]) -> str:
    safe_title = html_lib.escape(video_title or "YouTube Study Notes")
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
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #141416; color: #f4f4f5; max-width: 880px; margin: 32px auto 190px auto; padding: 0 20px; line-height: 1.65; }}
    .bar {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid #27272a; padding-bottom: 14px; margin-bottom: 20px; }}
    h1 {{ font-size: 20px; margin: 0; color: #f4f4f5; }}
    h2 {{ font-size: 18px; margin-top: 30px; color: #d97757; }}
    .copy-btn {{ background: #27272a; color: #e4e4e7; border: 1px solid #3f3f46; border-radius: 8px; padding: 8px 14px; font-weight: 600; cursor: pointer; }}
    .notes {{ background: #1c1c1f; border: 1px solid #2c2c30; border-radius: 14px; padding: 22px 26px; font-size: 14.5px; }}
    .notes h3 {{ font-size: 16px; color: #a5b4fc; margin: 20px 0 8px 0; border-bottom: 1px solid #2c2c30; padding-bottom: 4px; }}
    .notes h3:first-child {{ margin-top: 0; }}
    .notes ul {{ margin: 6px 0 14px 0; padding-left: 20px; }}
    .notes li {{ margin-bottom: 7px; color: #e4e4e7; }}
    .notes p {{ margin: 8px 0; color: #d4d4d8; }}
    .notes strong {{ color: #ffffff; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 18px; margin-top: 12px; }}
    .card {{ background: #1c1c1f; border: 1px solid #2c2c30; border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
    .cap {{ font-size: 14px; font-weight: 700; color: #f4f4f5; }}
    img {{ width: 100%; border-radius: 8px; border: 1px solid #2c2c30; }}
    .exp {{ font-size: 13px; color: #d4d4d8; background: #141416; padding: 10px 12px; border-radius: 8px; border-left: 3px solid #d97757; }}

    /* Floating Prompt Dock at Bottom */
    .dock-wrap {{
      position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%);
      width: min(840px, calc(100% - 32px)); z-index: 999;
      background: #1f1f23; border: 1px solid #34343a; border-radius: 16px;
      box-shadow: 0 12px 36px rgba(0,0,0,0.55); padding: 12px 14px;
    }}
    #chat-thread {{
      max-height: 240px; overflow-y: auto; display: none; flex-direction: column;
      gap: 10px; margin-bottom: 10px; padding-bottom: 10px; border-bottom: 1px solid #2c2c30;
    }}
    .msg-u {{ align-self: flex-end; background: #2c2c32; color: #f4f4f5; padding: 8px 12px; border-radius: 12px; font-size: 13px; max-width: 80%; }}
    .msg-a {{ align-self: flex-start; background: #161619; color: #e4e4e7; padding: 10px 13px; border-radius: 12px; font-size: 13px; max-width: 92%; white-space: pre-wrap; border-left: 3px solid #d97757; }}
    .input-row {{ display: flex; align-items: center; gap: 10px; }}
    .spark {{ color: #d97757; font-size: 20px; font-weight: bold; user-select: none; }}
    #q {{
      flex: 1; background: transparent; border: none; outline: none; color: #f4f4f5;
      font-size: 15px; font-family: inherit;
    }}
    .new-chat {{
      background: transparent; border: none; color: #a1a1aa; font-size: 13px;
      cursor: pointer; padding: 6px 8px; border-radius: 8px;
    }}
    .new-chat:hover {{ background: #2c2c30; color: #f4f4f5; }}
    .send-btn {{
      background: #d97757; color: #fff; border: none; border-radius: 10px;
      width: 34px; height: 34px; font-size: 16px; font-weight: bold; cursor: pointer;
      display: flex; align-items: center; justify-content: center;
    }}
    .send-btn:hover {{ background: #e08668; }}
    .chips {{ display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; }}
    .chip {{
      background: #27272b; color: #d4d4d8; border: 1px solid #38383f; border-radius: 8px;
      padding: 4px 10px; font-size: 12px; cursor: pointer;
    }}
    .chip:hover {{ border-color: #d97757; color: #fff; }}
  </style>
</head>
<body>
  <div class="bar">
    <h1>{safe_title}</h1>
    <button class="copy-btn" id="cp">Copy All Notes</button>
  </div>
  <div class="notes" id="txt">{notes_html_body}</div>
  {diags_html}

  <div class="dock-wrap">
    <div id="chat-thread"></div>
    <div class="input-row">
      <span class="spark">✳</span>
      <input id="q" placeholder="Ask anything about this video or topic..." />
      <button class="new-chat" id="reset">New Chat ⌄</button>
      <button class="send-btn" id="send">↑</button>
    </div>
    <div class="chips">
      <button class="chip" data-p="Quiz me with 3 practice questions based on this video">Quiz me on this video</button>
      <button class="chip" data-p="Give me a real-world example of the main concept in this video">Real-world example</button>
      <button class="chip" data-p="Explain the hardest formula or diagram from this video simply">Explain simply</button>
    </div>
  </div>

  <script>
    document.getElementById("cp").onclick = () => {{
      const notes = document.getElementById("txt").innerText;
      const exps = [...document.querySelectorAll(".card")].map(c => c.innerText).join("\\n\\n");
      navigator.clipboard.writeText(notes + "\\n\\n--- DIAGRAMS ---\\n\\n" + exps);
      document.getElementById("cp").textContent = "Copied!";
      setTimeout(() => document.getElementById("cp").textContent = "Copy All Notes", 1500);
    }};

    const thread = document.getElementById("chat-thread");
    const input = document.getElementById("q");

    async function askVideo(customText) {{
      const text = (customText || input.value).trim();
      if (!text) return;
      input.value = "";
      thread.style.display = "flex";

      const uDiv = document.createElement("div");
      uDiv.className = "msg-u";
      uDiv.textContent = text;
      thread.appendChild(uDiv);

      const aDiv = document.createElement("div");
      aDiv.className = "msg-a";
      aDiv.textContent = "Thinking...";
      thread.appendChild(aDiv);
      thread.scrollTop = thread.scrollHeight;

      try {{
        const res = await fetch("/chat", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ question: text }})
        }});
        const data = await res.json();
        aDiv.textContent = data.reply;
      }} catch (err) {{
        aDiv.textContent = "Error talking to Sidekick server.";
      }}
      thread.scrollTop = thread.scrollHeight;
    }}

    document.getElementById("send").onclick = () => askVideo();
    input.onkeydown = (e) => {{ if (e.key === "Enter") askVideo(); }};
    document.querySelectorAll(".chip").forEach(btn => {{
      btn.onclick = () => askVideo(btn.dataset.p);
    }});
    document.getElementById("reset").onclick = async () => {{
      thread.innerHTML = "";
      thread.style.display = "none";
      await fetch("/chat", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ question: "__reset__" }})
      }});
    }};
  </script>
</body>
</html>"""


def process_video(video_url: str, video_title: str, snapshots: list[dict]):
    global LATEST_HTML, CURRENT_VIDEO, VIDEO_CHAT_HISTORY
    vid_id = extract_youtube_id(video_url)
    if not vid_id:
        return False

    entries = get_transcript_entries(vid_id)
    if not entries:
        return False

    # Join transcript into clean flowing text WITHOUT [00:XX] timestamps so Llama synthesizes real notes
    clean_transcript = " ".join(e.text.replace("\n", " ").strip() for e in entries)[:14000]

    sys_prompt = (
        "You are an expert student note-taker. Rewrite the spoken lecture below into clean, synthesized study notes.\n"
        "STRICT RULES:\n"
        "- NEVER quote the transcript word-for-word, NEVER include timestamps, and NEVER include video intros, greetings, sponsor mentions, or 'comment below' prompts.\n"
        "- Synthesize the core ideas in your own clear, concise words.\n"
        "- Organize using section headings (### Section Title) and concise bullet points (- **Key Term:** clear explanation).\n"
        "- Highlight all formulas, rules, and worked numerical examples clearly."
    )
    out = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Video Topic: {video_title}\n\nSpoken Content:\n{clean_transcript}"},
        ],
        temperature=0.25,
        max_tokens=950,
    )
    raw_notes = out["choices"][0]["message"]["content"].strip()
    notes_html_body = format_notes_html(raw_notes)

    CURRENT_VIDEO = {"title": video_title, "transcript": clean_transcript, "notes": raw_notes}
    VIDEO_CHAT_HISTORY = []

    explained_diagrams = filter_and_explain_diagrams(snapshots, entries)
    watch_url = urllib.parse.urlunparse(("https", "youtube.com", "/watch", "", f"v={vid_id}", ""))
    LATEST_HTML = build_notes_page(video_title, watch_url, notes_html_body, explained_diagrams)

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
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/trigger":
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

        elif self.path == "/chat":
            reply = answer_video_question(body.get("question", ""))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"reply": reply}).encode("utf-8"))

    def log_message(self, format, *args):
        pass


print(f"Sidekick Synthesized Notes + Diagrams + Interactive Chat running on port {PORT}...")
with socketserver.TCPServer(("", PORT), SidekickHandler) as httpd:
    httpd.serve_forever()
