import base64
import html as html_lib
import http.server
import json
import os
import re
import socketserver
import subprocess
import tempfile
import traceback
import urllib.parse
import urllib.request
import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from youtube_transcript_api import YouTubeTranscriptApi

PORT = 8765
NOTES_ROOT = os.path.expanduser("~/Documents/Sidekick Notes")
os.makedirs(NOTES_ROOT, exist_ok=True)

LATEST_HTML = "<h2>No notes extracted yet—click the purple dot on YouTube or any article first!</h2>"
CURRENT_VIDEO = {"title": "", "transcript": "", "notes": "", "notes_html": "", "diagrams": []}
VIDEO_CHAT_HISTORY = []
SAVE_DRAFT = None

print("Loading local Llama 3.2 model onto Mac GPU...")
MODEL_PATH = hf_hub_download(
    repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
    filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf",
)
llm = Llama(model_path=MODEL_PATH, n_ctx=8192, n_gpu_layers=-1, verbose=False)

def sanitize_name(name: str, fallback: str) -> str:
    clean = re.sub(r'[\\/*?:"<>|]', "", name).strip(" .")
    return clean[:80] if clean else fallback

def parse_user_intent(user_text: str) -> dict:
    """Uses Llama 3.2 to classify ANY phrasing into 'save' vs 'chat' and extract folder/file/content."""
    try:
        out = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an intent and parameter extractor for a study notes app.\n"
                        "Decide if the user wants to SAVE/CREATE/STORE a file or folder (intent = \"save\") OR ask a normal question/chat (intent = \"chat\").\n"
                        "If intent is \"save\", extract:\n"
                        "- \"folder\": exact folder name if mentioned, else null\n"
                        "- \"file\": exact file name if mentioned, else null\n"
                        "- \"content\": what they want inside the file if mentioned (e.g., \"all notes and diagrams\", \"only key points\", \"just diagrams\", or custom text), else null\n"
                        "Reply with ONLY valid JSON.\n"
                        "Examples:\n"
                        "1. 'first make a folder called test, in the folder add a file called \"ai in two minutes\", it should have all the notes and diagrams in this tab' -> "
                        "{\"intent\": \"save\", \"folder\": \"test\", \"file\": \"ai in two minutes\", \"content\": \"all notes and diagrams\"}\n"
                        "2. 'put this whole tab into a doc named Circuits inside Physics' -> "
                        "{\"intent\": \"save\", \"folder\": \"Physics\", \"file\": \"Circuits\", \"content\": \"whole tab\"}\n"
                        "3. 'save this for me' -> {\"intent\": \"save\", \"folder\": null, \"file\": null, \"content\": null}\n"
                        "4. 'why does parallel resistance decrease?' -> {\"intent\": \"chat\", \"folder\": null, \"file\": null, \"content\": null}"
                    ),
                },
                {"role": "user", "content": user_text},
            ],
            temperature=0.0,
            max_tokens=110,
        )
        raw = out["choices"][0]["message"]["content"].strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            if data.get("intent") in ("save", "chat"):
                return data
    except Exception:
        pass
    return {"intent": "chat", "folder": None, "file": None, "content": None}

def extract_clean_label(user_sentence: str, label_type: str) -> str:
    """Extracts just the clean folder or file name when answering a follow-up question."""
    try:
        out = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Extract ONLY the exact {label_type} name from the user's reply. "
                        "Strip out conversational words like 'call it', 'make a folder named', 'put it in'. "
                        "Reply with ONLY the clean name and nothing else."
                    ),
                },
                {"role": "user", "content": user_sentence},
            ],
            temperature=0.0,
            max_tokens=20,
        )
        cleaned = out["choices"][0]["message"]["content"].strip(" .\"'")
        return cleaned if cleaned else user_sentence.strip(" .\"'")
    except Exception:
        return user_sentence.strip(" .\"'")

def resolve_contents(content_instruction: str) -> tuple[str, str]:
    """Interprets any phrasing for what goes inside the file (whole tab, only notes, only diagrams, or custom text)."""
    low = content_instruction.strip().lower()
    notes_html = CURRENT_VIDEO.get("notes_html", "")

    diag_parts = []
    for d in CURRENT_VIDEO.get("diagrams", []):
        sec = int(d.get("seconds", 0))
        prefix = f"[{fmt_ts(sec)}] " if sec > 0 else ""
        diag_parts.append(
            f'<div class="card">'
            f'<h3>Diagram {d["num"]} {prefix}— {html_lib.escape(d["title"])}</h3>'
            f'<img src="{d["image"]}" />'
            f'<div class="exp">{html_lib.escape(d["explanation"])}</div>'
            f'</div>'
        )
    diags_html = f'<div class="grid">{"".join(diag_parts)}</div>' if diag_parts else "<p>No diagrams captured.</p>"

    wants_notes = any(
        w in low for w in ("note", "everything", "whole", "all", "tab", "summary", "key point", "extracted", "this")
    )
    wants_only_diagrams = ("diagram" in low) and not any(
        w in low for w in ("note", "everything", "whole", "all", "tab", "key point")
    )

    if wants_only_diagrams:
        return f"<h2>Diagrams &amp; Explanations</h2>{diags_html}", ".html"
    if "only" in low and "diagram" not in low and wants_notes:
        return f'<div class="notes">{notes_html}</div>', ".html"
    if wants_notes:
        body = f'<div class="notes">{notes_html}</div><h2>Diagrams &amp; Explanations</h2>{diags_html}'
        return body, ".html"

    escaped = html_lib.escape(content_instruction.strip()).replace("\n", "<br/>")
    return f"<p>{escaped}</p>", ".html"

def save_custom_file(folder_name: str, file_name: str, content_instruction: str) -> str:
    folder_clean = (folder_name or "").strip(" .!\"'")
    if folder_clean and folder_clean.lower() not in ("root", "main", "none", "default"):
        safe_folder = sanitize_name(folder_clean, "General")
        target_dir = os.path.join(NOTES_ROOT, safe_folder)
        folder_label = f"Documents/Sidekick Notes/{safe_folder}"
    else:
        target_dir = NOTES_ROOT
        folder_label = "Documents/Sidekick Notes"

    os.makedirs(target_dir, exist_ok=True)

    body_html, default_ext = resolve_contents(content_instruction)
    safe_file = sanitize_name(file_name, "Notes")
    if not re.search(r"\.(html|md|txt)$", safe_file, flags=re.IGNORECASE):
        safe_file += default_ext

    full_path = os.path.join(target_dir, safe_file)
    title_label = re.sub(r"\.(html|md|txt)$", "", safe_file, flags=re.IGNORECASE)

    if safe_file.lower().endswith((".txt", ".md")):
        plain = re.sub(r"<[^>]+>", "", body_html)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(f"# {title_label}\n\n{plain}")
    else:
        doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8" /><title>{html_lib.escape(title_label)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #141416; color: #f4f4f5; max-width: 860px; margin: 32px auto; padding: 0 20px; line-height: 1.65; }}
  h1 {{ font-size: 22px; border-bottom: 1px solid #27272a; padding-bottom: 12px; }}
  h2 {{ font-size: 18px; margin-top: 28px; color: #d97757; }}
  h3 {{ font-size: 16px; color: #a5b4fc; margin: 18px 0 8px 0; border-bottom: 1px solid #2c2c30; padding-bottom: 4px; }}
  .notes {{ background: #1c1c1f; border: 1px solid #2c2c30; border-radius: 14px; padding: 22px 26px; font-size: 14.5px; }}
  ul {{ margin: 6px 0 14px 0; padding-left: 20px; }}
  li {{ margin-bottom: 7px; color: #e4e4e7; }}
  p {{ margin: 8px 0; color: #d4d4d8; }}
  strong {{ color: #ffffff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; margin-top: 12px; }}
  .card {{ background: #1c1c1f; border: 1px solid #2c2c30; border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
  img {{ width: 100%; border-radius: 8px; border: 1px solid #2c2c30; }}
  .exp {{ font-size: 13px; color: #d4d4d8; background: #141416; padding: 10px 12px; border-radius: 8px; border-left: 3px solid #d97757; }}
</style></head><body><h1>{html_lib.escape(title_label)}</h1>{body_html}</body></html>"""
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(doc)

    return f"Created '{safe_file}' inside {folder_label} with all your requested contents!"

def extract_youtube_id(url: str):
    """Only extracts a video ID if the URL actually belongs to youtube.com or youtu.be."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()
    if "youtube.com" not in host and "youtu.be" not in host:
        return None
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

        esc = html_lib.escape(s)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)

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
                        "You explain a single diagram or visual from a video or article.\n"
                        "Output in this exact format:\n"
                        "TITLE: <3 to 5 word title for this diagram>\n"
                        "EXPLANATION: <2 to 3 clear, accurate sentences explaining what the diagram shows using both the slide/caption text and surrounding context>"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Reference: [{ts}]\nSlide/Image Text: {slide_text or '(Visual diagram)'}\nSurrounding Context: {spoken_context}",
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
        return f"Visual Concept #{idx}", spoken_context[:240]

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
            center_zone = frame[int(h * 0.1) :, int(w * 0.25) : int(w * 0.75)]

            left_skin = skin_ratio_of(left_half)
            right_skin = skin_ratio_of(right_half)
            center_skin = skin_ratio_of(center_zone)
            total_skin = (left_skin + right_skin) / 2.0

            if left_skin > 0.028 and right_skin < 0.012:
                frame = right_half
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            elif right_skin > 0.028 and left_skin < 0.012:
                frame = left_half
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            elif center_skin > 0.022 or total_skin > 0.026:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            norm_gray = cv2.resize(gray, (320, 180))

            if any(np.mean(cv2.absdiff(norm_gray, prev)) < 20.0 for prev in kept_grays):
                continue

            edges = cv2.Canny(gray, 80, 180)
            edge_density = float(np.mean(edges > 0))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            if edge_density < 0.018 or edge_density > 0.26 or sharpness < 100:
                continue

            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            bg_uniformity = float(np.max(hist) / gray.size)
            total_score = (edge_density * 110.0) + (bg_uniformity * 25.0)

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

def explain_article_images(image_urls: list[str], article_text: str) -> list[dict]:
    """Downloads key diagrams/figures from an article page and explains each one."""
    explained = []
    idx = 1
    seen = set()
    for url in image_urls[:12]:
        if not url or url in seen or not url.startswith("http"):
            continue
        seen.add(url)
        if any(ext in url.lower() for ext in (".svg", ".gif", "logo", "avatar", "icon", "badge", "button")):
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as res:
                raw = res.read()
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            if w < 220 or h < 140:
                continue

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            data_url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
            slide_text = ocr_frame(frame)
            title, exp = explain_single_diagram(slide_text, article_text[:1800], f"Fig {idx}", idx)
            explained.append({
                "num": idx,
                "seconds": 0,
                "title": title,
                "image": data_url,
                "explanation": exp,
            })
            idx += 1
            if idx > 4:
                break
        except Exception:
            continue
    return explained

def answer_video_question(question: str) -> str:
    global VIDEO_CHAT_HISTORY, SAVE_DRAFT
    q_clean = question.strip()
    low = q_clean.lower()

    if low == "__reset__":
        VIDEO_CHAT_HISTORY = []
        SAVE_DRAFT = None
        return "Started a new chat!"

    if low in ("cancel", "nevermind", "stop", "abort") and SAVE_DRAFT:
        SAVE_DRAFT = None
        return "Cancelled file creation."

    if SAVE_DRAFT:
        step = SAVE_DRAFT["step"]
        if step == "folder":
            SAVE_DRAFT["folder"] = extract_clean_label(q_clean, "folder")
            if not SAVE_DRAFT["file"]:
                SAVE_DRAFT["step"] = "file"
                return f"Got it—I'll create/use the folder '{SAVE_DRAFT['folder']}'. What should the file name be?"
            if not SAVE_DRAFT["content"]:
                SAVE_DRAFT["step"] = "content"
                return f"Got it (folder: '{SAVE_DRAFT['folder']}'). What contents should I put inside the file?"
            draft = SAVE_DRAFT
            SAVE_DRAFT = None
            return save_custom_file(draft["folder"], draft["file"], draft["content"])

        if step == "file":
            SAVE_DRAFT["file"] = extract_clean_label(q_clean, "file")
            if not SAVE_DRAFT["content"]:
                SAVE_DRAFT["step"] = "content"
                return f"Got it (file: '{SAVE_DRAFT['file']}'). What contents should I put inside the file?"
            draft = SAVE_DRAFT
            SAVE_DRAFT = None
            return save_custom_file(draft["folder"] or "", draft["file"], draft["content"])

        if step == "content":
            draft = SAVE_DRAFT
            SAVE_DRAFT = None
            return save_custom_file(draft["folder"] or "", draft["file"] or "Notes", q_clean)

    parsed = parse_user_intent(q_clean)
    if parsed.get("intent") == "save":
        folder = (parsed.get("folder") or "").strip(" .\"'") or None
        file_name = (parsed.get("file") or "").strip(" .\"'") or None
        content = (parsed.get("content") or "").strip() or None

        if folder and file_name and content:
            return save_custom_file(folder, file_name, content)

        if not folder:
            SAVE_DRAFT = {"folder": None, "file": file_name, "content": content, "step": "folder"}
            return "Which folder should I make (or use) for it?"
        if not file_name:
            SAVE_DRAFT = {"folder": folder, "file": None, "content": content, "step": "file"}
            return f"Got it—I'll create/use the folder '{folder}'. What should the file name be?"
        SAVE_DRAFT = {"folder": folder, "file": file_name, "content": None, "step": "content"}
        return f"Got it (folder: '{folder}', file: '{file_name}'). What contents should I put inside the file?"

    system_prompt = (
        f"You are Sidekick, a smart study tutor helping the user understand: \"{CURRENT_VIDEO['title']}\".\n"
        "HOW TO ANSWER:\n"
        "1. Combine information from the extracted notes & source content below WITH your own general knowledge (physics, math, coding, science, history) to give complete, accurate answers.\n"
        "2. Expand with clear intuition and concrete examples when helpful.\n"
        "3. Keep explanations structured and easy to follow.\n\n"
        f"--- EXTRACTED STUDY NOTES ---\n{CURRENT_VIDEO['notes'][:3500]}\n\n"
        f"--- FULL SOURCE CONTENT ---\n{CURRENT_VIDEO['transcript'][:6500]}"
    )

    VIDEO_CHAT_HISTORY.append({"role": "user", "content": q_clean})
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

def build_notes_page(page_title: str, source_url: str, notes_html_body: str, diagrams: list[dict]) -> str:
    safe_title = html_lib.escape(page_title or "Sidekick Study Notes")
    diag_blocks = []
    for d in diagrams:
        sec = int(d.get("seconds", 0))
        if sec > 0:
            ts = fmt_ts(sec)
            heading = html_lib.escape(f"Diagram {d['num']} [{ts}] — {d['title']}")
            jump_url = f"{source_url}&t={sec}s"
            cap_html = f'<a href="{jump_url}" target="_blank" style="color:#a5b4fc;text-decoration:none;">{heading} ↗</a>'
        else:
            heading = html_lib.escape(f"Diagram {d['num']} — {d['title']}")
            cap_html = f'<span style="color:#a5b4fc;">{heading}</span>'
        explanation = html_lib.escape(d["explanation"])
        diag_blocks.append(
            f'<div class="card">'
            f'<div class="cap">{cap_html}</div>'
            f'<img src="{d["image"]}" />'
            f'<div class="exp">{explanation}</div>'
            f'</div>'
        )
    diags_html = (
        f'<h2>Diagram-by-Diagram Breakdown ({len(diag_blocks)})</h2><div class="grid">{"".join(diag_blocks)}</div>'
        if diag_blocks
        else '<h2>Diagram-by-Diagram Breakdown</h2><p style="color:#a1a1aa;font-size:13px;">No clean diagram images were detected on this page.</p>'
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
      <input id="q" placeholder="Ask about this topic, or tell me to save/organize notes into a file..." />
      <button class="new-chat" id="reset">New Chat ⌄</button>
      <button class="send-btn" id="send">↑</button>
    </div>
    <div class="chips">
      <button class="chip" data-p="Make a file">Make a file</button>
      <button class="chip" data-p="Quiz me with 3 practice questions based on these notes">Quiz me</button>
      <button class="chip" data-p="Explain the hardest formula or concept from these notes simply">Explain simply</button>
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
      aDiv.textContent = "Working...";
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

def process_content(page_url: str, page_title: str, snapshots: list[dict], article_text: str = "", article_imgs: list[str] = None):
    global LATEST_HTML, CURRENT_VIDEO, VIDEO_CHAT_HISTORY, SAVE_DRAFT
    vid_id = extract_youtube_id(page_url)
    is_youtube = bool(vid_id)
    print(f"Processing {'YouTube video' if is_youtube else 'Article'}: {page_title}...")

    try:
        if is_youtube:
            entries = get_transcript_entries(vid_id)
            if not entries:
                LATEST_HTML = "<h2>No captions/subtitles were available on this YouTube video.</h2>"
                subprocess.Popen(["open", "-g", "-a", "Google Chrome", f"http://localhost:{PORT}/view"])
                return
            clean_text = " ".join(e.text.replace("\n", " ").strip() for e in entries)[:14000]
            explained_diagrams = filter_and_explain_diagrams(snapshots, entries)
            source_url = f"https://youtube.com{vid_id}"
        else:
            clean_text = re.sub(r"\s+", " ", article_text or "").strip()[:14000]
            if len(clean_text) < 120:
                LATEST_HTML = "<h2>Could not extract enough readable text from this webpage.</h2>"
                subprocess.Popen(["open", "-g", "-a", "Google Chrome", f"http://localhost:{PORT}/view"])
                return
            explained_diagrams = explain_article_images(article_imgs or [], clean_text)
            source_url = page_url

        sys_prompt = (
            "You are an exhaustive study note extractor. Your job is NOT to write a brief summary—you must extract ALL key points, definitions, rules, formulas, steps, and important facts from the content.\n"
            "STRICT RULES:\n"
            "- Capture every important concept taught; do not leave out key details.\n"
            "- Do not quote verbatim, do not include timestamps, and skip navigation menus, intros, ads, or sponsor plugs.\n"
            "- Organize by clear topic headings (### Topic Heading) and thorough bullet points (- **Key Concept:** detailed explanation)."
        )
        out = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Title: {page_title}\n\nContent:\n{clean_text}"},
            ],
            temperature=0.2,
            max_tokens=1150,
        )
        raw_notes = out["choices"][0]["message"]["content"].strip()
        notes_html_body = format_notes_html(raw_notes)

        CURRENT_VIDEO = {
            "title": page_title,
            "transcript": clean_text,
            "notes": raw_notes,
            "notes_html": notes_html_body,
            "diagrams": explained_diagrams,
        }
        VIDEO_CHAT_HISTORY = []
        SAVE_DRAFT = None

        LATEST_HTML = build_notes_page(page_title, source_url, notes_html_body, explained_diagrams)
        print(f"Done! Opening http://localhost:{PORT}/view in background tab...")
        subprocess.Popen(["open", "-g", "-a", "Google Chrome", f"http://localhost:{PORT}/view"])
    except Exception:
        traceback.print_exc()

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
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b"ok")
            process_content(
                body.get("url", ""),
                body.get("title", "Study Notes"),
                body.get("snapshots", []),
                body.get("text", ""),
                body.get("images", []),
            )

        elif self.path == "/chat":
            reply = answer_video_question(body.get("question", ""))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"reply": reply}).encode("utf-8"))

    def log_message(self, format, *args):
        pass

print(f"Sidekick Universal (YouTube + Articles + Diagrams + Folder Saver) running on port {PORT}...")
with socketserver.TCPServer(("", PORT), SidekickHandler) as httpd:
    httpd.serve_forever()

