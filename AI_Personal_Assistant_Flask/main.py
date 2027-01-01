import base64
from io import BytesIO
import os
import re

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader
import requests

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

load_dotenv()
API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_MODEL = (os.getenv("GROQ_MODEL") or "qwen/qwen3.8-27b").strip()
GROQ_VISION_MODEL = (os.getenv("GROQ_VISION_MODEL") or GROQ_MODEL).strip()
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

MAX_PDF_CHARS = 10000
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
STRUCTURAL_IGNORE_NUMBERS = {"0", "1", "2", "3", "4", "5", "6", "12", "48"}


def ask_groq(messages, temperature=0.7, max_tokens=512, model=None):
    if not API_KEY:
        raise ValueError("GROQ_API_KEY is missing in .env")

    res = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": model or GROQ_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=60,
    )
    if not res.ok:
        print("GROQ ERROR:", res.status_code, res.text)
        res.raise_for_status()
    return res.json()["choices"][0]["message"]["content"].strip()


def extract_pdf_text(file_storage) -> str:
    reader = PdfReader(BytesIO(file_storage.read()))
    pages = [
        f"[Page {i}]\n{txt}"
        for i, page in enumerate(reader.pages, start=1)
        if (txt := (page.extract_text() or "").strip())
    ]
    return "\n\n".join(pages)


def select_pdf_text(text: str, max_chars: int = MAX_PDF_CHARS) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    head_len = int(max_chars * 0.7)
    tail_len = max_chars - head_len
    combined = (
        text[:head_len].strip()
        + "\n\n[... Middle pages omitted due to length ...]\n\n"
        + text[-tail_len:].strip()
    )
    return combined, True


def extract_numeric_tokens(text: str) -> set[str]:
    normalized = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ".", text)
    normalized = re.sub(r"([A-Za-z]+)=(\d)", r"\1 = \2", normalized)
    return {tok.lstrip("+") for tok in re.findall(r"-?\d+(?:\.\d+)?%?", normalized)}


def find_unseen_numbers(source_text: str, summary_text: str) -> list[str]:
    allowed = extract_numeric_tokens(source_text)
    found = extract_numeric_tokens(summary_text)
    return sorted(
        tok
        for tok in (found - allowed)
        if tok not in STRUCTURAL_IGNORE_NUMBERS and not any(tok in a for a in allowed)
    )


def build_instruction_rule(instruction: str, strict_grounding: bool) -> str:
    if not instruction:
        return ""
    if strict_grounding:
        return (
            "Optional instruction (follow ONLY for focus/format; NEVER invent facts, "
            f"penalties, or numbers outside the source): {instruction}\n"
        )
    return (
        "Optional instruction (follow ONLY for focus/format; NEVER add outside facts): "
        f"{instruction}\n"
    )


@app.route("/")
def hello_world():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    question = (request.form.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400
    try:
        answer = ask_groq(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful personal assistant. "
                        "Give short, clear, and direct answers in 2-4 sentences unless asked for details. "
                        "Avoid unnecessary headings, emojis, and long bullet lists."
                    ),
                },
                {"role": "user", "content": question},
            ],
            temperature=0.4,
            max_tokens=250,
        )
        return jsonify({"response": answer}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/summarize", methods=["POST"])
def summarize():
    email_text = (request.form.get("email") or "").strip()
    instruction = (request.form.get("instruction") or "").strip()  # [CHANGED]
    if not email_text:
        return jsonify({"error": "Email text cannot be empty"}), 400
    try:
        instruction_rule = build_instruction_rule(instruction, strict_grounding=False)
        summary = ask_groq(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an accurate email assistant. "
                        "Summarize only what is in the email in 2-3 clear sentences unless "
                        "the instruction requests a specific format.\n"
                        f"{instruction_rule}"
                    ),
                },
                {"role": "user", "content": email_text},
            ],
            temperature=0.2,
            max_tokens=400,
        )
        return jsonify({"response": summary}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/summarize-pdf", methods=["POST"])
def summarize_pdf():
    pdf_file = request.files.get("file")
    instruction = (request.form.get("instruction") or "").strip()  # [CHANGED]
    if not pdf_file or not pdf_file.filename:
        return jsonify({"error": "PDF file is required"}), 400
    if not pdf_file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only .pdf files are supported"}), 400

    try:
        text = extract_pdf_text(pdf_file)
        if not text:
            return jsonify({
                "error": "Could not extract text from the PDF. If it is a scanned image, use /summarize-image or OCR."
            }), 400

        content, truncated = select_pdf_text(text, MAX_PDF_CHARS)
        allowed_hint = ", ".join(sorted(extract_numeric_tokens(content))[:30]) or "none"
        instruction_rule = build_instruction_rule(instruction, strict_grounding=True)

        summary = ask_groq(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict, evidence-bound document summarizer. "
                        "Use ONLY facts explicitly present in the PDF text. Never invent numbers, "
                        "penalties, or outside claims. Keep [Page X] tags.\n"
                        f"{instruction_rule}"
                        f"Sample numeric tokens in text: {allowed_hint}\n"
                        "Format:\n"
                        "Overview:\n"
                        "Key Points:\n"
                        "Unclear / Missing in Text:\n"
                        "Study / Verification Notes:"
                    ),
                },
                {"role": "user", "content": f"Summarize this PDF accurately:\n\n{content}"},
            ],
            temperature=0.0,
            max_tokens=700,
        )

        unseen_nums = find_unseen_numbers(content, summary)
        notes = []
        if truncated:
            notes.append("Sampled from the beginning and end due to length.")
        if unseen_nums:
            notes.append("Unverified numbers: " + ", ".join(unseen_nums[:6]))
        if notes:
            summary += "\n\nNote: " + " | ".join(notes)

        return jsonify({
            "response": summary,
            "truncated": truncated,
            "unseen_numbers": unseen_nums,
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/summarize-image", methods=["POST"])
def summarize_image():
    img_file = request.files.get("file")
    if not img_file or not img_file.filename:
        return jsonify({"error": "Image file is required"}), 400

    mime_type = (img_file.mimetype or "").lower()
    if mime_type not in ALLOWED_IMAGE_TYPES:
        return jsonify({"error": "Only PNG, JPG, or WEBP images are supported"}), 400

    try:
        b64 = base64.b64encode(img_file.read()).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64}"
        instruction = (
            request.form.get("instruction")
            or "Summarize what is clearly visible in this image. Do not guess illegible text."
        ).strip()

        summary = ask_groq(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=600,
            model=GROQ_VISION_MODEL,
        )
        return jsonify({"response": summary}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)

