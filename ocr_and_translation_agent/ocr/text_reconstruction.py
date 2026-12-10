import json
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

INPUT_FILE = PROJECT_ROOT / "ocr_results.json"
OUTPUT_TXT = PROJECT_ROOT / "final_text.txt"
OUTPUT_JSON = PROJECT_ROOT / "final_text_report.json"

MODEL = os.getenv("FORMAT_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = """You are a text-layout editor for OCR output.

You receive text fragments (crops) extracted from one document, in reading order.
Your job is ONLY to assemble them into clean, professional, well-structured text.

STRICT RULES:
1. Do NOT add, remove, translate, paraphrase, correct, or replace any word or number.
   Even if a word looks like an OCR mistake, keep it exactly as given.
2. You MAY: join fragments that belong to the same sentence, fix spacing,
   fix punctuation placement, split text into paragraphs/lines, and format
   obvious headings, lists, or label/value pairs.
3. Keep Arabic text in Arabic and English text in English. Do not mix scripts
   inside a word. Keep numbers exactly as written.
4. Fragments marked [REVIEW] had low OCR confidence. Keep them in place and
   keep the [REVIEW] marker attached to them so a human can check them.
5. Output ONLY the final formatted text. No explanations, no notes."""


def natural_key(name):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def load_fragments():
    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    data.sort(key=lambda item: natural_key(item["image"]))

    fragments = []
    for item in data:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        if item.get("needs_review"):
            text = f"[REVIEW] {text}"
        fragments.append(text)
    return fragments


def tokens(text):
    text = text.replace("[REVIEW]", " ")
    return re.findall(r"[\w\u0600-\u06FF]+", text.lower())


def verify(original_fragments, formatted):
    original = Counter(tokens(" ".join(original_fragments)))
    result = Counter(tokens(formatted))
    return {
        "missing_words": dict(original - result),
        "added_words": dict(result - original),
        "content_preserved": original == result,
    }


def format_with_llm(fragments):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found. Check your .env file.")

    client = Groq(api_key=api_key)

    numbered = "\n".join(f"<{i}> {t}" for i, t in enumerate(fragments, 1))
    user_message = (
        "Fragments in reading order:\n\n"
        f"{numbered}\n\n"
        "Assemble them into one clean formatted text. "
        "Remove the <number> tags from the output."
    )

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=4000,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content.strip()


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Run the OCR script first: {INPUT_FILE}")

    fragments = load_fragments()
    if not fragments:
        raise ValueError("No text found in ocr_results.json")

    formatted = None
    check = None

    for attempt in range(1, 3):  # one retry if the model changed content
        formatted = format_with_llm(fragments)
        check = verify(fragments, formatted)
        if check["content_preserved"]:
            break
        print(f"Attempt {attempt}: content changed, retrying...")

    OUTPUT_TXT.write_text(formatted, encoding="utf-8")
    OUTPUT_JSON.write_text(
        json.dumps(
            {"model": MODEL, "fragments": fragments, "verification": check},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(formatted)
    if not check["content_preserved"]:
        print("\nWARNING: output differs from OCR text, check final_text_report.json")
        print("Missing:", check["missing_words"])
        print("Added:", check["added_words"])
    print(f"\nSaved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()