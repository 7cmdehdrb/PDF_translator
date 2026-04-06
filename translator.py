import fitz  # PyMuPDF
import requests
import json
import re
import os
from collections import deque


def sanitize_text(text):
    """한글 폰트에서 지원하지 않아 깨질 수 있는 특수 이모티콘 및 기호 제거"""
    # 띄어쓰기가 X 상자처럼 깨지는 현상을 막기 위해 특수 공백 문자를 일반 공백으로 변환
    text = re.sub(
        r"[\xa0\u200b\u200c\u200d\u202f\u205f\u3000\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a]",
        " ",
        text,
    )
    # LLM이 출력한 불필요한 LaTeX 수학 기호 태그 제거
    text = re.sub(r"\\\((.*?)\\\)", r"\1", text)
    text = re.sub(r"\\\[(.*?)\\\]", r"\1", text)

    return re.sub(
        r'[^\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318Fa-zA-Z0-9\s"\'(),.\-;:?!/\[\]{}=+<>&%*~_^|\\]',
        "",
        text,
    )


def is_translatable(text, endpoint_url, model_name="llama3"):
    """사전 검토: 번역 대상(문장)인지, 생략 대상인지 확인"""
    if not text.strip() or len(text.strip()) < 5:
        return False

    system_prompt = (
        "You are an expert academic text classifier.\n"
        "Your task is to determine whether the provided text should be translated into Korean.\n"
        "Respond ONLY with 'TRANSLATE' or 'SKIP'.\n"
        "Rules for 'SKIP':\n"
        "- The text consists of author names, affiliations, or email addresses.\n"
        "- It is a purely mathematical formula, equation, or isolated numbers without context.\n"
        "- It is a short section title or heading (e.g., '1. Introduction', 'Abstract').\n"
        "- It consists mostly of non-alphabetic formatting artifacts or raw URLs.\n"
        "Rules for 'TRANSLATE':\n"
        "- It contains complete or partial sentences forming academic prose.\n"
        "- It is a descriptive paragraph.\n"
        "- CRITICAL: If the text contains references or citations like [1], [2] or (Kim, 2020) inside a sentence, it MUST be translated. Do not falsely flag it as meaningless."
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "temperature": 0.0,
        "stream": False,
    }

    try:
        response = requests.post(
            endpoint_url,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
            timeout=15,
        )
        response.raise_for_status()
        result_text = (
            response.json()
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
            .upper()
        )
        return "TRANSLATE" in result_text
    except Exception as e:
        print(f"⚠️ 분류 API 통신 실패: {e}")
        return True


def translate_sentence(current_text, history_deque, endpoint_url, model_name="llama3"):
    """과거 번역 기록을 참고하여 일관성을 유지하며 그룹 단위 번역 수행"""
    if not current_text.strip():
        return "SKIP_TRANSLATION"

    system_prompt = (
        "You are an expert academic translator. Translate the given English text into Korean.\n"
        "Strict Requirements:\n"
        "- Output ONLY the translation. No notes or explanations.\n"
        "- CRITICAL: Explicitly preserve all citations and references (e.g., [1], [2, 3]). Do NOT drop them or regard them as noise.\n"
        "- Preserve structure, URLs, variables, and code exactly.\n"
        "- CRITICAL: DO NOT use LaTeX math wrappers like \\( ... \\) or \\[ ... \\]. Format mathematical equations as standard unicode text (e.g. C_n = 2ζω_n, ω_n^2).\n"
        "- Translate the text completely while maintaining the flow.\n"
        "- Use formal academic style and honorifics (e.g., '~이다', '~한다').\n"
        "- Maintain vocabulary consistency using the conversation history.\n"
        "- Handle broken words gracefully.\n"
    )

    messages = [{"role": "system", "content": system_prompt}]

    for past_source, past_translated in history_deque:
        messages.append({"role": "user", "content": past_source})
        messages.append({"role": "assistant", "content": past_translated})

    messages.append({"role": "user", "content": current_text})

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.1,
        "stream": False,
    }

    try:
        response = requests.post(
            endpoint_url,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
            timeout=20,
        )
        response.raise_for_status()
        result = response.json()
        translated_text = (
            result.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        )

        if translated_text.startswith('"') and translated_text.endswith('"'):
            translated_text = translated_text[1:-1]

        return sanitize_text(translated_text)

    except Exception as e:
        print(f"⚠️ 번역 API 통신 실패: {e}")
        return "SKIP_TRANSLATION"


def process_pdf_translation(
    input_pdf,
    output_pdf,
    endpoint_url,
    batch_size=3,
    model_name="llama3",
    progress_callback=None,
):
    """지정된 batch_size, endpoint_url 로 PDF 번역 수행 및 진행률(progress_callback) 보고"""
    print(f"📄 [{input_pdf}] 번역 시작...")
    doc = fitz.open(input_pdf)

    # 상위 경로에서 폰트를 찾거나 없으면 그대로 둠 (작업 폴더 기준)
    font_path = "NanumGothic.ttf"
    if not os.path.exists(font_path):
        parent_font = os.path.join("..", font_path)
        if os.path.exists(parent_font):
            import shutil

            shutil.copy(parent_font, font_path)

    if not os.path.exists(font_path):
        font_path = "NanumGothic.otf"

    # 번역 히스토리 버퍼
    translation_history = deque(maxlen=10)
    sentence_end_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|(?<=[.!?])$")

    total_pages = len(doc)
    for page_num, page in enumerate(doc):
        # Progress report callback
        if progress_callback:
            progress_callback(page_num, total_pages)

        font_name = "ko_font"
        if os.path.exists(font_path):
            page.insert_font(fontname=font_name, fontfile=font_path)

        blocks = page.get_text("dict")["blocks"]

        for b in blocks:
            if b.get("type") == 0:
                block_text = ""
                font_sizes = []

                for line in b["lines"]:
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if text:
                            # 하이픈으로 끝나는 단어 연결 처리
                            if block_text.endswith("-"):
                                block_text = block_text[:-1] + text
                            elif block_text and not block_text.endswith(" "):
                                block_text += " " + text
                            else:
                                block_text += text
                            font_sizes.append(span["size"])

                block_text = block_text.strip()
                if len(block_text) < 15 or not re.search("[a-zA-Z]", block_text):
                    continue

                # 블록의 텍스트를 문장 단위로 분리
                sentences = sentence_end_pattern.split(block_text)
                sentences = [s.strip() for s in sentences if s.strip()]

                translated_sentences = []
                translated_something = False

                # 전체 블록 텍스트에 대해 번역 대상인지 확인
                skip_whole_block = not is_translatable(
                    block_text, endpoint_url, model_name
                )

                if not skip_whole_block:
                    # Batch Size 기반으로 그룹화
                    for i in range(0, len(sentences), batch_size):
                        chunk = " ".join(sentences[i : i + batch_size])
                        translated = translate_sentence(
                            chunk, translation_history, endpoint_url, model_name
                        )

                        if translated == "SKIP_TRANSLATION" or translated == chunk:
                            translated_sentences.append(chunk)
                        else:
                            translated_sentences.append(translated)
                            translation_history.append((chunk, translated))
                            translated_something = True

                if not skip_whole_block and translated_something:
                    final_translated_text = " ".join(translated_sentences)
                    rect = fitz.Rect(b["bbox"])
                    page.draw_rect(rect, color=(1, 1, 1), fill=(1, 1, 1))

                    avg_size = sum(font_sizes) / len(font_sizes) if font_sizes else 10
                    try:
                        page.insert_textbox(
                            rect,
                            final_translated_text,
                            fontname=font_name,
                            fontsize=avg_size * 0.85,
                            color=(0, 0, 0),
                            align=0,
                        )
                    except Exception:
                        pass  # Ignore text insertion errors for weird boxes

    # 100% 완료
    if progress_callback:
        progress_callback(total_pages, total_pages)

    doc.save(output_pdf)
    doc.close()
    print(f"🎉 [{output_pdf}] 번역 완료")
