import re
from paddleocr import PaddleOCR

# Initialise once — loading the model is slow, so do it outside the function
ocr_model = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

def split_fused_words(text: str) -> str:
    """
    Splits camelCase and fused words.
    "ProgrammeBTech" → "Programme B Tech"
    "DepartmentEC"   → "Department EC"
    "Validupto"      → "Valid upto"
    """
    import re
    # split camelCase
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    # split on letter→digit boundary  
    text = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', text)
    # split on digit→letter boundary
    text = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', text)
    return text

# ── Text Cleaning Function ─────────────────────────────────────
def clean_ocr_text(text: str) -> str:
    """
    Fixes common OCR errors before passing text downstream.
    """

    # fix common character misreads
    text = text.replace('Ph0ne', 'Phone')
    text = text.replace('Inv0ice', 'Invoice')
    text = text.replace('N0.', 'No.')
    text = text.replace('Qrder', 'Order')

    # add space between a word and a number if missing
    text = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', text)
    text = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', text)

    # remove stray special characters
    text = re.sub(r'[^\w\s\.\-\/\:,]', ' ', text)

    # collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def run_ocr(image_path: str) -> dict:
    """
    Takes a preprocessed image path.
    Returns extracted text, words list, and bounding boxes.
    """

    # ── 1. Run PaddleOCR ──────────────────────────────────────
    results = ocr_model.ocr(image_path, cls=True)

    # ← add this check
    if results is None or results[0] is None:
        print("[OCR] Warning: No text detected in image")
        return {
            "text":  "",
            "words": [],
            "boxes": []
        }


    # ── 2. Parse the results ──────────────────────────────────
    words = []
    boxes = []
    full_text_lines = []

    for line in results[0]:
        box        = line[0]
        text       = line[1][0]
        confidence = line[1][1]

        if confidence > 0.5:
            text_line  = split_fused_words(text)   # split fused words
            line_words = text_line.split()          # split into individual words
            words.extend(line_words)
            for _ in line_words:
                boxes.append(box)
            full_text_lines.append(text_line)

    # ── 3. Join all lines into one string ─────────────────────
    full_text = " ".join(full_text_lines)

    # ── 4. Clean the text ─────────────────────────────────────
    full_text = clean_ocr_text(full_text)

    print(f"[OCR] Extracted {len(words)} words from {len(full_text_lines)} lines")

    return {
        "text":  full_text,
        "words": words,
        "boxes": boxes
    }