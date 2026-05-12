import json
from modules.preprocessing import preprocess_image
from modules.ocr import run_ocr
from modules.classification import classify_document
from modules.layout import understand_layout
from modules.extraction import extract_information
from modules.validation import validate_fields


def run_pipeline(file_path: str):
        
    print(f"\n{'='*50}")
    print(f"Processing: {file_path}")
    print(f"{'='*50}\n")

    # Module 1 - Preprocess
    preprocess_output = preprocess_image(file_path)

    # Module 2 — OCR
    # try original image first — preserves better spacing
    ocr_output = run_ocr(file_path)

    # fallback to preprocessed if original gives no text
    if not ocr_output["text"]:
        print("[Pipeline] Original image gave no text — trying preprocessed")
        ocr_output = run_ocr(preprocess_output["processed_image_path"])

    # ── Fallback: if preprocessing destroyed the image, use original ──
    if not ocr_output["text"]:
        print("[Pipeline] Preprocessed image returned no text — falling back to original")
        ocr_output = run_ocr(file_path)

    # ← add this: fallback if words are heavily fused
    avg_word_len = sum(len(w) for w in ocr_output["words"]) / max(len(ocr_output["words"]), 1)
    if avg_word_len > 15:
        print(f"[Pipeline] Words appear fused (avg length {avg_word_len:.1f}) — falling back to original")
        ocr_output = run_ocr(file_path)


    print("\n-- OCR Structured Output ---------------")
    print("{")
    print(f'  "text":  {json.dumps(ocr_output["text"])},')
    print(f'  "words": {json.dumps(ocr_output["words"])},')
    print(f'  "boxes": {json.dumps(ocr_output["boxes"])}')
    print("}")

    # Module 3 - Classification
    # Module 4 - Layout (both use OCR output independently)
    classification_output = classify_document(ocr_output["text"])
    layout_output         = understand_layout(ocr_output["words"], ocr_output["boxes"])

    print("\n-- Classification Output ---------------")
    print("{")
    print(f'  "doc_type":   {json.dumps(classification_output["doc_type"])},')
    print(f'  "confidence": {json.dumps(classification_output["confidence"])}')
    print("}")

    print("\n-- Layout Output -----------------------")
    print("{")
    print(f'  "lines":    {json.dumps(layout_output["lines"])},')
    print(f'  "sections": {json.dumps(layout_output["sections"])}')
    print("}")

    # Module 5 - Extraction
    all_lines = (
        layout_output["sections"]["header"] +
        layout_output["sections"]["body"]   +
        layout_output["sections"]["footer"]
    )

    extraction_output = extract_information(
        text     = ocr_output["text"],
        lines    = all_lines,
        doc_type = classification_output["doc_type"]
    )

    print("\n-- Extraction Output -------------------")
    print(json.dumps(extraction_output, indent=2))

    # Module 6 - Validation
    validation_output = validate_fields(
        fields   = extraction_output,
        doc_type = classification_output["doc_type"]
    )

    print("\n-- Validation Output -------------------")
    print(json.dumps(validation_output, indent=2))

    return {
        "ocr":            ocr_output,
        "classification": classification_output,
        "layout":         layout_output,
        "extraction":     extraction_output,
        "validation":     validation_output
    }


if __name__ == "__main__":
    run_pipeline("data/raw/Rigden_ID.jpeg")