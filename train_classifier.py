import os
import json
from modules.ocr import run_ocr
from modules.preprocessing import preprocess_image

# ── Step 1: Extract text from all training images ─────────────

def build_training_data(training_dir: str = "data/training") -> list:
    """
    Loops through each subfolder in training_dir.
    Folder name = label. Runs OCR on every image inside.
    Returns list of (text, label) pairs.
    """

    training_data = []
    failed        = []

    # get all doc type folders (invoice, pharmacy, etc.)
    doc_types = [
        f for f in os.listdir(training_dir)
        if os.path.isdir(os.path.join(training_dir, f))
    ]

    print(f"[Training] Found {len(doc_types)} document types: {doc_types}\n")

    for doc_type in doc_types:
        folder_path = os.path.join(training_dir, doc_type)
        images      = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        print(f"[Training] Processing '{doc_type}' — {len(images)} images")

        for img_file in images:
            img_path = os.path.join(folder_path, img_file)

            try:
                # preprocess the image first
                preprocess_output = preprocess_image(img_path, output_dir="data/processed/training")

                # run OCR to extract text
                ocr_output = run_ocr(preprocess_output["processed_image_path"])

                text = ocr_output["text"].strip()

                if text:  # only add if OCR actually extracted something
                    training_data.append({
                        "text":     text,
                        "label":    doc_type,
                        "filename": img_file
                    })
                    print(f"  ✓ {img_file} — {len(text.split())} words extracted")
                else:
                    print(f"  ✗ {img_file} — no text extracted, skipping")
                    failed.append(img_file)

            except Exception as e:
                print(f"  ✗ {img_file} — error: {e}")
                failed.append(img_file)

    print(f"\n[Training] Done — {len(training_data)} usable samples, {len(failed)} failed")
    return training_data


# ── Step 2: Save extracted data to JSON ───────────────────────
# so we don't have to re-run OCR on all 64 images every time

def save_training_data(training_data: list, output_path: str = "data/training_data.json"):
    with open(output_path, "w") as f:
        json.dump(training_data, f, indent=2)
    print(f"[Training] Saved to {output_path}")


def load_training_data(path: str = "data/training_data.json") -> list:
    with open(path, "r") as f:
        return json.load(f)


# ── Run it ────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*50)
    print("Building training dataset from images...")
    print("="*50 + "\n")

    training_data = build_training_data("data/training")
    save_training_data(training_data)

    # print a summary
    print("\n── Summary ─────────────────────────────")
    from collections import Counter
    label_counts = Counter(d["label"] for d in training_data)
    for label, count in label_counts.items():
        print(f"  {label:20s} → {count} samples")