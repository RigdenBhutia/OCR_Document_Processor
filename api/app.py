import os
import sys
import uuid
import shutil

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# add project root to path so modules can be found
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.preprocessing  import preprocess_image
from modules.ocr            import run_ocr
from modules.classification import classify_document
from modules.layout         import understand_layout
from modules.extraction     import extract_information
from modules.validation     import validate_fields


# ── Initialize FastAPI app ─────────────────────────────────────
app = FastAPI(
    title       = "Document Intelligence API",
    description = "Upload a document image and get structured data back",
    version     = "1.0.0"
)

# ── Add CORS middleware ────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# ── Health check endpoint ──────────────────────────────────────
@app.get("/")
def health_check():
    return {
        "status":  "running",
        "message": "Document Intelligence API is up"
    }


# ── Main processing endpoint ───────────────────────────────────
@app.post("/process")
async def process_document(file: UploadFile = File(...)):
    """
    Upload an image (JPG/PNG/JPEG) or PDF.
    Returns extracted fields, doc type, and validation status.
    """

    # ── Step 1: Validate file type ─────────────────────────────
    allowed_types = ["image/jpeg", "image/png", "application/pdf"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code = 400,
            detail      = f"Unsupported file type: {file.content_type}. Use JPG, PNG or PDF."
        )

    # ── Step 2: Save uploaded file temporarily ─────────────────
    temp_dir  = "data/temp"
    os.makedirs(temp_dir, exist_ok=True)

    # unique filename to avoid conflicts
    unique_name = f"{uuid.uuid4()}_{file.filename}"
    temp_path   = os.path.join(temp_dir, unique_name)

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    print(f"\n[API] Received: {file.filename} → saved to {temp_path}")

    try:
        # ── Step 3: Run full pipeline ──────────────────────────

        # Module 1 — Preprocess
        preprocess_output = preprocess_image(temp_path)

        # Module 2 — OCR
        # try original image first — preserves better spacing
        ocr_output = run_ocr(temp_path)        # ← original first

        # fallback to preprocessed if original gives no text
        if not ocr_output["text"]:
            print("[API] Original gave no text — trying preprocessed")
            ocr_output = run_ocr(preprocess_output["processed_image_path"])
            
        # if still no text — return error
        if not ocr_output["text"]:
            raise HTTPException(
                status_code = 422,
                detail      = "Could not extract text. Image quality too low."
            )

        # Module 3 — Classification
        # Module 4 — Layout
        classification_output = classify_document(ocr_output["text"])
        layout_output         = understand_layout(ocr_output["words"], ocr_output["boxes"])

        # Module 5 — Extraction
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

        # Module 6 — Validation
        validation_output = validate_fields(
            fields   = extraction_output,
            doc_type = classification_output["doc_type"]
        )

        # ── Step 4: Build final response ───────────────────────
        response = {
            "filename":   file.filename,
            "doc_type":   classification_output["doc_type"],
            "confidence": classification_output["confidence"],
            "extracted":  validation_output["fields"],
            "status":     validation_output["status"],
            "issues":     validation_output["issues"]
        }

        print(f"[API] Done — doc_type: {response['doc_type']}, status: {response['status']}")
        return JSONResponse(content=response)

    except HTTPException:
        raise

    except Exception as e:
        print(f"[API] Error: {e}")
        raise HTTPException(
            status_code = 500,
            detail      = f"Pipeline error: {str(e)}"
        )

    finally:
        # ── Step 5: Always clean up temp file ─────────────────
        if os.path.exists(temp_path):
            os.remove(temp_path)
            print(f"[API] Cleaned up: {temp_path}")