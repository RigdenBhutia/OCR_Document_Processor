import cv2
import numpy as np
import os

def preprocess_image(file_path: str, output_dir: str = "data/processed") -> dict:

    os.makedirs(output_dir, exist_ok=True)

    if file_path.lower().endswith('.pdf'):
        print(f"[Preprocessing] PDF detected — converting to image")
        pages = convert_from_path(file_path, dpi=300)  # increase dpi for PDFs
        filename = os.path.basename(file_path).replace('.pdf', '.jpg')
        img_path = os.path.join(output_dir, f"pdf_page1_{filename}")
        pages[0].save(img_path, 'JPEG')
        file_path = img_path

    image = cv2.imread(file_path)
    if image is None:
        raise FileNotFoundError(f"Could not read file at: {file_path}")

    # upscale small/low-res images before processing
    height, width = image.shape[:2]
    if width < 1000:
        scale  = 1000 / width
        image  = cv2.resize(image, None, fx=scale, fy=scale, 
                            interpolation=cv2.INTER_CUBIC)
        print(f"[Preprocessing] Upscaled image to {int(width*scale)}x{int(height*scale)}")

    # convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # sharpen the image — helps with blurry scans
    kernel    = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(gray, -1, kernel)

    # remove noise
    blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)

    # adaptive thresholding — better than global for uneven lighting
    threshold = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    filename    = os.path.basename(file_path)
    output_path = os.path.join(output_dir, f"processed_{filename}")
    cv2.imwrite(output_path, threshold)

    # ── check if processed image is usable ────────────────────
    # if image is mostly white or black, thresholding failed
    # fall back to grayscale only
    white_ratio = np.sum(threshold == 255) / threshold.size
    if white_ratio > 0.95 or white_ratio < 0.05:
        print(f"[Preprocessing] Warning: thresholding failed (white ratio: {white_ratio:.2f})")
        print(f"[Preprocessing] Falling back to grayscale only")
        cv2.imwrite(output_path, gray)

    print(f"[Preprocessing] Done → {output_path}")

    return {"processed_image_path": output_path}