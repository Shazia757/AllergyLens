from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from utils.ocr_processor import (
    preprocess_image,
    extract_text_with_confidence
)
from utils.label_pipeline import process_ocr_text
from utils.ingredient_processor import build_ingredient_lookup

app = FastAPI(
    title="AllergyLens API",
    description="Backend API for food ingredient recognition and allergen detection.",
    version="0.1.0"
)

MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp"
}

PROJECT_ROOT=Path(__file__).resolve().parent.parent
INGREDIENTS_FILE=PROJECT_ROOT/"data"/"ingredients.json"
@lru_cache(maxsize=1)
def get_ingredient_lookup():
    with open(INGREDIENTS_FILE,"r",encoding="utf-8") as file:
        data=json.load(file)

    return build_ingredient_lookup(data["ingredients"])

def decode_uploaded_image(contents):
    image_array=np.frombuffer(contents,dtype=np.uint8)
    image=cv2.imdecode(image_array,cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Unable to decode uploaded image")

    return image


@app.get("/")
def root():
    return {
        "application": "AllergyLens",
        "message": "AllergyLens API is running",
        "version": "0.1.0"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AllergyLens API"
    }


@app.post("/upload")
async def upload_food_label(file: UploadFile = File(...)):

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 5 MB limit"
        )

    try:
        image = Image.open(BytesIO(contents))
        image.verify()

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image file"
        )

    image_format = image.format

    if image_format not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG, PNG and WEBP images are supported"
        )

    return {
        "message": "Image uploaded successfully",
        "filename": file.filename,
        "format": image_format,
        "size_bytes": len(contents),
        "status": "uploaded"
    }

@app.post("/analyze")
async def analyze_food_label(file: UploadFile = File(...)):

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 5 MB limit"
        )

    try:
        image = Image.open(BytesIO(contents))
        image_format = image.format
        image.verify()

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image file"
        )

    if image_format not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG, PNG and WEBP images are supported"
        )

    try:
        decoded_image = decode_uploaded_image(contents)

        processed_image = preprocess_image(decoded_image)

        ocr_result = extract_text_with_confidence(
            processed_image,
            language="eng",
            confidence_threshold=60
        )

        print("\n--- PSM 6 RECONSTRUCTED OCR ---")
        print(ocr_result["reconstructed_text"])

        print("\n--- PSM 6 FINAL INGREDIENT WORDS ---")

        for word in ocr_result["words"]:
            if 1050 <= word["top"] <= 1300:
                print(
                    word["text"],
                    "Confidence:", word["confidence"],
                    "Review:", word["needs_review"],
                    "Coordinates:",
                    word["left"],
                    word["top"]
                )



        ingredient_lookup = get_ingredient_lookup()

        ingredient_result = process_ocr_text(
            ocr_result["reconstructed_text"],
            ingredient_lookup
        )

    except pytesseract.pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Tesseract OCR is not available"
        )

    except pytesseract.pytesseract.TesseractError:
        raise HTTPException(
            status_code=500,
            detail="OCR processing failed"
        )

    except (KeyError, json.JSONDecodeError, OSError):
        raise HTTPException(
            status_code=500,
            detail="Ingredient knowledge base could not be loaded"
        )

    return {
        "filename": file.filename,
        "status": ingredient_result["status"],
        "ocr": {
            "text": ocr_result["text"],
            "words": ocr_result["words"]
        },
        "ingredients": ingredient_result
    }
