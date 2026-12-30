from utils.ocr_processor import load_image, preprocess_image, extract_text_with_confidence
import pytesseract
import cv2


image = load_image("data/sample_images/food_label.jpg")
processed = preprocess_image(image)
result = extract_text_with_confidence(processed)
print("\n--- OCR TEXT WITH CONFIDENCE ---")
print(result["text"])

print("\n--- WORD-LEVEL CONFIDENCE ---")

for word in result["words"]:
    print(
        f"Text: {word['text']:<20} "
        f"Confidence: {word['confidence']:<6} "
        f"Box: ({word['left']}, {word['top']}, "
        f"{word['width']}, {word['height']})"
    )
    
cv2.imwrite("data/sample_images/processed_preview.png", processed)

print("\n--- PROCESSED: PSM 6 ---")
print(pytesseract.image_to_string(
    processed,
    lang="eng",
    config="--psm 6"
))

print("\n--- PROCESSED: PSM 11 ---")
print(pytesseract.image_to_string(
    processed,
    lang="eng",
    config="--psm 11"
))

inverted = cv2.bitwise_not(processed)

print("\n--- INVERTED: PSM 6 ---")
print(pytesseract.image_to_string(
    inverted,
    lang="eng",
    config="--psm 6"
))

# Convert original image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Upscale 2x
upscaled = cv2.resize(
    gray,
    None,
    fx=2,
    fy=2,
    interpolation=cv2.INTER_CUBIC
)

print("\n--- UPSCALED GRAYSCALE: PSM 6 ---")

result = pytesseract.image_to_string(
    upscaled,
    lang="eng",
    config="--psm 6"
)

print(result)