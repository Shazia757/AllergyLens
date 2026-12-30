import cv2
import pytesseract
from PIL import Image
from pathlib import Path
import numpy as np

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Users\shazi\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
)

def load_image(image_path):
    if not isinstance(image_path, (str, Path)):
     raise TypeError("Image path is not correct")

    if not str(image_path).strip():
     raise ValueError("Image path is empty")

    if not Path(image_path).is_file():
     raise FileNotFoundError("File not found")
    loaded_image= cv2.imread(str(image_path))
    if loaded_image is None:
        raise ValueError("Unable to decode image")
    return loaded_image

def preprocess_image(image):
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image cannot be empty")

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray_image.shape

    upscaled_image = cv2.resize(
        gray_image,
        (width * 2, height * 2),
        interpolation=cv2.INTER_CUBIC
    )

    return upscaled_image

def extract_text(image,language="eng"):
  if not isinstance(image, np.ndarray):
    raise TypeError("Image must be a NumPy array")
  if image.size == 0:
      raise ValueError("Image cannot be empty")
  if language not in ("eng", "mal", "eng+mal"):
    raise ValueError("Language not supported")
  extracted_text=pytesseract.image_to_string(image,lang= language,config="--psm 6")
  return extracted_text

def extract_text_with_confidence(image,language="eng",confidence_threshold=60):
   if not isinstance(confidence_threshold, (int, float)):
    raise TypeError("Confidence threshold must be numeric")
   if isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, (int, float)):
    raise TypeError("Confidence threshold must be numeric")
   if not 0 <= confidence_threshold <= 100:
    raise ValueError("Confidence threshold must be between 0 and 100")
   if not isinstance(image, np.ndarray):
       raise TypeError("Image must be a NumPy array")
   if image.size == 0:
       raise ValueError("Image cannot be empty")
   if language not in ("eng", "mal", "eng+mal"):
       raise ValueError("Language not supported")
   extracted_data= pytesseract.image_to_data(image,lang= language,config="--psm 6",output_type=pytesseract.Output.DICT)
   words=[]
   for i in range(len(extracted_data["text"])):  
      word = extracted_data["text"][i].strip()
      if not word:
            continue
      confidence = float(extracted_data["conf"][i])
      if confidence < 0:
            continue
      word_info = {
            "text": word,
            "confidence": confidence,
            "needs_review": confidence < confidence_threshold,
            "left": int(extracted_data["left"][i]),
            "top": int(extracted_data["top"][i]),
            "width": int(extracted_data["width"][i]),
            "height": int(extracted_data["height"][i]),
        }
      words.append(word_info)
   extracted_text=" ".join(item["text"] for item in words)
   return {
         "text":extracted_text,
         "words":words
      }
