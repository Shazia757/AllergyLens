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
            "block_num": int(extracted_data["block_num"][i]),
"par_num": int(extracted_data["par_num"][i]),
"line_num": int(extracted_data["line_num"][i]),
        }
      words.append(word_info)
   extracted_text=" ".join(item["text"] for item in words)
   reconstructed_text = reconstruct_ocr_lines(words)
   return {
         "text":extracted_text,
         "reconstructed_text": reconstructed_text,
         "words":words
      }

def reconstruct_ocr_lines(words):
   if not isinstance(words,list):
      raise TypeError("Words ust be a list")
   if not words:
        return ""

   lines = {}

   required_keys = ("text", "block_num", "par_num", "line_num")

   for index, word in enumerate(words):

        if not isinstance(word, dict):
            raise TypeError(
                f"Word at index {index} must be a dictionary"
            )

        for key in required_keys:
            if key not in word:
                raise ValueError(
                    f"Missing required key '{key}' at index {index}"
                )

        text = word["text"]

        if not isinstance(text, str):
            raise TypeError(
                f"Word text at index {index} must be a string"
            )

        if not text.strip():
            raise ValueError(
                f"Word text at index {index} cannot be empty"
            )

        block_num = word["block_num"]
        par_num = word["par_num"]
        line_num = word["line_num"]

        for key, value in (
            ("block_num", block_num),
            ("par_num", par_num),
            ("line_num", line_num)
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{key} at index {index} must be an integer"
                )

        line_key = (block_num, par_num, line_num)

        if line_key not in lines:
            lines[line_key] = []

        lines[line_key].append(text.strip())

   reconstructed_lines = []

   for line_words in lines.values():
        reconstructed_lines.append(" ".join(line_words))

   return "\n".join(reconstructed_lines)
