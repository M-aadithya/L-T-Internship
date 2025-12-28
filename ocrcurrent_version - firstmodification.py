# -----------------------------
# Install required packages if not already
# -----------------------------
# pip install PyPDF2 pdf2image pytesseract pymupdf Pillow transformers

import os
import PyPDF2
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import fitz  # PyMuPDF
from transformers import LayoutLMTokenizer
import torch
import platform

# -----------------------------
# 0. Set Tesseract executable path (Windows)
# -----------------------------
if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    poppler_path = r"C:\poppler-22.04.0\Library\bin"  # update this to your extracted poppler bin folder
else:
    poppler_path = None  # Linux/macOS: assume tesseract and poppler are in PATH

# -----------------------------
# 1. PDF Type Detection
# -----------------------------
def check_pdf_type(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    text_pages = 0

    for page in pdf_reader.pages:
        text = page.extract_text()
        if text and text.strip():
            text_pages += 1

    total_pages = len(pdf_reader.pages)

    if text_pages == total_pages:
        return "digital"
    elif text_pages == 0:
        return "scanned"
    else:
        return "hybrid"

# -----------------------------
# 2. Normalize bounding boxes to 0-1000
# -----------------------------
def normalize_bbox(left, top, width, height, page_width, page_height):
    x0 = int(1000 * left / page_width)
    y0 = int(1000 * top / page_height)
    x1 = int(1000 * (left + width) / page_width)
    y1 = int(1000 * (top + height) / page_height)
    return [x0, y0, x1, y1]

# -----------------------------
# 3a. Extract text + bbox from digital PDFs
# -----------------------------
def extract_digital_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages_data = []

    for page in doc:
        page_width, page_height = page.rect.width, page.rect.height
        words = page.get_text("words")
        page_words = []

        for w in words:
            left, top, right, bottom, text = w[0], w[1], w[2], w[3], w[4]
            bbox = normalize_bbox(left, top, right - left, bottom - top, page_width, page_height)
            page_words.append({"text": text, "bbox": bbox})

        pages_data.append(page_words)

    return pages_data

# -----------------------------
# 3b. Extract text + bbox from scanned PDFs using OCR
# -----------------------------
def extract_scanned_pdf(pdf_path):
    pages_images = convert_from_path(pdf_path, dpi=300, poppler_path=poppler_path)
    pages_data = []

    for img in pages_images:
        page_width, page_height = img.width, img.height
        ocr_data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        page_words = []

        for i, word in enumerate(ocr_data['text']):
            if word.strip():
                left, top, width, height = ocr_data['left'][i], ocr_data['top'][i], ocr_data['width'][i], ocr_data['height'][i]
                bbox = normalize_bbox(left, top, width, height, page_width, page_height)
                page_words.append({"text": word, "bbox": bbox})

        pages_data.append(page_words)

    return pages_data

# -----------------------------
# 4. Tokenize for LayoutLM
# -----------------------------
def prepare_layoutlm_input(pages_data):
    tokenizer = LayoutLMTokenizer.from_pretrained("microsoft/layoutlm-base-uncased")
    inputs = []

    for page_words in pages_data:
        text_list = [w['text'] for w in page_words]
        bboxes = [w['bbox'] for w in page_words]

        text_str = " ".join(text_list)
        encoding = tokenizer(text_str, return_tensors="pt", truncation=True)

        # Simplified: repeat first bbox for all tokens (proper alignment requires token-to-word mapping)
        token_bboxes = torch.tensor([bboxes[0]] * encoding['input_ids'].shape[1])

        inputs.append({"input_ids": encoding['input_ids'], "bbox": token_bboxes})

    return inputs

# -----------------------------
# 5. Main Program
# -----------------------------
if __name__ == "__main__":
    pdf_path = r"C:/Users/Aadithya Manikandan/Desktop/L&T/sample scanned.pdf"

    pdf_type = check_pdf_type(pdf_path)
    print(f"PDF Type: {pdf_type}")

    if pdf_type == "digital":
        pages_data = extract_digital_pdf(pdf_path)
    else:
        print("Using OCR for scanned/hybrid PDF...")
        pages_data = extract_scanned_pdf(pdf_path)

    layoutlm_inputs = prepare_layoutlm_input(pages_data)
    print(f"Prepared LayoutLM input for {len(layoutlm_inputs)} pages.")
