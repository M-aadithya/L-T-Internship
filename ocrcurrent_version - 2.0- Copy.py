# 🚨 must be the first thing before using PIL
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # disable decompression bomb check

from pdf2image import convert_from_path
import pytesseract
import os

def extract_scanned_pdf(pdf_path, poppler_path, max_width=4000, max_height=4000, dpi=150):
    """
    Extracts text from a scanned PDF using OCR.
    """
    try:
        # Convert PDF → Images
        pages_images = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
        pages_data = []

        for page_num, img in enumerate(pages_images, start=1):
            try:
                # 🔹 If too large, resize
                if img.width > max_width or img.height > max_height:
                    scale_factor = min(max_width / img.width, max_height / img.height)
                    new_size = (int(img.width * scale_factor), int(img.height * scale_factor))
                    print(f"Resizing page {page_num} from {img.size} → {new_size}")
                    img = img.resize(new_size, Image.LANCZOS)

                # Run OCR
                text = pytesseract.image_to_string(img)

                pages_data.append({
                    "page": page_num,
                    "text": text
                })

            except Exception as e:
                print(f"⚠️ Error processing page {page_num}: {e}")
                continue

        return pages_data

    except Exception as e:
        print(f"🚨 OCR pipeline error: {e}")
        return []

# Example usage
if __name__ == "__main__":
    pdf_path = r"C:\Users\Aadithya Manikandan\Desktop\L&T\sample scanned.pdf"
    poppler_path = r"C:\Users\Aadithya Manikandan\Desktop\L&T\Release-25.07.0-0\poppler-25.07.0\Library\bin"  # update if needed

    pages_data = extract_scanned_pdf(pdf_path, poppler_path)

    # Print preview of first 2 pages
    for p in pages_data[:2]:
        print(f"\n--- Page {p['page']} ---\n")
        print(p["text"][:1000])
