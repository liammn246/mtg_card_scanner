import pytesseract
from PIL import Image, ImageEnhance, ImageOps

def read_card_identifier(image):
    width, height = image.size

    # Crop bottom-left region
    crop = image.crop((
        int(width * 0.05),
        int(height * 0.90),
        int(width * 0.45),
        int(height * 0.99)
    ))

    # Enlarge small text
    crop = crop.resize((crop.width * 3, crop.height * 3))

    # Improve contrast
    crop = ImageOps.grayscale(crop)
    crop = ImageEnhance.Contrast(crop).enhance(2.0)

    # Single block of text
    text = pytesseract.image_to_string(
        crop,
        config="--psm 6"
    )

    return text.strip()