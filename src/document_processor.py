
import cv2
import numpy as np
import tempfile
import os
import fitz

from PIL import Image


def pdf_to_images(pdf_bytes, zoom=2.0):
    """Convert PDF pages into PIL images."""

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page in document:
        pix = page.get_pixmap(
            matrix=fitz.Matrix(zoom, zoom),
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        pages.append(image)

    document.close()
    return pages


def segment_text_lines(pil_image):
    """Detect approximate horizontal text lines."""

    image = np.array(pil_image.convert("L"))

    # Limit very large pages while preserving aspect ratio.
    height, width = image.shape

    if width > 1800:
        scale = 1800 / width
        image = cv2.resize(
            image,
            (1800, int(height * scale))
        )

    # Binarization
    blurred = cv2.GaussianBlur(image, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove isolated noise.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    # Horizontal projection.
    row_counts = np.sum(binary > 0, axis=1)

    threshold = max(
        2,
        int(binary.shape[1] * 0.0015)
    )

    active_rows = np.where(
        row_counts >= threshold
    )[0]

    if len(active_rows) == 0:
        return []

    # Group neighboring active rows.
    groups = []
    start = active_rows[0]
    previous = active_rows[0]

    for row in active_rows[1:]:

        if row - previous > 5:
            groups.append((start, previous))
            start = row

        previous = row

    groups.append((start, previous))

    line_images = []

    for y1, y2 in groups:

        if y2 - y1 < 3:
            continue

        top = max(0, y1 - 8)
        bottom = min(image.shape[0], y2 + 9)

        crop = binary[top:bottom, :]

        columns = np.where(
            np.sum(crop > 0, axis=0) > 0
        )[0]

        if len(columns) == 0:
            continue

        left = max(0, columns[0] - 12)
        right = min(
            image.shape[1],
            columns[-1] + 13
        )

        # Return black text on white background.
        line = 255 - crop[:, left:right]

        line_images.append(
            Image.fromarray(line).convert("L")
        )

    return line_images


def predict_page(pil_image, ocr_predictor):
    """Segment a page and recognize each detected line."""

    lines = segment_text_lines(pil_image)

    recognized_lines = []

    for line in lines:

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False
            ) as temp_file:

                temp_path = temp_file.name
                line.save(temp_path)

            text = ocr_predictor.predict(temp_path)

            if text.strip():
                recognized_lines.append(text.strip())

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    return recognized_lines
