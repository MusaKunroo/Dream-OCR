"""
Dream OCR — OCR Engine wrapper around Tesseract.
Handles image preprocessing, dual-pass OCR, and region-aware extraction.
"""

import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from PIL import Image
from typing import List, Dict, Any, Optional

from .region_detector import PageRegions, BBox, Checkbox, enhance_colored_regions, analyze_page


class OCRWord:
    """Represents a single detected word with its spatial position."""
    __slots__ = ('text', 'left', 'top', 'width', 'height', 'confidence',
                 'block_num', 'par_num', 'line_num', 'word_num')

    def __init__(self, text: str, left: int, top: int, width: int, height: int,
                 confidence: float, block_num: int, par_num: int, line_num: int, word_num: int):
        self.text = text
        self.left = left
        self.top = top
        self.width = width
        self.height = height
        self.confidence = confidence
        self.block_num = block_num
        self.par_num = par_num
        self.line_num = line_num
        self.word_num = word_num

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def center_y(self) -> float:
        return self.top + self.height / 2

    def __repr__(self):
        return f'OCRWord("{self.text}", pos=({self.left},{self.top}), conf={self.confidence:.0f})'


class OCRResult:
    """Container for OCR results from a single image."""

    def __init__(self, words: List[OCRWord], image_width: int, image_height: int,
                 checkboxes: List[Checkbox] = None):
        self.words = words
        self.image_width = image_width
        self.image_height = image_height
        self.checkboxes = checkboxes or []

    @property
    def word_count(self) -> int:
        return len(self.words)

    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert to list of dictionaries for JSON export."""
        return [
            {
                'text': w.text,
                'left': w.left,
                'top': w.top,
                'width': w.width,
                'height': w.height,
                'confidence': w.confidence,
                'block': w.block_num,
                'paragraph': w.par_num,
                'line': w.line_num,
            }
            for w in self.words
        ]


def preprocess_for_ocr(image: np.ndarray, mode: str = 'clean') -> np.ndarray:
    """
    Preprocess an image for OCR.

    Modes:
    - 'clean': Light cleanup — CLAHE + slight sharpen. Best for already-clean digital images.
    - 'heavy': Aggressive — grayscale + adaptive threshold. Best for noisy/low-contrast scans.
    - 'color': Optimized for text on colored backgrounds — CLAHE + Otsu threshold.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if mode == 'clean':
        # CLAHE for local contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Light sharpening
        kernel = np.array([[-0.5, -0.5, -0.5],
                           [-0.5,  5.0, -0.5],
                           [-0.5, -0.5, -0.5]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        return sharpened

    elif mode == 'heavy':
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=8
        )
        return thresh

    elif mode == 'color':
        # Best for colored backgrounds — CLAHE then Otsu
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    return gray


def _run_tesseract(image, lang: str, psm: int, min_confidence: int) -> List[OCRWord]:
    """Run Tesseract on an image and return OCRWord list."""
    config = f'--psm {psm} --oem 3'

    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image)
    else:
        pil_img = image

    data = pytesseract.image_to_data(
        pil_img,
        lang=lang,
        config=config,
        output_type=Output.DICT
    )

    words = []
    n_boxes = len(data['text'])

    for i in range(n_boxes):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])

        if not text or conf < min_confidence:
            continue

        word = OCRWord(
            text=text,
            left=data['left'][i],
            top=data['top'][i],
            width=data['width'][i],
            height=data['height'][i],
            confidence=conf,
            block_num=data['block_num'][i],
            par_num=data['par_num'][i],
            line_num=data['line_num'][i],
            word_num=data['word_num'][i],
        )
        words.append(word)

    return words


def _merge_ocr_passes(pass1: List[OCRWord], pass2: List[OCRWord]) -> List[OCRWord]:
    """
    Merge results from two OCR passes.
    For overlapping words (same approximate position), keep the higher-confidence version.
    For words found in only one pass, include them.
    """
    if not pass2:
        return pass1
    if not pass1:
        return pass2

    merged = list(pass1)  # Start with pass1 as base
    
    for w2 in pass2:
        # Check if this word overlaps with any word in merged
        best_overlap = None
        best_overlap_ratio = 0

        for idx, w1 in enumerate(merged):
            # Calculate horizontal overlap
            x_overlap = max(0, min(w1.right, w2.right) - max(w1.left, w2.left))
            y_overlap = max(0, min(w1.bottom, w2.bottom) - max(w1.top, w2.top))

            if x_overlap > 0 and y_overlap > 0:
                overlap_area = x_overlap * y_overlap
                min_area = min(w1.width * w1.height, w2.width * w2.height)
                ratio = overlap_area / max(min_area, 1)

                if ratio > best_overlap_ratio:
                    best_overlap_ratio = ratio
                    best_overlap = idx

        if best_overlap is not None and best_overlap_ratio > 0.3:
            # Overlapping word found — keep higher confidence
            if w2.confidence > merged[best_overlap].confidence:
                merged[best_overlap] = w2
        else:
            # New word not in pass1 — add it
            merged.append(w2)

    return merged


def _is_gibberish(text: str) -> bool:
    """
    Check if a word is likely gibberish/noise rather than real text.
    Filters out single punctuation, random symbol clusters, etc.
    """
    if len(text) <= 1 and not text.isalnum():
        return True

    # Too many special characters relative to alphanumeric
    alnum = sum(1 for c in text if c.isalnum())
    if len(text) > 2 and alnum / len(text) < 0.3:
        return True

    return False


def extract_ocr_data(
    image_path: str,
    lang: str = 'eng',
    min_confidence: int = 40,
    preprocess: bool = False,
    psm: int = 3,
    smart_mode: bool = True,
) -> OCRResult:
    """
    Run OCR on an image with optional smart preprocessing.

    When smart_mode is True:
    1. Analyze page structure (detect content area, checkboxes, form fields)
    2. Crop to content area (remove browser chrome, taskbar, etc.)
    3. Run dual-pass OCR (raw + enhanced) and merge best results
    4. Filter gibberish from non-content regions

    Args:
        image_path: Path to the image file.
        lang: Tesseract language code.
        min_confidence: Minimum confidence threshold (0-100).
        preprocess: Whether to use heavy preprocessing (legacy flag).
        psm: Page segmentation mode.
        smart_mode: Enable smart preprocessing pipeline.

    Returns:
        OCRResult with words and detected checkboxes.
    """
    # Load the full image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    full_h, full_w = img_bgr.shape[:2]
    checkboxes = []

    if smart_mode:
        # --- Smart Pipeline ---

        # Step 1: Analyze page structure
        regions = analyze_page(img_bgr)
        checkboxes = regions.checkboxes

        # Step 2: Crop to content area
        if regions.content_area:
            ca = regions.content_area
            img_cropped = img_bgr[ca.y:ca.y2, ca.x:ca.x2]
            offset_y = ca.y
            offset_x = ca.x
        else:
            img_cropped = img_bgr
            offset_y = 0
            offset_x = 0

        crop_h, crop_w = img_cropped.shape[:2]

        # Step 3: Dual-pass OCR
        # Pass 1: Raw image (best for clean digital text)
        pass1_words = _run_tesseract(
            cv2.cvtColor(img_cropped, cv2.COLOR_BGR2RGB),
            lang=lang, psm=psm, min_confidence=min_confidence
        )

        # Pass 2: CLAHE-enhanced (catches low-contrast text on colored backgrounds)
        enhanced = preprocess_for_ocr(img_cropped, mode='clean')
        pass2_words = _run_tesseract(
            enhanced,
            lang=lang, psm=psm, min_confidence=min_confidence
        )

        # Merge passes
        merged_words = _merge_ocr_passes(pass1_words, pass2_words)

        # Step 4: Adjust coordinates back to full image space & filter gibberish
        final_words = []
        for w in merged_words:
            # Skip gibberish
            if _is_gibberish(w.text):
                continue

            # Adjust coordinates for the crop offset
            w.left += offset_x
            w.top += offset_y
            final_words.append(w)

        return OCRResult(
            words=final_words,
            image_width=full_w,
            image_height=full_h,
            checkboxes=checkboxes,
        )

    else:
        # --- Legacy mode (single pass) ---
        pil_img = Image.open(image_path)

        if preprocess:
            processed = preprocess_for_ocr(img_bgr, mode='heavy')
            ocr_input = processed
        else:
            ocr_input = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        words = _run_tesseract(ocr_input, lang=lang, psm=psm, min_confidence=min_confidence)

        # Filter gibberish
        words = [w for w in words if not _is_gibberish(w.text)]

        return OCRResult(
            words=words,
            image_width=full_w,
            image_height=full_h,
        )
