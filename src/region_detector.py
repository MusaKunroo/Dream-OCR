"""
Dream OCR — Region Detector.
Smart detection of page structure: content area, checkboxes, form fields, table grids.
All detection is generic — works on any data-driven image (forms, surveys, documents).
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class BBox:
    """Bounding box with x, y, width, height."""
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def aspect_ratio(self) -> float:
        return self.w / max(self.h, 1)

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)


@dataclass
class Checkbox:
    """A detected checkbox or radio button with its state."""
    bbox: BBox
    checked: bool
    confidence: float
    label: str = "checkbox"  # "checkbox" or "radio"


@dataclass
class FormField:
    """A detected form input field (bordered rectangle with text inside)."""
    bbox: BBox
    inner_bbox: BBox  # The content area inside the border


@dataclass
class PageRegions:
    """All detected regions on a page."""
    content_area: Optional[BBox] = None  # Main content area (excluding browser chrome etc.)
    checkboxes: List[Checkbox] = field(default_factory=list)
    form_fields: List[FormField] = field(default_factory=list)
    table_cells: List[BBox] = field(default_factory=list)


def detect_content_area(image: np.ndarray) -> Optional[BBox]:
    """
    Detect the main content area of the image, excluding browser chrome,
    taskbars, and other non-content UI elements.

    Strategy:
    - Convert to grayscale, find large contiguous light-colored regions
    - The main content is typically the largest white/light rectangle
    - If no clear content boundary found, return None (use full image)
    """
    h, w = image.shape[:2]

    # For small images, don't bother cropping
    if h < 200 or w < 200:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

    # Analyze horizontal strips to find content boundaries
    # Browser chrome and taskbars are typically distinct from content
    strip_height = 5
    num_strips = h // strip_height

    # Calculate the average brightness and variance of each horizontal strip
    strip_stats = []
    for i in range(num_strips):
        y_start = i * strip_height
        y_end = min(y_start + strip_height, h)
        strip = gray[y_start:y_end, :]

        mean_val = np.mean(strip)
        std_val = np.std(strip)
        strip_stats.append((mean_val, std_val, y_start, y_end))

    # Content area detection:
    # Look for transitions from "chrome" (high detail, darker, icons) to "content" (lighter, less noise)
    # from both top and bottom

    # Detect top boundary: find where consistent content starts
    top_crop = 0
    for i in range(min(len(strip_stats), h // (strip_height * 3))):  # Only check top third
        mean_val, std_val, y_start, y_end = strip_stats[i]
        # Browser chrome tends to have moderate brightness with high variance (icons, text, buttons)
        # Or be very dark (dark theme address bar)
        # Content tends to be bright (>200) with low-moderate variance
        if mean_val > 200 and std_val < 80:
            # Found likely content — but check a few more strips to confirm
            consistent = True
            for j in range(i + 1, min(i + 4, len(strip_stats))):
                m, s, _, _ = strip_stats[j]
                if m < 180:
                    consistent = False
                    break
            if consistent:
                top_crop = y_start
                break

    # Detect bottom boundary: look for a distinct taskbar band at the bottom
    # The taskbar is a full-width dark band, typically 35-55px tall
    # Strategy: scan from bottom, find a transition from dark→bright going upward
    bottom_crop = h
    
    # Look for a dark band in the bottom 15% of the image
    bottom_zone_start = int(len(strip_stats) * 0.85)
    
    # Find the highest dark strip in the bottom zone (this is the top edge of the taskbar)
    in_dark_band = False
    dark_band_top = h
    
    for i in range(len(strip_stats) - 1, bottom_zone_start, -1):
        mean_val, std_val, y_start, y_end = strip_stats[i]
        
        if mean_val < 240:  # Non-white strip
            in_dark_band = True
            dark_band_top = y_start
        elif in_dark_band:
            # Transitioned from dark back to bright — we found the top of the taskbar
            bottom_crop = dark_band_top
            break

    # Only crop if we'd remove a meaningful amount (at least 20px from either end)
    top_changed = top_crop > 20
    bottom_changed = (h - bottom_crop) > 20

    if not top_changed and not bottom_changed:
        return None  # No significant chrome detected

    if not top_changed:
        top_crop = 0
    if not bottom_changed:
        bottom_crop = h

    # Add a small margin
    top_crop = max(0, top_crop - 2)
    bottom_crop = min(h, bottom_crop + 2)

    if bottom_crop - top_crop < h * 0.4:
        return None  # Something went wrong, don't crop more than 60%

    return BBox(x=0, y=top_crop, w=w, h=bottom_crop - top_crop)


def detect_checkboxes(image: np.ndarray, content_bbox: Optional[BBox] = None) -> List[Checkbox]:
    """
    Detect checkbox and radio button elements using geometry and pixel analysis.
    Supports both squares ([ ]) and circles (( )).
    """
    # Work within content area if specified to avoid noise in taskbars/browser chrome
    if content_bbox:
        roi = image[content_bbox.y:content_bbox.y2, content_bbox.x:content_bbox.x2]
        offset_x, offset_y = content_bbox.x, content_bbox.y
    else:
        roi = image
        offset_x, offset_y = 0, 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi.copy()
    
    # Preprocess with adaptive thresholding
    # Larger block size (31) handles grid lines better
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, 31, 2)
    
    # Use RETR_LIST to catch all boxes even if nested
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    checkboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Size filter (typical survey UI elements are 12-45px)
        if not (12 <= w <= 45 and 12 <= h <= 45):
            continue
            
        aspect = w / max(h, 1)
        if not (0.75 < aspect < 1.35):
            continue
            
        # Geometry metrics
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0: continue
        
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        extent = area / (w * h)
        
        # Classify: Circles ~1.0, Squares ~0.78-0.85
        is_radio = circularity > 0.80
        
        # Extent filter: avoids random noise/letters
        # Circles have extent ~0.785. Squares have extent ~1.0.
        if extent < 0.65:
            continue
            
        # Selection Detection: Mean Brightness Analysis
        roi_gray = gray[y:y+h, x:x+w]
        p_w = max(2, w // 4)
        p_h = max(2, h // 4)
        
        if w > p_w*2 and h > p_h*2:
            inner_roi = roi_gray[p_h:h-p_h, p_w:w-p_w]
            mean_val = np.mean(inner_roi)
            # Threshold for "filled" — background is usually 240+, filled is < 210
            checked = bool(mean_val < 220)
        else:
            checked = False
            
        checkboxes.append(Checkbox(
            bbox=BBox(x=x + offset_x, y=y + offset_y, w=w, h=h),
            checked=checked,
            confidence=circularity if is_radio else extent,
            label="radio" if is_radio else "checkbox"
        ))
        
    return _deduplicate_checkboxes(checkboxes)


def _deduplicate_checkboxes(checkboxes: List[Checkbox], iou_threshold: float = 0.3) -> List[Checkbox]:
    """Remove overlapping checkbox detections, keeping the higher confidence one."""
    if len(checkboxes) <= 1:
        return checkboxes

    # Sort by confidence descending
    checkboxes.sort(key=lambda c: c.confidence, reverse=True)

    keep = []
    for cb in checkboxes:
        overlaps = False
        for kept in keep:
            if _iou(cb.bbox, kept.bbox) > iou_threshold:
                overlaps = True
                break
        if not overlaps:
            keep.append(cb)

    return keep


def _iou(a: BBox, b: BBox) -> float:
    """Calculate Intersection over Union of two bounding boxes."""
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    union = a.area + b.area - intersection

    return intersection / max(union, 1)


def enhance_colored_regions(image: np.ndarray) -> np.ndarray:
    """
    Enhance text visibility on colored backgrounds.
    Converts colored regions to high-contrast grayscale suitable for OCR.

    Strategy:
    - Use adaptive thresholding with a larger block size to handle varying backgrounds
    - Combine with Otsu's method for the best of both worlds
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

    # CLAHE (Contrast Limited Adaptive Histogram Equalization) — great for varying backgrounds
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    return enhanced


def detect_form_fields(image: np.ndarray, content_bbox: Optional[BBox] = None) -> List[FormField]:
    """
    Detect form input fields — bordered rectangles that may contain text.
    These appear as rectangular outlines in forms/surveys.
    """
    h, w = image.shape[:2]

    if content_bbox:
        roi = image[content_bbox.y:content_bbox.y2, content_bbox.x:content_bbox.x2]
        offset_x, offset_y = content_bbox.x, content_bbox.y
    else:
        roi = image
        offset_x, offset_y = 0, 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi.copy()

    # Edge detection to find borders
    edges = cv2.Canny(gray, 50, 150)

    # Dilate to connect broken edges
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    fields = []

    # Form fields are typically wider than tall (text input) or medium-sized (textarea)
    min_w = max(30, int(w * 0.03))
    min_h = max(15, int(h * 0.015))
    max_w = int(w * 0.8)
    max_h = int(h * 0.5)

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)

        # Size filter
        if cw < min_w or ch < min_h or cw > max_w or ch > max_h:
            continue

        # Aspect ratio — input fields are typically wider than tall
        aspect = cw / max(ch, 1)
        if aspect < 1.2 or aspect > 30:
            continue

        # Check if rectangular
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) < 4 or len(approx) > 8:
            continue

        # Check the inside is mostly white/light (it's an input field, not a filled block)
        inner_roi = gray[y+2:y+ch-2, x+2:x+cw-2]
        if inner_roi.size > 0:
            mean_brightness = np.mean(inner_roi)
            if mean_brightness < 150:  # Too dark to be a form field
                continue

        border = 3  # Approximate border thickness
        outer = BBox(x=x + offset_x, y=y + offset_y, w=cw, h=ch)
        inner = BBox(
            x=x + offset_x + border,
            y=y + offset_y + border,
            w=max(1, cw - 2 * border),
            h=max(1, ch - 2 * border),
        )
        fields.append(FormField(bbox=outer, inner_bbox=inner))

    return fields


def analyze_page(image: np.ndarray) -> PageRegions:
    """
    Full page analysis — detect content area, checkboxes, form fields.
    Returns a PageRegions object with all detected elements.
    """
    regions = PageRegions()

    # Step 1: Find content area (crop out browser chrome, taskbar, etc.)
    regions.content_area = detect_content_area(image)

    # Step 2: Detect checkboxes
    regions.checkboxes = detect_checkboxes(image, regions.content_area)

    # Step 3: Detect form input fields
    regions.form_fields = detect_form_fields(image, regions.content_area)

    return regions
