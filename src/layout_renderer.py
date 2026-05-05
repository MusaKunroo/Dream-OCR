"""
Dream OCR — Layout Renderer.
Reconstructs OCR results into a text representation that preserves the
original spatial layout of the document.
"""

from typing import List, Tuple
from .ocr_engine import OCRWord, OCRResult


def _estimate_char_width(words: List[OCRWord]) -> float:
    """
    Estimate the average character width in pixels from the detected words.
    This is used to convert pixel distances to character-space distances.
    """
    if not words:
        return 8.0  # fallback default

    total_chars = 0
    total_width = 0.0

    for w in words:
        n = len(w.text)
        if n > 0:
            total_chars += n
            total_width += w.width

    if total_chars == 0:
        return 8.0

    return total_width / total_chars


def _estimate_line_height(words: List[OCRWord]) -> float:
    """
    Estimate the average line height in pixels from the detected words.
    Used to determine how many blank lines to insert between text lines.
    """
    if not words:
        return 20.0  # fallback

    heights = [w.height for w in words if w.height > 0]
    if not heights:
        return 20.0

    return sum(heights) / len(heights)


def _group_into_lines(words: List[OCRWord], line_tolerance: float = 0.5) -> List[List[OCRWord]]:
    """
    Group words into lines based on their vertical position (top + height/2).
    Words that are within `line_tolerance * avg_height` of each other vertically
    are considered to be on the same line.

    Returns a list of lines, each being a list of OCRWords sorted left-to-right.
    Lines are sorted top-to-bottom.
    """
    if not words:
        return []

    avg_height = _estimate_line_height(words)
    tolerance = avg_height * line_tolerance

    # Sort words by vertical center position
    sorted_words = sorted(words, key=lambda w: w.center_y)

    lines: List[List[OCRWord]] = []
    current_line: List[OCRWord] = [sorted_words[0]]
    current_y = sorted_words[0].center_y

    for word in sorted_words[1:]:
        if abs(word.center_y - current_y) <= tolerance:
            # Same line
            current_line.append(word)
        else:
            # New line — save current and start new
            lines.append(current_line)
            current_line = [word]
            current_y = word.center_y

    # Don't forget the last line
    if current_line:
        lines.append(current_line)

    # Sort words within each line left-to-right
    for line in lines:
        line.sort(key=lambda w: w.left)

    return lines


def _inject_checkbox_words(words: List[OCRWord], checkboxes) -> List[OCRWord]:
    """
    Convert detected checkboxes into synthetic OCRWords ([X] or [ ])
    and inject them into the word list at the correct spatial positions.
    Removes any existing OCR noise at checkbox locations.
    """
    if not checkboxes:
        return words

    # Build list of checkbox bounding boxes for collision detection
    cb_zones = []
    synthetic_words = []

    for cb in checkboxes:
        b = cb.bbox
        cb_zones.append((b.x - 5, b.y - 5, b.x + b.w + 5, b.y + b.h + 5))

        # Create synthetic word for this checkbox
        is_radio = getattr(cb, 'label', 'checkbox') == 'radio'
        if is_radio:
            text = "(X)" if cb.checked else "( )"
        else:
            text = "[X]" if cb.checked else "[ ]"
            
        synthetic_words.append(OCRWord(
            text=text,
            left=b.x,
            top=b.y,
            width=b.w,
            height=b.h,
            confidence=95.0,
            block_num=0,
            par_num=0,
            line_num=0,
            word_num=0,
        ))

    # Remove OCR words that overlap with checkbox zones (they're noise)
    filtered_words = []
    for w in words:
        in_checkbox = False
        for (zx1, zy1, zx2, zy2) in cb_zones:
            # Check if word center is inside a checkbox zone
            wcx = w.left + w.width // 2
            wcy = w.top + w.height // 2
            if zx1 <= wcx <= zx2 and zy1 <= wcy <= zy2:
                in_checkbox = True
                break
        if not in_checkbox:
            filtered_words.append(w)

    # Combine filtered words + synthetic checkbox words
    return filtered_words + synthetic_words


def render_layout_text(ocr_result: OCRResult) -> str:
    """
    Render OCR results as layout-preserving plain text.

    The algorithm:
    1. Inject checkbox markers ([X]/[ ]) at detected checkbox positions
    2. Group words into lines based on vertical proximity
    3. Estimate character width from word metrics
    4. For each line, place words at their correct horizontal position
       by padding with spaces
    5. Insert blank lines proportional to vertical gaps between text lines

    Returns a string where the text layout approximates the original document.
    """
    if not ocr_result.words and not ocr_result.checkboxes:
        return ""

    # Inject checkbox markers into the word list
    words = _inject_checkbox_words(list(ocr_result.words), ocr_result.checkboxes)

    if not words:
        return ""

    char_width = _estimate_char_width(words)
    line_height = _estimate_line_height(words)

    # Group words into text lines
    lines = _group_into_lines(words)

    if not lines:
        return ""

    output_lines: List[str] = []

    prev_line_bottom = None

    for line_words in lines:
        # Calculate the vertical center (average top) of this line
        line_top = min(w.top for w in line_words)
        line_bottom = max(w.bottom for w in line_words)

        # Insert blank lines based on vertical gap from previous line
        if prev_line_bottom is not None:
            gap = line_top - prev_line_bottom
            if gap > 0:
                # How many blank lines does this gap represent?
                blank_lines = int(gap / line_height)
                # Cap at a reasonable maximum to avoid excessive blanks
                blank_lines = min(blank_lines, 5)
                for _ in range(blank_lines):
                    output_lines.append("")

        # Build the text line with horizontal spacing
        line_str = _render_line(line_words, char_width)
        output_lines.append(line_str)

        prev_line_bottom = line_bottom

    return "\n".join(output_lines)


def _render_line(words: List[OCRWord], char_width: float) -> str:
    """
    Render a single line of words with proportional spacing.
    Words are placed at their correct horizontal position using spaces.
    """
    if not words:
        return ""

    result_chars: List[str] = []
    cursor = 0  # current character position

    for word in words:
        # Calculate the target character column for this word
        target_col = int(word.left / char_width)

        # Add spaces to reach the target column
        spaces_needed = max(target_col - cursor, 0)

        # Ensure at least one space between words (unless it's the first word)
        if cursor > 0 and spaces_needed == 0:
            spaces_needed = 1

        result_chars.append(" " * spaces_needed)
        result_chars.append(word.text)

        # Update cursor position
        cursor = target_col + len(word.text)

    return "".join(result_chars)


def render_json_output(ocr_result: OCRResult) -> dict:
    """
    Render OCR results as a structured JSON-compatible dictionary.
    Includes word positions, text content, confidence scores, and image metadata.
    Useful for feeding into AI analysis pipelines.
    """
    words = ocr_result.words
    lines = _group_into_lines(words)

    structured_lines = []
    for i, line_words in enumerate(lines):
        structured_lines.append({
            'line_number': i + 1,
            'text': " ".join(w.text for w in line_words),
            'words': [
                {
                    'text': w.text,
                    'bbox': {
                        'left': w.left,
                        'top': w.top,
                        'width': w.width,
                        'height': w.height,
                    },
                    'confidence': w.confidence,
                }
                for w in line_words
            ]
        })

    # Build checkbox data for JSON
    checkbox_data = []
    for cb in ocr_result.checkboxes:
        checkbox_data.append({
            'checked': cb.checked,
            'label': getattr(cb, 'label', 'checkbox'),
            'confidence': round(cb.confidence, 2),
            'bbox': {
                'left': cb.bbox.x,
                'top': cb.bbox.y,
                'width': cb.bbox.w,
                'height': cb.bbox.h,
            },
        })

    result = {
        'image': {
            'width': ocr_result.image_width,
            'height': ocr_result.image_height,
        },
        'statistics': {
            'total_words': ocr_result.word_count,
            'total_lines': len(structured_lines),
            'total_checkboxes': len(checkbox_data),
            'avg_confidence': (
                sum(w.confidence for w in words) / len(words) if words else 0
            ),
        },
        'lines': structured_lines,
    }

    if checkbox_data:
        result['checkboxes'] = checkbox_data

    return result
