"""
Dream OCR — Layout-Preserving Text Extraction from Images.

CLI tool that extracts text from images while preserving the original
spatial layout. Designed for QC/error detection AI pipelines.

Usage:
    dream_ocr.exe <image_or_folder> [more_paths...] [options]

Examples:
    dream_ocr.exe invoice.png
    dream_ocr.exe scan1.jpg scan2.jpg scan3.jpg
    dream_ocr.exe ./documents/
    dream_ocr.exe ./documents/ --output ./results/ --format json
"""

import argparse
import json
import os
import sys
import time

# --- Path setup for PyInstaller and development ---
# When running as a script (not bundled), add parent to path
if not getattr(sys, 'frozen', False):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    get_tesseract_path,
    discover_images,
    generate_output_path,
    print_banner,
)
from src.ocr_engine import extract_ocr_data
from src.layout_renderer import render_layout_text, render_json_output

# Configure pytesseract path before any OCR calls
import pytesseract
pytesseract.pytesseract.tesseract_cmd = get_tesseract_path()


def parse_args():
    parser = argparse.ArgumentParser(
        prog='dream_ocr',
        description='Dream OCR — Layout-Preserving Text Extraction from Images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  dream_ocr image.png                    Extract text from a single image
  dream_ocr scan1.jpg scan2.jpg          Process multiple images
  dream_ocr ./documents/                 Process all images in a folder
  dream_ocr ./docs/ -o ./output/ -f json Output structured JSON to a folder
        """,
    )

    parser.add_argument(
        'paths',
        nargs='*',
        help='Image file(s) or folder(s) to process. Folders are searched recursively.',
    )

    parser.add_argument(
        '-o', '--output',
        default=None,
        help='Output directory. Default: save alongside each input image.',
    )

    parser.add_argument(
        '-f', '--format',
        choices=['txt', 'json', 'both'],
        default='txt',
        help='Output format (default: txt). "both" generates .txt and .json.',
    )

    parser.add_argument(
        '-l', '--lang',
        default='eng',
        help='Tesseract language code (default: eng). Use "eng+fra" for multi-language.',
    )

    parser.add_argument(
        '-c', '--confidence',
        type=int,
        default=40,
        help='Minimum OCR confidence threshold 0-100 (default: 40).',
    )

    parser.add_argument(
        '--preprocess',
        action='store_true',
        help='Enable heavy image preprocessing (grayscale/threshold). For noisy scans.',
    )

    parser.add_argument(
        '--raw',
        action='store_true',
        help='Disable smart preprocessing (no content cropping, no checkbox detection, single OCR pass).',
    )

    parser.add_argument(
        '--psm',
        type=int,
        default=3,
        choices=range(0, 14),
        help='Tesseract page segmentation mode (default: 3 = auto). Use 6 for uniform blocks.',
    )

    return parser.parse_args()


def process_single_image(
    image_path: str,
    output_dir: str = None,
    output_format: str = 'txt',
    lang: str = 'eng',
    min_confidence: int = 40,
    preprocess: bool = False,
    psm: int = 3,
    smart_mode: bool = True,
) -> bool:
    """
    Process a single image: run OCR, render layout, save output.
    Returns True on success, False on failure.
    """
    filename = os.path.basename(image_path)

    try:
        # Run OCR
        ocr_result = extract_ocr_data(
            image_path=image_path,
            lang=lang,
            min_confidence=min_confidence,
            preprocess=preprocess,
            psm=psm,
            smart_mode=smart_mode,
        )

        if ocr_result.word_count == 0:
            print(f"  ⚠  No text detected in: {filename}")
            return True  # Not an error, just no text found

        # Build info string
        info_parts = [f"{ocr_result.word_count} words"]
        if ocr_result.checkboxes:
            checked = sum(1 for c in ocr_result.checkboxes if c.checked)
            total = len(ocr_result.checkboxes)
            info_parts.append(f"{checked}/{total} checkboxes checked")
        info_str = ", ".join(info_parts)

        # Generate and save text output
        if output_format in ('txt', 'both'):
            txt_path = generate_output_path(image_path, output_dir, '.txt')
            layout_text = render_layout_text(ocr_result)
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(layout_text)
            print(f"  ✓  {filename}  →  {os.path.basename(txt_path)}  ({info_str})")

        # Generate and save JSON output
        if output_format in ('json', 'both'):
            json_path = generate_output_path(image_path, output_dir, '.json')
            json_data = render_json_output(ocr_result)
            json_data['source_image'] = filename
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            if output_format == 'json':
                print(f"  ✓  {filename}  →  {os.path.basename(json_path)}  ({info_str})")

        return True

    except Exception as e:
        print(f"  ✗  FAILED: {filename}  — {e}")
        return False


def main():
    print_banner()

    args = parse_args()

    # Interactive mode: if no paths given (e.g. double-clicked the exe), prompt the user
    if not args.paths:
        print("  No images specified.\n")
        print("  Drag & drop an image or folder onto this window, or type the path below.")
        print("  (You can also use: dream_ocr.exe <image_or_folder> from the command line)\n")
        try:
            user_input = input("  Path: ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelled.")
            return

        if not user_input:
            print("\n  No path entered. Exiting.")
            input("\n  Press Enter to close...")
            return

        args.paths = [user_input]

    # Discover all images from provided paths
    print("  Scanning for images...")
    images = discover_images(args.paths)

    if not images:
        print("\n  ✗  No images found! Provide image files or a folder containing images.")
        if _is_interactive():
            input("\n  Press Enter to close...")
        sys.exit(1)

    print(f"\n  Processing {len(images)} image(s)...\n")

    # Process each image
    start_time = time.time()
    success_count = 0
    fail_count = 0

    for image_path in images:
        ok = process_single_image(
            image_path=image_path,
            output_dir=args.output,
            output_format=args.format,
            lang=args.lang,
            min_confidence=args.confidence,
            preprocess=args.preprocess,
            psm=args.psm,
            smart_mode=not args.raw,
        )
        if ok:
            success_count += 1
        else:
            fail_count += 1

    # Summary
    elapsed = time.time() - start_time
    print(f"\n  ══════════════════════════════════════")
    print(f"  Done in {elapsed:.1f}s  •  {success_count} succeeded  •  {fail_count} failed")
    print(f"  ══════════════════════════════════════\n")

    if _is_interactive():
        input("  Press Enter to close...")

    if fail_count > 0:
        sys.exit(1)


def _is_interactive() -> bool:
    """Check if the exe was likely launched by double-clicking (no parent console)."""
    # When launched from cmd/powershell, sys.stdin is connected
    # When double-clicked, Windows creates a transient console
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        process_list = (ctypes.c_ulong * 2)()
        count = kernel32.GetConsoleProcessList(process_list, 2)
        # If only 1 process attached to console, it was double-clicked
        return count <= 1
    except Exception:
        return False


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n  ✗  Unexpected error: {e}")
        input("\n  Press Enter to close...")
        sys.exit(1)
