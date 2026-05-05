"""
Dream OCR — Utility functions for file discovery and validation.
"""

import os
import sys
from pathlib import Path
from typing import List

# Fix Windows console encoding for Unicode output
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Supported image extensions
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp', '.gif'}


def get_tesseract_path() -> str:
    """
    Resolve the path to tesseract.exe.
    Handles both PyInstaller bundled mode and development mode.
    """
    possible_paths = []

    if getattr(sys, 'frozen', False):
        # Check bundled path first
        base_path = sys._MEIPASS
        possible_paths.append(os.path.join(base_path, 'tesseract', 'tesseract.exe'))
        # Set TESSDATA_PREFIX if bundled
        tessdata_bundled = os.path.join(base_path, 'tesseract', 'tessdata')
        if os.path.isdir(tessdata_bundled):
            os.environ['TESSDATA_PREFIX'] = tessdata_bundled

    # Always check common install locations as fallback
    common_paths = [
        r'C:\Program Files\Tesseract-OCR\tesseract.exe',
        r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        r'C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe'.format(os.getenv('USERNAME', '')),
    ]
    possible_paths.extend(common_paths)

    for p in possible_paths:
        if os.path.isfile(p):
            return p

    # Try PATH as last resort
    import shutil
    tess = shutil.which('tesseract')
    if tess:
        return tess

    raise FileNotFoundError(
        "Tesseract not found! Install from: https://github.com/UB-Mannheim/tesseract/wiki\n"
        "Or set TESSERACT_CMD environment variable to the path of tesseract.exe"
    )


def is_image_file(filepath: str) -> bool:
    """Check if a file has a supported image extension."""
    return Path(filepath).suffix.lower() in IMAGE_EXTENSIONS


def discover_images(paths: List[str]) -> List[str]:
    """
    Given a list of paths (files or directories), discover all image files.
    Directories are searched recursively.
    Returns a sorted list of absolute image file paths.
    """
    images = []

    for path in paths:
        p = Path(path).resolve()

        if p.is_file():
            if is_image_file(str(p)):
                images.append(str(p))
            else:
                print(f"  [SKIP] Not a supported image format: {p.name}")
        elif p.is_dir():
            # Recursively find all images in the directory
            found = 0
            for root, dirs, files in os.walk(p):
                # Skip hidden directories
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                for f in sorted(files):
                    fp = os.path.join(root, f)
                    if is_image_file(fp):
                        images.append(fp)
                        found += 1
            if found == 0:
                print(f"  [WARN] No images found in directory: {p}")
            else:
                print(f"  [INFO] Found {found} image(s) in: {p}")
        else:
            print(f"  [WARN] Path does not exist: {path}")

    # Remove duplicates, preserve order
    seen = set()
    unique = []
    for img in images:
        if img not in seen:
            seen.add(img)
            unique.append(img)

    return unique


def generate_output_path(image_path: str, output_dir: str = None, extension: str = '.txt') -> str:
    """
    Generate the output file path for a given image.
    If output_dir is None, the output goes next to the original image.
    """
    img = Path(image_path)
    out_name = img.stem + extension

    if output_dir:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return str(out_dir / out_name)
    else:
        return str(img.parent / out_name)


def print_banner():
    """Print the Dream OCR startup banner."""
    banner = r"""
  ╔══════════════════════════════════════════╗
  ║         ✦  D R E A M   O C R  ✦         ║
  ║     Layout-Preserving Text Extraction    ║
  ╚══════════════════════════════════════════╝
"""
    print(banner)
