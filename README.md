# ✦ Dream OCR

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-312/)

**Dream OCR** is a high-precision, layout-preserving text extraction engine designed for technical auditing. It specializes in converting complex documents (Surveys, Medical Forms, Tables) into structured, machine-readable JSON that can be fed directly into AI auditors or data pipelines.

## 🚀 Key Features

- **Layout-Preserving Extraction**: Maintains the spatial relationship of text, checkboxes, and radio buttons.
- **Universal Input**: Processes **Images** (PNG, JPG), **Word Documents** (extracts embedded images), and **PDFs** (high-res page rendering).
- **UI Element Detection**: Algorithmic detection of Checkboxes and Radio Buttons with selection state sensing (`checked: true/false`).
- **AI-Independent**: Pure deterministic processing. The output is so reliable that visual AI models can audit the data without needing to "see" the original image.
- **Batch Processing**: Process hundreds of pages in minutes with progress tracking.
- **Premium GUI**: Modern, dark-mode interface built with `customtkinter`.

## 🛠️ Installation

### Prerequisites
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed on your system.
- Python 3.12+

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/dream-ocr.git
   cd "Dream OCR"
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Usage

### Running the GUI
```bash
python src/gui.py
```
Or simply run the standalone executable: `dist/DreamOCR_v1.0.exe`

### Running the CLI
```bash
python src/dream_ocr.py path/to/folder -f json
```

## 📂 Project Structure
- `src/`: Core source code.
  - `gui.py`: Premium CustomTkinter interface.
  - `ocr_engine.py`: Main processing logic.
  - `region_detector.py`: UI element and layout analysis.
  - `doc_exporter.py`: JSON/Text formatting and export logic.
- `dist/`: Standalone Windows executables.
- `requirements.txt`: Project dependencies.

## ⚖️ License
Distributed under the MIT License. See `LICENSE` for more information.

---
*Built for forensic data auditing and document integrity.*
