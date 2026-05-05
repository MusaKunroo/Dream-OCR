"""
Dream OCR — GUI Application.
Modern, aesthetic interface for layout-preserving OCR.
Built with customtkinter for a premium look and feel.
"""

import customtkinter as ctk
import os
import sys
import tempfile
import threading
import time
from tkinter import filedialog, StringVar, BooleanVar
from typing import List, Optional
from PIL import Image

# --- Path setup ---
if not getattr(sys, 'frozen', False):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import get_tesseract_path, discover_images
from src.ocr_engine import extract_ocr_data
from src.doc_exporter import export_for_human, export_for_ai, export_batch_for_human, export_batch_for_ai

import pytesseract
pytesseract.pytesseract.tesseract_cmd = get_tesseract_path()


def get_resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    return os.path.join(base_path, relative_path)


# ─── Color Palette ────────────────────────────────────────────────
BG_DARK       = "#0F1117"
BG_CARD       = "#1A1D27"
BG_INPUT      = "#252833"
ACCENT        = "#2D9CDB"
ACCENT_HOVER  = "#3DB8F5"
ACCENT_DIM    = "#1E6B96"
SUCCESS       = "#27AE60"
WARNING       = "#F2994A"
ERROR         = "#EB5757"
TEXT_PRIMARY  = "#F2F2F2"
TEXT_SECONDARY= "#8B8D97"
TEXT_MUTED    = "#5A5C66"
BORDER        = "#2A2D3A"


class DreamOCRApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # ─── Window Setup ─────────────────────────────────────────
        self.title("Dream OCR")
        self.geometry("820x680")
        self.minsize(720, 600)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.configure(fg_color=BG_DARK)

        # Icon
        try:
            icon_path = get_resource_path(os.path.join("src", "resources", "icon.ico"))
            if os.path.exists(icon_path):
                self.iconbitmap(icon_path)
        except Exception:
            pass

        # ─── State ────────────────────────────────────────────────
        self.image_paths: List[str] = []
        self.output_dir: Optional[str] = None
        self.is_processing = False

        # ─── Build UI ─────────────────────────────────────────────
        self._build_header()
        self._build_upload_section()
        self._build_output_section()
        self._build_mode_section()
        self._build_action_section()
        self._build_log_section()

        # Grid weights
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(5, weight=1)  # Log section expands

    # ─── HEADER ───────────────────────────────────────────────────
    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 4))
        header.grid_columnconfigure(1, weight=1)

        # Logo
        try:
            logo_path = get_resource_path(os.path.join("src", "resources", "logo.png"))
            if os.path.exists(logo_path):
                logo_img = ctk.CTkImage(
                    light_image=Image.open(logo_path),
                    dark_image=Image.open(logo_path),
                    size=(48, 48)
                )
                self.logo_label = ctk.CTkLabel(header, image=logo_img, text="")
                self.logo_label.grid(row=0, column=0, rowspan=2, padx=(0, 15))
        except Exception:
            pass

        title = ctk.CTkLabel(
            header,
            text="D R E A M   O C R",
            font=ctk.CTkFont(size=24, weight="bold"),
            text_color=ACCENT,
        )
        title.grid(row=0, column=1, sticky="w")

        subtitle = ctk.CTkLabel(
            header,
            text="Technical Integrity Audit & Data Extraction",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_SECONDARY,
        )
        subtitle.grid(row=1, column=1, sticky="w")

    # ─── UPLOAD SECTION ───────────────────────────────────────────
    def _build_upload_section(self):
        card = ctk.CTkFrame(self, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER)
        card.grid(row=1, column=0, sticky="ew", padx=24, pady=(12, 4))
        card.grid_columnconfigure(1, weight=1)

        # Label
        lbl = ctk.CTkLabel(card, text="INPUT", font=ctk.CTkFont(size=10, weight="bold"), text_color=TEXT_MUTED)
        lbl.grid(row=0, column=0, columnspan=4, sticky="w", padx=16, pady=(12, 4))

        # File count display
        self.file_count_var = StringVar(value="No images selected")
        self.file_count_label = ctk.CTkLabel(
            card, textvariable=self.file_count_var,
            font=ctk.CTkFont(size=13),
            text_color=TEXT_PRIMARY,
        )
        self.file_count_label.grid(row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 8))

        # Buttons row
        btn_frame = ctk.CTkFrame(card, fg_color="transparent")
        btn_frame.grid(row=2, column=0, columnspan=4, sticky="ew", padx=12, pady=(0, 12))

        btn_style = dict(
            height=34, corner_radius=8,
            font=ctk.CTkFont(size=12),
            fg_color=BG_INPUT, hover_color=BORDER,
            text_color=TEXT_PRIMARY, border_width=1, border_color=BORDER,
        )

        ctk.CTkButton(btn_frame, text="📄  One Image", command=self._pick_single, width=120, **btn_style).pack(side="left", padx=2)
        ctk.CTkButton(btn_frame, text="📑  Many Images", command=self._pick_multiple, width=130, **btn_style).pack(side="left", padx=2)
        ctk.CTkButton(btn_frame, text="📁  Folder", command=self._pick_folder, width=100, **btn_style).pack(side="left", padx=2)
        ctk.CTkButton(btn_frame, text="📝  Word", command=self._pick_docx, width=100,
                       fg_color=ACCENT_DIM, hover_color=ACCENT,
                       text_color="#FFFFFF", font=ctk.CTkFont(size=12, weight="bold"),
                       height=34, corner_radius=8, border_width=0).pack(side="left", padx=2)
        ctk.CTkButton(btn_frame, text="📕  PDF", command=self._pick_pdf, width=100,
                       fg_color="#D32F2F", hover_color="#F44336",
                       text_color="#FFFFFF", font=ctk.CTkFont(size=12, weight="bold"),
                       height=34, corner_radius=8, border_width=0).pack(side="left", padx=2)
        ctk.CTkButton(btn_frame, text="✕  Clear", command=self._clear_images, width=70,
                       fg_color="transparent", hover_color=BG_INPUT,
                       text_color=TEXT_MUTED, font=ctk.CTkFont(size=12),
                       height=34, corner_radius=8).pack(side="right", padx=2)

    # ─── OUTPUT SECTION ───────────────────────────────────────────
    def _build_output_section(self):
        card = ctk.CTkFrame(self, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER)
        card.grid(row=2, column=0, sticky="ew", padx=24, pady=(8, 4))
        card.grid_columnconfigure(1, weight=1)

        lbl = ctk.CTkLabel(card, text="OUTPUT FOLDER", font=ctk.CTkFont(size=10, weight="bold"), text_color=TEXT_MUTED)
        lbl.grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(12, 4))

        self.output_var = StringVar(value="Same as input image location")
        self.output_label = ctk.CTkLabel(
            card, textvariable=self.output_var,
            font=ctk.CTkFont(size=12),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self.output_label.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))

        btn_frame = ctk.CTkFrame(card, fg_color="transparent")
        btn_frame.grid(row=1, column=1, sticky="e", padx=12, pady=(0, 8))

        ctk.CTkButton(
            btn_frame, text="Choose Folder", command=self._pick_output_dir,
            width=130, height=30, corner_radius=8,
            font=ctk.CTkFont(size=11),
            fg_color=BG_INPUT, hover_color=BORDER,
            text_color=TEXT_PRIMARY, border_width=1, border_color=BORDER,
        ).pack(side="right")

    # ─── MODE SECTION ─────────────────────────────────────────────
    def _build_mode_section(self):
        card = ctk.CTkFrame(self, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER)
        card.grid(row=3, column=0, sticky="ew", padx=24, pady=(8, 4))

        lbl = ctk.CTkLabel(card, text="EXPORT FORMAT", font=ctk.CTkFont(size=10, weight="bold"), text_color=TEXT_MUTED)
        lbl.grid(row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(12, 4))

        self.mode_var = StringVar(value="human")

        modes = ctk.CTkFrame(card, fg_color="transparent")
        modes.grid(row=1, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 12))

        radio_style = dict(
            font=ctk.CTkFont(size=13),
            text_color=TEXT_PRIMARY,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            border_color=BORDER,
        )

        r1 = ctk.CTkRadioButton(modes, text="📝  For Human  (.docx)", variable=self.mode_var, value="human", **radio_style)
        r1.pack(side="left", padx=(8, 20))

        r2 = ctk.CTkRadioButton(modes, text="🤖  For AI  (.json)", variable=self.mode_var, value="ai", **radio_style)
        r2.pack(side="left", padx=(0, 20))

        r3 = ctk.CTkRadioButton(modes, text="📝 + 🤖  Both", variable=self.mode_var, value="both", **radio_style)
        r3.pack(side="left", padx=(0, 20))

        self.combine_var = BooleanVar(value=True)
        self.combine_cb = ctk.CTkCheckBox(
            modes, text="🔗  Combine Results into One File",
            variable=self.combine_var,
            font=ctk.CTkFont(size=12),
            text_color=TEXT_PRIMARY,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            border_color=BORDER,
        )
        self.combine_cb.pack(side="left", padx=(0, 8))

        # Description
        desc_frame = ctk.CTkFrame(card, fg_color="transparent")
        desc_frame.grid(row=2, column=0, columnspan=3, sticky="ew", padx=16, pady=(0, 12))

        ctk.CTkLabel(desc_frame, text="Human: Formatted Word document with preserved layout  |  AI: Structured JSON with bounding boxes & confidence",
                     font=ctk.CTkFont(size=10), text_color=TEXT_MUTED, wraplength=700, justify="left").pack(anchor="w")

    # ─── ACTION SECTION ───────────────────────────────────────────
    def _build_action_section(self):
        action = ctk.CTkFrame(self, fg_color="transparent")
        action.grid(row=4, column=0, sticky="ew", padx=24, pady=(8, 4))
        action.grid_columnconfigure(0, weight=1)

        # Progress bar
        self.progress = ctk.CTkProgressBar(action, height=6, corner_radius=3, fg_color=BG_INPUT, progress_color=ACCENT)
        self.progress.grid(row=0, column=0, sticky="ew", padx=0, pady=(0, 8))
        self.progress.set(0)

        # Status label + button
        bottom = ctk.CTkFrame(action, fg_color="transparent")
        bottom.grid(row=1, column=0, sticky="ew")
        bottom.grid_columnconfigure(0, weight=1)

        self.status_var = StringVar(value="Ready")
        self.status_label = ctk.CTkLabel(
            bottom, textvariable=self.status_var,
            font=ctk.CTkFont(size=12),
            text_color=TEXT_SECONDARY, anchor="w",
        )
        self.status_label.grid(row=0, column=0, sticky="w")

        self.convert_btn = ctk.CTkButton(
            bottom, text="▶  Convert", command=self._start_processing,
            width=160, height=40, corner_radius=10,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            text_color="#FFFFFF",
        )
        self.convert_btn.grid(row=0, column=1, sticky="e")

    # ─── LOG SECTION ──────────────────────────────────────────────
    def _build_log_section(self):
        card = ctk.CTkFrame(self, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER)
        card.grid(row=5, column=0, sticky="nsew", padx=24, pady=(8, 20))
        card.grid_rowconfigure(1, weight=1)
        card.grid_columnconfigure(0, weight=1)

        lbl = ctk.CTkLabel(card, text="LOG", font=ctk.CTkFont(size=10, weight="bold"), text_color=TEXT_MUTED)
        lbl.grid(row=0, column=0, sticky="w", padx=16, pady=(10, 2))

        self.log_box = ctk.CTkTextbox(
            card, font=ctk.CTkFont(family="Consolas", size=11),
            fg_color=BG_DARK, text_color=TEXT_SECONDARY,
            corner_radius=8, border_width=0,
            wrap="word", state="disabled",
        )
        self.log_box.grid(row=1, column=0, sticky="nsew", padx=12, pady=(2, 12))

    # ─── FILE PICKERS ─────────────────────────────────────────────
    def _pick_single(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.tiff *.tif *.bmp *.webp"), ("All", "*.*")],
        )
        if path:
            self.image_paths = [path]
            self._update_file_count()

    def _pick_multiple(self):
        paths = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.tiff *.tif *.bmp *.webp"), ("All", "*.*")],
        )
        if paths:
            self.image_paths = list(paths)
            self._update_file_count()

    def _pick_folder(self):
        folder = filedialog.askdirectory(title="Select folder with images")
        if folder:
            images = discover_images([folder])
            if images:
                self.image_paths = images
                self._update_file_count()
                self._log(f"Found {len(images)} images in: {folder}")
            else:
                self.image_paths = []
                self._update_file_count()
                self._log(f"⚠  No images found in: {folder}", color=WARNING)

    def _pick_docx(self):
        """Import a Word document — extract all embedded images and queue them for OCR."""
        path = filedialog.askopenfilename(
            title="Select a Word document",
            filetypes=[("Word Documents", "*.docx"), ("All", "*.*")],
        )
        if not path:
            return

        self._log(f"Extracting images from: {os.path.basename(path)}...")

        try:
            from docx import Document as DocxDocument
            from docx.opc.constants import RELATIONSHIP_TYPE as RT

            doc = DocxDocument(path)

            # Create a temp folder to hold extracted images
            temp_dir = tempfile.mkdtemp(prefix="dreamocr_docx_")
            self._docx_temp_dir = temp_dir  # keep reference for cleanup

            extracted = []
            img_index = 0
            for rel in doc.part.rels.values():
                if "image" in rel.reltype:
                    img_index += 1
                    img_data = rel.target_part.blob
                    # Determine extension from content type
                    content_type = rel.target_part.content_type
                    ext = '.png'
                    if 'jpeg' in content_type or 'jpg' in content_type:
                        ext = '.jpg'
                    elif 'gif' in content_type:
                        ext = '.gif'
                    elif 'bmp' in content_type:
                        ext = '.bmp'
                    elif 'tiff' in content_type:
                        ext = '.tiff'

                    img_path = os.path.join(temp_dir, f"Page_{img_index:03d}{ext}")
                    with open(img_path, 'wb') as f:
                        f.write(img_data)
                    extracted.append(img_path)

            if extracted:
                # Sort by name so pages are in order
                extracted.sort()
                self.image_paths = extracted
                self._update_file_count()
                self._log(f"✓  Extracted {len(extracted)} images from Word doc", color=SUCCESS)
            else:
                self._log(f"⚠  No embedded images found in: {os.path.basename(path)}", color=WARNING)

        except Exception as e:
            self._log(f"✗  Failed to read Word doc: {e}", color=ERROR)

    def _pick_pdf(self):
        """Import a PDF document — extract pages as high-res images for OCR."""
        path = filedialog.askopenfilename(
            title="Select a PDF document",
            filetypes=[("PDF Documents", "*.pdf"), ("All", "*.*")],
        )
        if not path:
            return

        self._log(f"Extracting pages from: {os.path.basename(path)}...")

        try:
            import fitz  # PyMuPDF

            doc = fitz.open(path)
            
            # Create a temp folder
            temp_dir = tempfile.mkdtemp(prefix="dreamocr_pdf_")
            self._pdf_temp_dir = temp_dir

            extracted = []
            for page_index in range(len(doc)):
                page = doc[page_index]
                
                # Higher zoom for better OCR (300 DPI)
                # Standard is 72 DPI, so 300/72 ≈ 4.16
                zoom = 4
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
                
                img_path = os.path.join(temp_dir, f"Page_{page_index+1:03d}.png")
                pix.save(img_path)
                extracted.append(img_path)

            if extracted:
                self.image_paths = extracted
                self._update_file_count()
                self._log(f"✓  Extracted {len(extracted)} pages from PDF", color=SUCCESS)
            else:
                self._log(f"⚠  No pages found in: {os.path.basename(path)}", color=WARNING)

            doc.close()

        except Exception as e:
            self._log(f"✗  Failed to read PDF: {e}", color=ERROR)

    def _pick_output_dir(self):
        folder = filedialog.askdirectory(title="Select output folder")
        if folder:
            self.output_dir = folder
            # Show shortened path
            display = folder if len(folder) < 50 else "..." + folder[-47:]
            self.output_var.set(display)

    def _clear_images(self):
        self.image_paths = []
        self._update_file_count()
        self._log("Cleared all images.")

    def _update_file_count(self):
        n = len(self.image_paths)
        if n == 0:
            self.file_count_var.set("No images selected")
            self.file_count_label.configure(text_color=TEXT_SECONDARY)
        elif n == 1:
            name = os.path.basename(self.image_paths[0])
            self.file_count_var.set(f"1 image: {name}")
            self.file_count_label.configure(text_color=TEXT_PRIMARY)
        else:
            self.file_count_var.set(f"{n} images selected")
            self.file_count_label.configure(text_color=TEXT_PRIMARY)

    # ─── PROCESSING ───────────────────────────────────────────────
    def _start_processing(self):
        if self.is_processing:
            return
        if not self.image_paths:
            self._log("⚠  No images selected. Use the buttons above to add images.", color=WARNING)
            return

        self.is_processing = True
        self.convert_btn.configure(state="disabled", text="Processing...", fg_color=ACCENT_DIM)
        self.progress.set(0)
        self.status_var.set("Processing...")

        # Run in background thread
        thread = threading.Thread(target=self._process_images, daemon=True)
        thread.start()

    def _process_images(self):
        mode = self.mode_var.get()
        combine = self.combine_var.get()
        total = len(self.image_paths)
        success_results = [] # list of (OCRResult, filename)
        fail = 0
        start = time.time()

        self._log(f"Starting OCR on {total} image(s)  —  mode: {mode}  —  combine: {combine}")
        self._log("─" * 60)

        for i, img_path in enumerate(self.image_paths):
            filename = os.path.basename(img_path)
            self._update_status(f"Processing {i+1}/{total}: {filename}")
            self._update_progress((i) / total)

            try:
                # Run OCR
                ocr_result = extract_ocr_data(
                    image_path=img_path,
                    lang='eng',
                    min_confidence=40,
                    preprocess=False,
                    psm=3,
                    smart_mode=True,
                )

                if ocr_result.word_count == 0:
                    self._log(f"  ⚠  {filename}  —  no text detected", color=WARNING)
                    # We still count it as processed
                    success_results.append((ocr_result, filename))
                    continue

                success_results.append((ocr_result, filename))
                
                info_parts = [f"{ocr_result.word_count} words"]
                if ocr_result.checkboxes:
                    checked = sum(1 for c in ocr_result.checkboxes if c.checked)
                    info_parts.append(f"{checked}/{len(ocr_result.checkboxes)} ☑")
                
                if not combine:
                    # Export individual files
                    base_name = os.path.splitext(filename)[0]
                    out_base = os.path.join(self.output_dir or os.path.dirname(img_path), base_name)
                    
                    if mode in ("human", "both"):
                        p = export_for_human(ocr_result, out_base + ".docx", filename)
                        self._log(f"  ✓  {filename}  →  {os.path.basename(p)}", color=SUCCESS)
                    if mode in ("ai", "both"):
                        p = export_for_ai(ocr_result, out_base + ".json", filename)
                        self._log(f"  ✓  {filename}  →  {os.path.basename(p)}", color=SUCCESS)
                else:
                    self._log(f"  ✓  {filename}  —  data extracted", color=SUCCESS)

            except Exception as e:
                self._log(f"  ✗  {filename}  —  {e}", color=ERROR)
                fail += 1

            self._update_progress((i + 1) / total)

        # Batch Export
        if combine and success_results:
            self._update_status("Combining results...")
            batch_name = "Combined_OCR_Results"
            out_base = os.path.join(self.output_dir or os.path.dirname(self.image_paths[0]), batch_name)
            
            try:
                if mode in ("human", "both"):
                    p = export_batch_for_human(success_results, out_base + ".docx")
                    self._log(f"📦  Combined Human Export: {os.path.basename(p)}", color=SUCCESS)
                if mode in ("ai", "both"):
                    p = export_batch_for_ai(success_results, out_base + ".json")
                    self._log(f"📦  Combined AI Export: {os.path.basename(p)}", color=SUCCESS)
            except Exception as e:
                self._log(f"  ✗  Batch export failed: {e}", color=ERROR)

        # Done
        elapsed = time.time() - start
        self._log("─" * 60)
        self._log(f"Done in {elapsed:.1f}s  •  {len(success_results)} succeeded  •  {fail} failed",
                  color=SUCCESS if fail == 0 else WARNING)

        out_loc = self.output_dir or "alongside input images"
        self._log(f"Output saved to: {out_loc}")

        self._update_status(f"Done — {len(success_results)}/{total} succeeded")
        self._update_progress(1.0)
        self.is_processing = False
        self.after(0, lambda: self.convert_btn.configure(state="normal", text="▶  Convert", fg_color=ACCENT))

    # ─── UI HELPERS ───────────────────────────────────────────────
    def _log(self, message: str, color: str = TEXT_SECONDARY):
        def _append():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", message + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.after(0, _append)

    def _update_status(self, text: str):
        self.after(0, lambda: self.status_var.set(text))

    def _update_progress(self, value: float):
        self.after(0, lambda: self.progress.set(min(value, 1.0)))


def main():
    app = DreamOCRApp()
    app.mainloop()


if __name__ == "__main__":
    main()
