"""
Dream OCR — Document Exporter.
Generates human-readable .docx and AI-ready .json files from OCR results.
"""

import json
import os
from typing import Optional

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

from .ocr_engine import OCRResult
from .layout_renderer import render_layout_text, render_json_output


def export_batch_for_human(results: list[tuple[OCRResult, str]], output_path: str) -> str:
    """
    Export multiple OCR results into a single .docx file.
    Each image gets its own page.
    
    'results' is a list of (OCRResult, source_filename)
    """
    doc = Document()
    
    # --- Page setup ---
    section = doc.sections[0]
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    
    for i, (ocr_result, source_filename) in enumerate(results):
        if i > 0:
            doc.add_page_break()
            
        # --- Title ---
        title = doc.add_paragraph()
        title_run = title.add_run(f"OCR Result — {source_filename}")
        title_run.font.size = Pt(14)
        title_run.font.bold = True
        title_run.font.color.rgb = RGBColor(0x2D, 0x9C, 0xDB)
        title.space_after = Pt(4)
        
        # --- Stats ---
        stats = doc.add_paragraph()
        stats_run = stats.add_run(f"{ocr_result.word_count} words detected")
        if ocr_result.checkboxes:
            checked = sum(1 for c in ocr_result.checkboxes if c.checked)
            stats_run.text += f"  |  {checked}/{len(ocr_result.checkboxes)} checkboxes"
        stats_run.font.size = Pt(9)
        stats_run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
        
        # --- Content ---
        layout_text = render_layout_text(ocr_result)
        for line in layout_text.split("\n"):
            p = doc.add_paragraph()
            run = p.add_run(line if line else " ")
            run.font.name = "Courier New"
            run.font.size = Pt(9)
            p_format = p.paragraph_format
            p_format.space_before = Pt(0)
            p_format.space_after = Pt(0)
            p_format.line_spacing = Pt(11)

    if not output_path.lower().endswith('.docx'):
        output_path += '.docx'
    
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    doc.save(output_path)
    return output_path


def export_batch_for_ai(results: list[tuple[OCRResult, str]], output_path: str) -> str:
    """
    Export multiple OCR results into a single .json file.
    """
    batch_data = []
    for ocr_result, source_filename in results:
        data = render_json_output(ocr_result)
        data['source_image'] = source_filename
        batch_data.append(data)
    
    if not output_path.lower().endswith('.json'):
        output_path += '.json'
        
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({"batch_results": batch_data}, f, indent=2, ensure_ascii=False)
    
    return output_path


def export_for_human(result: OCRResult, output_path: str, source_filename: str) -> str:
    """Export a single OCR result to a .docx file."""
    return export_batch_for_human([(result, source_filename)], output_path)


def export_for_ai(result: OCRResult, output_path: str, source_filename: str) -> str:
    """Export a single OCR result to a .json file."""
    return export_batch_for_ai([(result, source_filename)], output_path)
