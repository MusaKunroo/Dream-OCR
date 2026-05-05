# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-05-05

### Added
- **Universal Document Support**: Added direct import for `.docx` (Word) and `.pdf` files.
- **Technical Branding**: Integrated professional engineering-focused logo and icon.
- **Enhanced Detection**: Implemented geometry-based circularity metrics to distinguish between Radio Buttons and Checkboxes.
- **Standalone Portability**: Optimized build script for PyInstaller with automated resource bundling.
- **Layout-Preserving Text**: Refined word-grouping logic to maintain column and row integrity.
- **Batch Export**: Added option to combine all results into a single comprehensive JSON file.

### Fixed
- Resolved Tesseract path resolution issues in frozen executables.
- Improved memory management during 100+ page batch runs.
