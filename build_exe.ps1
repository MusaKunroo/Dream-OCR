# Build script for Dream OCR

# 1. Build GUI (DreamOCR_v1.0.exe)
pyinstaller --noconfirm --onefile --windowed `
    --name "DreamOCR_v1.0" `
    --icon "src/resources/icon.ico" `
    --clean `
    --add-data "src;src" `
    --add-data "src/resources;src/resources" `
    "src/gui.py"

# 2. Build CLI (dream_ocr_cli.exe)
pyinstaller --noconfirm --onefile --console `
    --name "dream_ocr_cli" `
    --icon "src/resources/icon.ico" `
    --clean `
    --add-data "src;src" `
    "src/dream_ocr.py"

Write-Host "Build complete! Check the 'dist' folder."
