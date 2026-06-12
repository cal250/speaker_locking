# Activity 1: enroll the main speaker (interactive; needs USB camera).
# Capture 15+ samples, then press s to save.
# Alternative (from photos): python scripts/enroll_from_folder.py --name Speaker --images path\to\photos
Set-Location $PSScriptRoot\..
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -m src.enroll
