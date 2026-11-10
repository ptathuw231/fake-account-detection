@echo off
cd /d "%~dp0.."
".venv\Scripts\streamlit.exe" run "%~dp0app.py" --theme.base dark --theme.primaryColor "#8b5cf6" --theme.backgroundColor "#0b1020" --theme.secondaryBackgroundColor "#18223b" --theme.textColor "#e2e8f0"
