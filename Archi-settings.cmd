@echo off
rem Opens the Archi settings in your browser. Needs uv (winget install astral-sh.uv). Uses no Claude tokens.
cd /d "%~dp0"
uvx --python 3.12 --from "%~dp0servers\print_prep" archi-settings
