@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PYTHON=%USERPROFILE%\anaconda3\python.exe"
if exist "%USERPROFILE%\miniconda3\python.exe" set "PYTHON=%USERPROFILE%\miniconda3\python.exe"
"%PYTHON%" scripts\start.py menu
pause
