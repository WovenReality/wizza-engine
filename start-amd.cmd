@echo off
setlocal
cd /d "%~dp0"
rem Experimental AMD start. Usage:
rem   start-amd.cmd [mtp] [model folder or .gguf]
rem   mtp  turns on speculative drafting with the model's own MTP layer
rem Build the engine first with native-v2\build-amd.cmd
set "WIZZA_AMD_DRAFT="
set "DRAFT=--no-draft"
if /I "%~1"=="mtp" set "WIZZA_AMD_DRAFT=mtp"
if /I "%~1"=="mtp" set "DRAFT="
if /I "%~1"=="mtp" shift /1
set "MODEL=%~1"
if not defined MODEL set "MODEL=models\qwen4-35b-a3b-iq2-xs-atomic"
if not exist "bin\amd\wizza-engine.exe" (echo Build the AMD engine first: native-v2\build-amd.cmd & exit /b 1)
if not exist "%MODEL%" (echo Model not found: %MODEL% & exit /b 1)
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv || exit /b 1
".venv\Scripts\python.exe" -c "import jinja2, numpy, PIL, regex" >nul 2>nul || ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || exit /b 1
if defined WIZZA_AMD_DRAFT ".venv\Scripts\python.exe" -c "import gguf" >nul 2>nul || ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check gguf || exit /b 1
call "bin\amd\env.cmd"
set "WIZZA_BACKEND=hip"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" server\wizza_server.py --model "%MODEL%" %DRAFT%
exit /b %ERRORLEVEL%
