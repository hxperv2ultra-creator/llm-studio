@echo off
REM One-command start for Windows: double-click start.bat
REM First run creates a private Python environment (.venv) and installs everything.
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && (py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12")
if not defined PY where py >nul 2>nul && (py -3.11 -c "import sys" >nul 2>nul && set "PY=py -3.11")
if not defined PY where python >nul 2>nul && (python -c "import sys; sys.exit(0 if sys.version_info>=(3,9) else 1)" >nul 2>nul && set "PY=python")
if not defined PY (
  echo Python 3.9+ was not found. Install Python 3.12 from https://www.python.org/downloads/
  echo IMPORTANT: tick "Add python.exe to PATH" in the installer, then run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo ==^> Creating Python environment...
  %PY% -m venv .venv || (echo Failed to create the environment. & pause & exit /b 1)
)
set "VPY=.venv\Scripts\python.exe"

if exist ".venv\.installed" goto run
echo ==^> Installing app dependencies (first run only, may take a few minutes)...
"%VPY%" -m pip install --upgrade pip >nul
"%VPY%" -m pip install fastapi uvicorn psutil certifi || (echo Install failed. Check your internet connection. & pause & exit /b 1)
set "WHEELS=https://abetlen.github.io/llama-cpp-python/whl"
set "OK=0"
if "%LLM_APP_CPU_ONLY%"=="1" goto cpu
where nvidia-smi >nul 2>nul || goto cpu
echo ==^> NVIDIA GPU detected: trying the CUDA build of llama-cpp-python...
for %%C in (cu124 cu125 cu122 cu121) do (
  call :trycuda %%C
)
goto cpu
:trycuda
if "%OK%"=="1" exit /b 0
"%VPY%" -m pip install --only-binary=:all: llama-cpp-python --extra-index-url %WHEELS%/%1 >nul 2>nul && "%VPY%" -c "import llama_cpp" >nul 2>nul && (set "OK=1" & echo    Installed CUDA build %1 & exit /b 0)
"%VPY%" -m pip uninstall -y llama-cpp-python >nul 2>nul
exit /b 0
:cpu
if "%OK%"=="1" goto check
echo ==^> Installing llama-cpp-python (CPU build)...
"%VPY%" -m pip install --prefer-binary llama-cpp-python --extra-index-url %WHEELS%/cpu
:check
"%VPY%" -c "import llama_cpp" >nul 2>nul || (
  echo.
  echo !! llama-cpp-python could not be installed or loaded.
  echo    Most likely fix: install the "Microsoft Visual C++ Redistributable" ^(x64^) from
  echo    https://aka.ms/vs/17/release/vc_redist.x64.exe  then delete the .venv folder and run start.bat again.
  echo    The app will still open, but chatting is disabled until this is fixed.
  pause
)
echo done> ".venv\.installed"

:run
"%VPY%" run.py %*
pause
