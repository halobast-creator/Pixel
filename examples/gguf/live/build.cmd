@echo off
setlocal
if "%~3"=="" goto usage
if not exist "%~1\llama.h" goto usage
if not exist "%~2\ggml.h" goto usage
if not exist "%~3" mkdir "%~3"
if not exist "%~3\tmp" mkdir "%~3\tmp"
set "TMP=%~f3\tmp"
set "TEMP=%~f3\tmp"
cl /nologo /EHsc /std:c++17 /MD /O2 /DNOMINMAX /I"%~f1" /I"%~f2" "%~dp0live-target.cpp" /Fo"%~f3\live-target.obj" /Fe"%~f3\live-target.exe"
exit /b %errorlevel%
:usage
echo Usage: build.cmd LLAMA_INCLUDE_DIR GGML_INCLUDE_DIR OUTPUT_DIR 1>&2
exit /b 2
