@echo off
setlocal
if exist "%LocalAppData%\Programs\Python\Launcher\py.exe" (
    "%LocalAppData%\Programs\Python\Launcher\py.exe" -3 -B "%~dp0huihui_api.py" %*
    goto :eof
)
"%SystemRoot%\System32\where.exe" py.exe >nul 2>nul
if errorlevel 1 goto use_python
py -3 -B "%~dp0huihui_api.py" %*
exit /b %errorlevel%
:use_python
python -B "%~dp0huihui_api.py" %*
exit /b %errorlevel%
