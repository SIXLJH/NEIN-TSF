@echo off
setlocal
python -u -B "%~dp0..\..\run.py" %*
exit /b %errorlevel%
