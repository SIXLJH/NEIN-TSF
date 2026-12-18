@echo off
setlocal
call "%~dp0run.bat" train ETTh1 --lookback 720 --horizons 96 --seeds 42 2025 2026 %*
exit /b %errorlevel%
