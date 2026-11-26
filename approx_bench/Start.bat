@echo off
rem -- Double-click starter for ApproxBench (compare shape approximation methods) --
rem Changes to the repository root and starts the app WITH a console, so all
rem output (prints, tracebacks, library banners) stays visible.
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m approx_bench %*
if errorlevel 1 pause
