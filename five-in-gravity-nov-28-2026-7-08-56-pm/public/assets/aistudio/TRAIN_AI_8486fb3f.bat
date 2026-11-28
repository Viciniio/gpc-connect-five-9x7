@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call :find_python
if not defined PYTHON_EXE (
  echo ERROR: Python 3 was not found.
  echo Install Python 3 or add python.exe to PATH.
  pause
  exit /b 1
)
echo.
echo Preparing optional native C++ sparring opponent...
"%PYTHON_EXE%" build_native_assets.py >nul 2>&1
call :find_gxx
if defined GXX_EXE (
  for %%I in ("%GXX_EXE%") do set "PATH=%%~dpI;%PATH%"
  "%GXX_EXE%" -O3 -DNDEBUG -std=c++17 -pipe gravity_native_engine.cpp -o gravity_native_engine.exe
  if errorlevel 1 (
    if exist gravity_native_engine.exe del /q gravity_native_engine.exe
    echo WARNING: native build failed; training uses Python sparring fallback.
  ) else (
    echo Native C++ sparring opponent is ready.
  )
) else (
  echo g++ not found; training will use Python sparring fallback.
)
set "GAMES=AUTO"
echo.
echo ============================================================
echo CONNECT-5 CONTINUOUS SELF-TRAINING
echo ============================================================
echo AUTO = train continuously until you press Ctrl+C.
echo The program saves its candidate, target network and random state.
echo Reopening this file resumes from the last checkpoint.
echo.
echo You may also enter a finite batch, for example 5000.
echo.
set /p GAMES=Training games [AUTO]:
if not defined GAMES set "GAMES=AUTO"
if /i "%GAMES%"=="AUTO" set "GAMES=0"
if /i "%GAMES%"=="CONTINUOUS" set "GAMES=0"
echo.
echo Training games: %GAMES%
echo Checkpoint interval: 25 games
echo Competitive league evaluation: every 1000 games
echo Champion protection: paired colours + confidence gate + style regression checks
echo Exploration increases automatically after repeated non-promotions.
echo Press Ctrl+C at any time to save safely and stop.
echo.
"%PYTHON_EXE%" train_ai.py --games %GAMES% --model models\gravity_ntuple.bin --league-every 1000 --report-every 100 --save-every 25 --eval-games 160 --epsilon 0.10 --alpha 0.0003
if errorlevel 1 (
  echo.
  echo TRAINING FAILED. The last completed checkpoint should remain available.
  pause
  exit /b 1
)
echo.
echo Training session finished or stopped safely.
echo The game still loads only the best accepted champion.
echo Restart RUN_GAME.bat to load a newly promoted champion.
echo Run ARENA.bat for a diagnostic evaluation.
pause
endlocal
exit /b 0
:find_python
set "PYTHON_EXE="
for %%P in (python.exe python3.exe) do (
  for /f "delims=" %%Q in ('where %%P 2^>nul') do if not defined PYTHON_EXE set "PYTHON_EXE=%%Q"
)
for %%D in ("%LocalAppData%\Python\pythoncore-3.15-64" "%LocalAppData%\Programs\Python\Python315" "%LocalAppData%\Programs\Python\Python314" "%LocalAppData%\Programs\Python\Python313" "%LocalAppData%\Programs\Python\Python312" "%LocalAppData%\Programs\Python\Python311" "%ProgramFiles%\Python315" "%ProgramFiles%\Python314" "%ProgramFiles%\Python313" "%ProgramFiles%\Python312" "%ProgramFiles%\Python311") do (
  if not defined PYTHON_EXE if exist "%%~D\python.exe" set "PYTHON_EXE=%%~D\python.exe"
)
goto :eof
:find_gxx
set "GXX_EXE="
for /f "delims=" %%Q in ('where g++.exe 2^>nul') do if not defined GXX_EXE set "GXX_EXE=%%Q"
for %%D in ("C:\msys64\ucrt64\bin" "C:\msys64\mingw64\bin" "%USERPROFILE%\msys64\ucrt64\bin" "%ProgramFiles%\msys64\ucrt64\bin" "%LocalAppData%\msys64\ucrt64\bin") do (
  if not defined GXX_EXE if exist "%%~D\g++.exe" set "GXX_EXE=%%~D\g++.exe"
)
goto :eof
