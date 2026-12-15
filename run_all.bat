@echo off
rem Runs every remaining experiment batch in order; finished runs are skipped, so this is safe to re-run.
cd /d %~dp0
set PY=.venv\Scripts\python.exe
for %%B in (baseline naft ablation) do (
  echo === %%B started %time% ===
  %PY% src\run_queue.py %%B
)
%PY% src\analyze.py > nul
%PY% src\explain.py --data hien --cond base --n 200
%PY% src\explain.py --data hien --cond naft0.5 --n 200
echo === ALL DONE %time% ===
