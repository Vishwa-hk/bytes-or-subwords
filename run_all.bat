@echo off
rem Runs every remaining experiment in order. Finished runs are skipped, so this is safe to stop and re-run.
rem main runs twice: the second pass only retries runs that failed.
cd /d %~dp0
set PY=.venv\Scripts\python.exe
for %%B in (lrsearch main ablation main) do (
  echo === %%B started %time% ===
  %PY% src\run_queue.py %%B
)
echo === ALL DONE ===
