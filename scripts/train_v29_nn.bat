@echo off
REM Train the V29 neural-network policy by imitation (DAgger) on every
REM code-only simulated parameter. Re-running RESUMES; "fresh" starts over.
REM   scripts\train_v29_nn.bat         resume (or start)
REM   scripts\train_v29_nn.bat fresh   discard the saved run and start over
REM Outputs: models\master_v29_nn_best.pt, logs\v29_nn_eval.jsonl
cd /d "%~dp0.."
set V29_ITERS=40
set V29_EPISODES=600
set V29_FRESH=0
if /i "%~1"=="fresh" set V29_FRESH=1
.venv\Scripts\python.exe src\train_v29_imitation.py
