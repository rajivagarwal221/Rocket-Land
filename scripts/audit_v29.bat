@echo off
REM Held-out audit (seeds 90000-90999, every simulated factor on):
REM classical guidance, then the trained neural network if one exists.
cd /d "%~dp0.."
set ARGS=--episodes 1000 --seed 90000 --difficulty 1 --delay 2 --jitter 1 --noise --dropout 0.005

echo === Classical guidance ===
.venv\Scripts\python.exe src\evaluate_v29.py %ARGS% --out logs\classical_heldout.csv

echo === Classical guidance, 4 m/s wind limit (windier episodes scrubbed) ===
.venv\Scripts\python.exe src\evaluate_v29.py %ARGS% --wind-limit 4 --out logs\classical_heldout_wind4.csv

echo === Classical guidance, 4 m/s wind limit, RTK position fix ===
.venv\Scripts\python.exe src\evaluate_v29.py %ARGS% --wind-limit 4 --nav rtk --out logs\classical_heldout_wind4_rtk.csv

if not exist models\master_v29_nn_best.pt (
    echo No trained neural network yet - run scripts\train_v29_nn.bat first.
    exit /b 0
)
echo === Neural network, 4 m/s wind limit, RTK position fix ===
.venv\Scripts\python.exe src\evaluate_v29.py %ARGS% --wind-limit 4 --nav rtk --nn models\master_v29_nn_best.pt --out logs\nn_heldout_wind4_rtk.csv

echo === Neural network, 4 m/s wind limit, GPS-grade ===
.venv\Scripts\python.exe src\evaluate_v29.py %ARGS% --wind-limit 4 --nn models\master_v29_nn_best.pt --out logs\nn_heldout_wind4.csv
