@echo off
chcp 65001
::set PYTHONUSERBASE=.\python\Lib\site-packages
::set PYTHONPATH=.\python\Lib\site-packages
::set PATH=%PATH%;.\python\Scripts
uv run python ServerApi.py --model-dir ".\model-base" --port 9880 --onnx-provider=DML
REM --predictor-cpu 
pause