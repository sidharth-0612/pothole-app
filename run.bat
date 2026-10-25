@echo off
rem Starts Pothole Watch with your trained model. Put the weights at weights\v7.pt first.
set DETECTOR=yolo
set MODEL_PATH=weights\v7.pt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
