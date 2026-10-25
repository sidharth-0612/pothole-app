#!/usr/bin/env bash
# Starts Pothole Watch with your trained model. Put the weights at weights/v7.pt first.
# For a pipeline test without the model:  DETECTOR=mock ./run.sh
export DETECTOR="${DETECTOR:-yolo}"
export MODEL_PATH="${MODEL_PATH:-weights/v7.pt}"
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
