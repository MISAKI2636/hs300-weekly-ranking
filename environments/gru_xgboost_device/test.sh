#!/bin/bash
set -e

if [ ! -f model/gru_model.pth ] || [ ! -f model/xgb_models.pkl ] || [ ! -f model/scaler.pkl ] || [ ! -f model/train_metadata.pkl ]; then
  echo ">>> [Test] Missing model artifacts, training first..."
  python code/src/train.py
fi

python code/src/predict.py
