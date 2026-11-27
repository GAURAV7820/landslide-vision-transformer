#!/bin/bash
# Script to launch the LandslideVision interactive prototype dashboard
cd "$(dirname "$0")/.."
echo "Starting LandslideVision Streamlit Dashboard with PyTorch and Real Satellite Data..."
if [ -f "./.venv/bin/streamlit" ]; then
    ./.venv/bin/streamlit run dashboard/app.py
else
    streamlit run dashboard/app.py
fi

