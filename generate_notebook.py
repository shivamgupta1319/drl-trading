import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

nb.cells.append(nbf.v4.new_markdown_cell("""\
# DRL Trading System - Colab Training
This notebook is designed to run the DRL Trading System training on Google Colab with GPU acceleration.
"""))

nb.cells.append(nbf.v4.new_code_cell("""\
# Check GPU availability
!nvidia-smi
"""))

nb.cells.append(nbf.v4.new_code_cell("""\
# Clone the repository (Replace with your actual repo URL if you have pushed it to GitHub)
# !git clone https://github.com/your-username/drl-trading.git
# %cd drl-trading

# If you uploaded the folder manually as a zip:
# !unzip drl-trading.zip
# %cd drl-trading
"""))

nb.cells.append(nbf.v4.new_code_cell("""\
# Install dependencies
!pip install yfinance pandas numpy pandas-ta-classic gymnasium stable-baselines3[extra] torch tensorboard apscheduler matplotlib plotly rich pytz
"""))

nb.cells.append(nbf.v4.new_code_cell("""\
# Download data and process technical indicators
!python scripts/download_data.py
"""))

nb.cells.append(nbf.v4.new_code_cell("""\
# Load Tensorboard to monitor training progress
%load_ext tensorboard
%tensorboard --logdir logs/
"""))

nb.cells.append(nbf.v4.new_code_cell("""\
# Train the PPO agent
# Adjust the timesteps depending on your available time and Colab limits.
!python scripts/train.py --algo ppo --timesteps 1000000
"""))

nb.cells.append(nbf.v4.new_code_cell("""\
# Generate performance report
!python scripts/report.py
"""))

Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/02_train_agent.ipynb")
