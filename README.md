# UNSW Health Datathon

This repository is a Python workspace for exploring datathon data in notebooks and building reproducible analyses.

## Set up on Windows

Install Python 3.13, then run these commands in PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

If `python --version` does not report Python 3.13, use the full path to your Python 3.13 executable in the first command. For a standard per-user installation, that command is `& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv`.

Use the URL printed in the terminal to open JupyterLab. In VS Code, select `.venv\Scripts\python.exe` as your Python interpreter and notebook kernel.

## Organize your work

- Save notebooks in `notebooks/` and reusable Python scripts in `scripts/` as you create them.
- Keep datathon datasets in `data/` and generated figures or tables in `outputs/`. Both directories are ignored by Git.
- Clear notebook outputs before committing whenever they contain participant records or other restricted data.
