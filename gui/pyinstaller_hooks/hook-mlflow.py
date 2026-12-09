"""Alembic loads MLflow migrations from real Python files in the installed app."""
from PyInstaller.utils.hooks import collect_data_files

datas = collect_data_files("mlflow", include_py_files=True, includes=["store/db_migrations/**/*"])
