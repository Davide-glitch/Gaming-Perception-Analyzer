@echo off
echo Activating ml_env...
call conda activate ml_env

echo Running Data Pipeline...
python Data_Pipeline.py

echo Executing Machine Learning Notebook...
jupyter nbconvert --execute --inplace Main_Analysis.ipynb

echo Launching Dashboard...
streamlit run app.py

pause