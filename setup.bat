@echo off
echo ==========================================
echo Anaconda Installation targeted for ml_env
echo ==========================================

echo.
echo Activating Miniconda and ml_env...
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" ml_env

echo.
echo Installing required libraries...
call conda install -y pandas numpy requests scikit-learn matplotlib seaborn jupyter nbconvert
call pip install textblob nltk streamlit plotly google-generativeai python-dotenv

echo.
echo Installation completed successfully inside ml_env!
echo.
pause