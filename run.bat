@echo off
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo.
echo Installing packages if missing...
pip install numpy matplotlib networkx scipy qiskit qiskit-aer pennylane cirq qutip --quiet
echo.
echo Running project...
python main.py
pause