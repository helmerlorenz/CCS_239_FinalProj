# Optimum Finder: Newton-Raphson vs Fixed-Point Iteration

An interactive Streamlit app that finds the minimum or maximum of a function using two numerical methods, shows them side by side, explains each step, and produces a plain-language summary report with Excel export.

## What it does

- Accepts a formula (polynomials, `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `pi`) or polynomial coefficients
- Solves `f'(x) = 0` with **Newton-Raphson** and **Fixed-point iteration**
- Shows results, iteration tables, graphs, a step-by-step playback, comparison experiments, and a downloadable report
- Exports the iterations to Excel (`.xlsx`) or CSV

## Files

| File | Purpose |
|---|---|
| `optimum_finder_app.py` | The app |
| `requirements.txt` | Python packages needed (Streamlit, SymPy, Plotly, pandas, NumPy, openpyxl) |
| `.streamlit/config.toml` | Optional green theme (see below) |
| `README.md` | This guide |

## Requirements

- Python 3.9 or newer
- Internet access for the first install of the packages

## How to run

Open a terminal in the project folder (the one containing `optimum_finder_app.py` and `requirements.txt`).

### Windows

```
py -m pip install -r requirements.txt
py -m streamlit run optimum_finder_app.py
```

Always start the app with `py -m streamlit run ...` rather than plain `streamlit run ...`. This guarantees the app runs under the same Python that the packages were installed into.

If `py` is not available, use `python` instead:

```
python -m pip install -r requirements.txt
python -m streamlit run optimum_finder_app.py
```

### macOS / Linux

```
python3 -m pip install -r requirements.txt
python3 -m streamlit run optimum_finder_app.py
```

The app opens in your browser at `http://localhost:8501`. To stop it, press `Ctrl+C` in the terminal.

The first install can take a minute or two, because Streamlit brings in many dependencies. After that, only the second command is needed.

### Optional: green theme

The app is styled to be clean and green. To make the sliders, toggles and buttons match, create a folder named `.streamlit` next to `optimum_finder_app.py` and put `config.toml` inside it:

```
mkdir .streamlit
move config.toml .streamlit\config.toml        # Windows
mv config.toml .streamlit/config.toml           # macOS / Linux
```

Restart the app afterwards. Without this file everything still works; the widget accent colour is just Streamlit's default red.

### Optional: use a virtual environment

This keeps the packages separate from the rest of your computer.

```
py -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements.txt
python -m streamlit run optimum_finder_app.py
```

## Using the app

1. **Learn the basics:** read the short explanation and try the slope slider.
2. **Set up & run:** pick an example story or type your own function, set the interval, goal (minimum or maximum), starting guess, stride α, tolerance and maximum iterations. Results appear below.
3. **Watch it think:** step through each iteration, or press Play.
4. **Compare methods:** see which method is faster and how α and the starting point change the outcome.
5. **Summary report:** read the plain-language report and download it (HTML or Markdown) or the iteration data (Excel `.xlsx` or CSV).

### Excel export

Use **Download iterations as Excel (.xlsx)** on the Set up & run tab, or the Excel button on the Summary report tab. The workbook contains:

- a **Summary** sheet (settings, answers, bottom line)
- one sheet per method with the full iteration table and two charts (position and step size)
- a **Report** sheet with the written report

### Formula tips

- Use `^` for powers: `x^3 - 6x^2 + 9x + 1`
- Multiplication can be implied (`2x`) or explicit (`2*x`)
- Polynomial coefficients go from the highest power down: `1, -3, 0, 0, 2` means `x^4 - 3x^3 + 2`

## Troubleshooting

**`ModuleNotFoundError: No module named 'plotly'` (or `openpyxl`, or any other package)**
The packages were installed into a different Python than the one running the app. This is common on Windows when several Pythons are installed (for example the Python from python.org plus Anaconda/conda, shown as `(base)` in the terminal prompt).

The fix is to install and run with the same launcher:

```
py -m pip install -r requirements.txt
py -m streamlit run optimum_finder_app.py
```

To see which Python a command uses:

```
py -c "import sys; print(sys.executable)"
python -c "import sys; print(sys.executable)"
```

If the two paths differ, you have more than one Python. Pick one and use it for both the install and the run.

**`No module named streamlit`**
Streamlit has not been installed into that Python yet. Run `py -m pip install -r requirements.txt` (or `py -m pip install streamlit sympy plotly pandas numpy openpyxl`).

**`streamlit` is not recognized, or it starts the wrong Python**
Use `py -m streamlit run optimum_finder_app.py` instead of `streamlit run ...`.

**Running from VS Code**
The interpreter shown in the bottom-right corner must be the one you installed into (Ctrl+Shift+P, then "Python: Select Interpreter").

**The page does not open automatically**
Open `http://localhost:8501` in your browser.

**Port already in use**
Run on another port: `py -m streamlit run optimum_finder_app.py --server.port 8502`

**"f(x) is not defined at the starting guess"**
The function is not defined at x₀ (for example `log(x)` at a negative x). Choose a different starting guess.

**A method does not converge**
- Fixed-point: lower α, or raise the maximum iterations
- Newton-Raphson: start closer to a valley or hilltop shown on the graph

## Notes

Formulas typed into the app are evaluated on your computer. Use it locally or in class; do not host it on a public server.
