# Optimum Finder: Newton-Raphson vs Fixed-Point Iteration

An interactive Streamlit app that finds the minimum or maximum of a function using two numerical methods, shows them side by side, explains each step, and produces a plain-language summary report.

## What it does

- Accepts a formula (polynomials, `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `pi`) or polynomial coefficients
- Solves `f'(x) = 0` with **Newton-Raphson** and **Fixed-point iteration**
- Shows results, iteration tables, graphs, a step-by-step playback, comparison experiments, and a downloadable report

## Files

| File | Purpose |
|---|---|
| `optimum_finder_app.py` | The app |
| `requirements.txt` | Python packages needed |
| `README.md` | This guide |

## Requirements

- Python 3.9 or newer (check with `python --version`)
- Internet access for the first install of the packages

## How to run

Open a terminal in the project folder (the one containing `optimum_finder_app.py`).

### Windows

```
python -m pip install -r requirements.txt
python -m streamlit run optimum_finder_app.py
```

If `python` is not found, use `py` instead:

```
py -m pip install -r requirements.txt
py -m streamlit run optimum_finder_app.py
```

### macOS / Linux

```
python3 -m pip install -r requirements.txt
python3 -m streamlit run optimum_finder_app.py
```

The app opens in your browser at `http://localhost:8501`. To stop it, press `Ctrl+C` in the terminal.

### Optional: use a virtual environment

This keeps the packages separate from the rest of your computer.

```
python -m venv .venv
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
5. **Summary report:** read the plain-language report and download it (HTML or Markdown) or the iteration data (CSV).

### Formula tips

- Use `^` for powers: `x^3 - 6x^2 + 9x + 1`
- Multiplication can be implied (`2x`) or explicit (`2*x`)
- Polynomial coefficients go from the highest power down: `1, -3, 0, 0, 2` means `x^4 - 3x^3 + 2`

## Troubleshooting

**`ModuleNotFoundError: No module named 'plotly'` (or another package)**
The packages were installed into a different Python than the one running the app. Always use `python -m pip` and `python -m streamlit`, so both use the same Python. To check which Python you are using:

```
python -c "import sys; print(sys.executable)"
```

In VS Code, the interpreter shown in the bottom-right corner must be the one you installed into (Ctrl+Shift+P, then "Python: Select Interpreter").

**`streamlit` is not recognized**
Use `python -m streamlit run optimum_finder_app.py` instead of `streamlit run ...`.

**The page does not open automatically**
Open `http://localhost:8501` in your browser.

**Port already in use**
Run on another port: `python -m streamlit run optimum_finder_app.py --server.port 8502`

**"f(x) is not defined at the starting guess"**
The function is not defined at x₀ (for example `log(x)` at a negative x). Choose a different starting guess.

**A method does not converge**
- Fixed-point: lower α, or raise the maximum iterations
- Newton-Raphson: start closer to a valley or hilltop shown on the graph

## Notes

Formulas typed into the app are evaluated on your computer. Use it locally or in class; do not host it on a public server.
