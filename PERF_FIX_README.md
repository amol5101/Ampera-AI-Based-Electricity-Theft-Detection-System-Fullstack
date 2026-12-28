# Ampera Full-Dataset Performance Fix (v1.1)

This patch keeps **all 42,372 meters (~163 MB SGCC CSV)** intact with zero sampling or dataset reduction while eliminating the slow HTTP payload, browser dropdown freeze, duplicate memory copy, and slow threshold slider.

## Files Included
- `api.py`
- `frontend/static/js/api.js`
- `frontend/static/js/charts.js`
- `frontend/static/js/main.js`
- `tests/test_api.py`

## Apply
1. Extract these files directly over your existing files inside:
   `C:\Users\amolc\Desktop\Full stack ETD\`
2. (Optional, recommended for ~4-6x faster CSV parsing) install PyArrow inside your active `.venv`:
   ```powershell
   pip install pyarrow
   ```
   `api.py` detects `pyarrow` automatically and falls back cleanly to Pandas' C parser if it isn't installed.
3. Run tests and start the server:
   ```powershell
   python -m unittest discover -s tests -v
   uvicorn api:app --reload --port 8000
   ```

The server terminal will now print exact step timings after each upload, e.g.:
`Scored 42372 meters (1034 days) from data set.csv | parse=...ms score=...ms agg=...ms total=...ms pyarrow=True`
