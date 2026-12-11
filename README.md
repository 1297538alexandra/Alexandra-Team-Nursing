# Career Venture Lab — Pathway NUR-2 (Precalculus | Healthcare / Nursing | Advanced)

## Stage 1 Build
- `app.py`: Deterministic NUR-2 simulation engine, Precalculus Foundation/Applied/Advanced models, Save/Load JSON persistence, and fixture acceptance runner.
- `requirements.txt`: Python package dependencies.
- `sample_data/monthly_fixture.csv`: Official NUR handbook 3-month fixture.
- `tests/test_nur2.py`: Pytest acceptance suite.

## Local Setup & Testing
```bash
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

## Render Deployment Command
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```
