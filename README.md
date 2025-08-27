# House Price Prediction

Simple end-to-end house price prediction project using Python, scikit-learn and Gradio.

## Project structure
- `app.py` : Gradio web app
- `src/train.py` : training script (generates models/house_model.pkl)
- `src/predict.py` : generate predictions from data/test.csv -> data/predict.csv
- `notebooks/house-pricess.ipynb` : EDA and experiments

## Quick start (locally)
1. Create venv and activate:
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
2. Install deps: `pip install -r requirements.txt`
3. Train: `python src/train.py`
4. Run app: `python app.py` → open the Gradio link

## Notes
- Ignored `data/` and `models/` in `.gitignore`. If you want models included, remove them from `.gitignore` or use Git LFS.
