# SA-β-gal (Blue) Cell Counter — Streamlit App

A simple web app that counts total cells and SA-β-gal positive (blue) cells from brightfield images using OpenCV + watershed segmentation.

## Local Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Options

### 1) Streamlit Community Cloud (free)
1. Push this folder to a public GitHub repo.
2. Go to https://streamlit.io/cloud and "Deploy an app".
3. Point to `app.py`. Set Python version (e.g., 3.11) if needed.
4. Add secrets only if required (this app doesn't use any).

### 2) Hugging Face Spaces
1. Create a new Space → choose **Streamlit**.
2. Upload `app.py` and `requirements.txt`.
3. The app builds automatically.

### 3) Render (web service)
1. Create a new **Web Service** from your GitHub repo.
2. Runtime: Python, Build: `pip install -r requirements.txt`
3. Start: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Set `PORT` env var to `10000` (or default).