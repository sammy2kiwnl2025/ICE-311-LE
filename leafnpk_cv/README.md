# LeafNPK CV — Rice N, P, K Deficiency Detection (CNN trained from scratch)

A computer vision system that classifies a rice leaf photo as **nitrogen (N)**, **phosphorus (P)** or
**potassium (K)** deficient, using a small residual CNN trained **from scratch (no pretrained weights)**.
It shows a Grad-CAM heatmap of where the model looked, warns about bad photos, reports "uncertain"
below 60% confidence, and gives next steps with FPA fertilizer prices.

Computer Vision project · College of Information and Computing, University of Southeastern Philippines (USeP)

---

## What is in this folder

```
leafnpk_cv/
├── app.py                         Streamlit web app (the user interface)
├── npk_core.py                    Model loading, prediction + Grad-CAM, photo-quality checks
├── fertilizer_info.json           Symptoms, next steps, fertilizers, FPA prices, references
├── requirements.txt               Python packages the app needs
├── .streamlit/config.toml         App theme and upload limit
├── .gitignore
├── model/                         ← put leafnpk_cnn.keras and leafnpk_cnn_card.json here (Part A)
├── samples/                       ← put the sample leaf photos here (Part A)
└── notebook/
    ├── LeafNPK_CV_CustomCNN.ipynb Colab notebook that trains and evaluates the model
    └── splits.csv                 The train / validation / test split (same as the ML project)
```

The `model/` and `samples/` folders start empty. The notebook creates the files that go in them.

---

## Part A — Train the model in Google Colab (about 20–40 minutes)

*Skip Part A if you already ran the notebook and have `leafnpk_cnn.keras`, `leafnpk_cnn_card.json`
and the `samples/` folder in your Drive under `LeafNPK_CV/app/`.*

1. **Put the split file in Drive.** In Google Drive, open **My Drive**, create a folder named
   `LeafNPK_CV`, and upload `notebook/splits.csv` into it.
2. **Open the notebook.** Go to <https://colab.research.google.com>, choose **File → Upload notebook**,
   and select `notebook/LeafNPK_CV_CustomCNN.ipynb`.
3. **Turn on the GPU.** **Runtime → Change runtime type → T4 GPU → Save.**
4. **Run everything.** **Runtime → Run all.** When asked, allow access to Google Drive.
5. **Watch the training lines** in step 8. Each epoch should take a few seconds to about 15 seconds.
   If an epoch takes 100 seconds or more, the GPU is not on: stop, repeat step 3, and run again.
6. **When it finishes,** the last cell prints a summary. Your Drive now has:
   - `LeafNPK_CV/app/leafnpk_cnn.keras` — the trained model (about 5 MB)
   - `LeafNPK_CV/app/leafnpk_cnn_card.json` — scores, reliability, settings for the app
   - `LeafNPK_CV/app/samples/` — 6–8 test leaves for the app's "Try a sample leaf" option
   - `LeafNPK_CV/figures/` — training curves, confusion matrix, robustness chart, Grad-CAM examples
   - `LeafNPK_CV/*.csv` — test metrics per seed, robustness results, photo-check results
7. **Download** `leafnpk_cnn.keras`, `leafnpk_cnn_card.json` and the files inside `samples/`.
   Put the two model files in this project's `model/` folder and the photos in `samples/`.

**If Colab cannot download the dataset** (an error mentioning Kaggle or `kagglehub`): sign in at
<https://www.kaggle.com>, open **Settings → API → Create New Token**, then in Colab add two secrets
(key icon in the left bar) named `KAGGLE_USERNAME` and `KAGGLE_KEY` with the values from the token,
and run again.

---

## Part B — Run the app on your own computer (optional, to test before deploying)

You need Python 3.10–3.13 installed. (TensorFlow 2.21 does not support newer versions.)

1. Open a terminal in the `leafnpk_cv` folder.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install the packages (TensorFlow is large; this takes a few minutes):
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```
5. Your browser opens at `http://localhost:8501`. Upload a leaf photo or choose **Try a sample leaf**.
   The first prediction takes a few seconds while the model warms up; later ones take well under a second.

This local copy works without internet once installed, which makes it a good backup for the demo.

---

## Part C — Deploy online with GitHub and Streamlit Community Cloud (free)

### C1. Put the project on GitHub

1. Sign in at <https://github.com> (create a free account if needed).
2. Click **+ → New repository**. Name it, for example, `leafnpk-cv`. Choose **Public**.
   Do not add a README (this folder already has one). Click **Create repository**.
3. On the new repository page, click **uploading an existing file**.
4. Drag in the **contents** of the `leafnpk_cv` folder: `app.py`, `npk_core.py`,
   `fertilizer_info.json`, `requirements.txt`, `README.md`, and the folders `model/` and `samples/`.
   (Dragging whole folders works in Chrome and Edge. The model file is about 5 MB, well under
   GitHub's 25 MB upload limit.)
5. Click **Commit changes**.
6. **Add the hidden config file.** Browsers often skip folders that start with a dot, so create it by hand:
   **Add file → Create new file**, type the name `.streamlit/config.toml` (the `/` creates the folder),
   paste the contents of `.streamlit/config.toml` from this folder, and click **Commit changes**.
7. **Check the repository** looks like this:
   ```
   app.py
   npk_core.py
   fertilizer_info.json
   requirements.txt
   README.md
   .streamlit/config.toml
   model/leafnpk_cnn.keras
   model/leafnpk_cnn_card.json
   samples/<the sample photos>
   ```
   The model files may also sit next to `app.py` instead of in `model/`; the app looks in both places.

> **Important:** do **not** put the EfficientNet files (`efficientnetb0.keras`,
> `efficientnetb0_card.json`) in this repository. Those belong to the ADS app. The CV project must use
> the model trained from scratch.

### C2. Deploy on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with your GitHub account.
2. Click **Create app → Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `your-username/leafnpk-cv`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** a short name, for example `leafnpk-cv-usep`
4. Open **Advanced settings** and set **Python version** to **3.12**.
   *This step matters: the default may be newer, and TensorFlow 2.21 will not install on it.*
5. Click **Deploy**. The first build takes about 3–5 minutes while TensorFlow installs.
6. When the app opens, test it: choose **Try a sample leaf**, check that a prediction, a heatmap and the
   "analysed in … ms" line appear, and open the **Model & data** tab.

### C3. Keep it working for the evaluation

- **It sleeps when unused.** Community Cloud puts an app to sleep after 12 hours without visitors.
  Anyone can wake it with one click, but it takes a minute or two. Open the app yourself shortly
  before the panel and the video recording.
- **To update the app,** edit or re-upload files in the GitHub repository; the app redeploys automatically.
- **If it shows "over its resource limits",** open **Manage app → Reboot app** (bottom right of the app page).
- **If the build fails,** open **Manage app**, scroll up in the log to the first red error, and check that
  the Python version is 3.12. The Python version can only be changed by deleting the app and deploying again.

---

## Before you submit

- In `app.py`, update the `TEAM` line (near the top) with all three members' names.
- Update fertilizer prices if needed: copy the latest Region XI, Davao City and national rows from
  <https://fpa.da.gov.ph/weekly-prices/> into `fertilizer_info.json` (see the `meta` section for the date fields).
- The Google Drive submission needs: this source code (including `notebook/`), the paper as PDF, and
  the demo video.

---

## How it works (short version)

1. **Preprocessing:** fixes phone rotation (EXIF), converts to RGB, resizes to 224 × 224 —
   exactly the same steps used in training.
2. **Photo checks:** warns if the photo is overexposed, too dark, has no colour, or is too small.
3. **Model:** 4 residual blocks (32–256 filters), 1.22 M parameters, trained from random weights with
   flip, rotation, zoom, exposure, white-balance and contrast augmentation.
4. **Confidence gate:** below 0.60 the app says "uncertain".
5. **Grad-CAM:** heatmap from the last residual block (28 × 28) using the pre-softmax class score,
   computed in the same compiled pass as the prediction.
6. **Advice:** symptoms, next steps, FPA fertilizer prices and cost per kg of nutrient.

## Data and sources

- Dataset: Kaggle "Nutrient Deficiency Symptoms in Rice" (guy007), 1,156 RGB leaf images.
- Prices: Fertilizer and Pesticide Authority (FPA), weekly fertilizer prices.
- Agronomy: ATI (DA), IRRI Rice Knowledge Bank, PhilRice — full list in `fertilizer_info.json`.

## Limitations

- Only three classes: a healthy or diseased leaf is still labelled N, P or K.
- Fails on grayscale photos (the app warns about these).
- Trained on one public dataset; accuracy on local Davao field photos is not yet measured.
- A screening aid, not a replacement for soil testing or advice from the Municipal Agriculture Office.
