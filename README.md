# Dynamic Rent Prediction Engine

Course project for Software Tools & Techniques for AI at IIT Gandhinagar. Group of 4.

The idea was simple: given a 13.9K record housing dataset across four cities (Mumbai, Pune, Delhi, Hisar), figure out the most efficient way to tune a Random Forest model — not just which hyperparameters work best, but which *search strategy* finds them fastest. Then wrap the whole thing in a Streamlit UI and ship it in Docker.

---

## What we built

### Hyperparameter Optimization Comparison

We compared three tuning strategies under a fixed 60-trial budget so the comparison is fair:

- **Grid Search** — exhaustive but predictable. Searched exactly 60 combinations from a predefined grid
- **Random Search** — samples randomly from the same space, also capped at 60 trials  
- **Bayesian Optimization (Optuna)** — learns from previous trials and focuses on promising regions

All three were tuning a `RandomForestRegressor` with 5-fold cross-validation on the training set. Every single trial was logged to **Trackio** so we could compare runs properly.

**Results:**
- Optuna (Bayesian): CV-MAE of **13,268** ← best
- Grid Search: **13,271**
- Random Search: **13,300**

The final model (Optuna's best config, retrained on full train set) hit a test-set MAE of **12,419**.

The gap between all three methods is honestly pretty small, which is an interesting finding in itself — Bayesian optimization isn't always dramatically better, it just gets there more reliably with fewer wasted trials.

### Streamlit App

Built a dashboard in `app.py` that loads the saved model and label encoders, auto-generates input fields for every feature in the dataset (dropdowns for categorical ones, number inputs for numerical ones), and returns a predicted rent on button click. No hardcoded fields — it reads the feature list directly from the saved model so it's robust to dataset changes.

### Docker

Containerized the Streamlit app so it runs anywhere without environment issues. Just build the image and bind port 8501.

```bash
docker build -t rent-app .
docker run -p 8501:8501 rent-app
# then open http://localhost:8501
```

---

## Repo structure

```
├── train.ipynb           # HPO comparison, trackio logging, final evaluation
├── app.py                # Streamlit prediction dashboard
├── Dockerfile
├── requirements.txt
├── Dataset/
│   ├── train.csv
│   └── test.csv
├── models/
│   └── encoders.pkl      # Label encoders for categorical features
│                         # (best_rf_model.pkl excluded — run train.ipynb to generate)
├── plots/
│   ├── trials_vs_error.png
│   └── optuna_hyperparameter_space.png
└── screenshots/
    ├── trackio_dashboard.png
    ├── docker_build.png
    ├── docker_ps.png
    └── streamlit_working.png
```

---

## Running it yourself

**Train the model**
```bash
pip install -r requirements.txt
jupyter notebook train.ipynb
```
Run all cells — this generates `models/best_rf_model.pkl` and the plots.

**Run the app locally**
```bash
streamlit run app.py
```

**Run with Docker**
```bash
docker build -t rent-app .
docker run -p 8501:8501 rent-app
```

---

## Tech

`scikit-learn` · `optuna` · `trackio` · `streamlit` · `pandas` · `Docker`

---

Manemoni Sumanjali — B.Tech AI, IIT Gandhinagar  
[LinkedIn](https://linkedin.com/in/manemoni-sumanjali) · [GitHub](https://github.com/suma2006)