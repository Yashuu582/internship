# A Comprehensive Measure of Well-Being — HDI Prediction using Machine Learning

A machine learning project that predicts a country's **Human Development
Index (HDI)** classification — **Very High**, **High**, **Medium**, or
**Low** — from four core UNDP indicators: life expectancy, mean years of
schooling, expected years of schooling, and GNI per capita (PPP). The
trained model is served through a Flask web application.

> The Human Development Index (HDI) is a statistical composite index of
> life expectancy, education, and per-capita income indicators, used to
> rank countries into four tiers of human development. It was developed
> to emphasize that people and their capabilities — not economic growth
> alone — should be the primary measure of a country's development.

## Scenarios

| # | Scenario | Example Input | Expected Output |
|---|----------|----------------|------------------|
| 1 | **Predicting Very High Human Development** | High life expectancy, strong schooling, high GNI per capita | `Very High` |
| 2 | **Identifying Development Gaps in Emerging Economies** | Moderate values across all indicators | `Medium` |
| 3 | **Assessing Countries Requiring Development Intervention** | Low life expectancy, limited education, low GNI per capita | `Low` |

Each scenario is available as a one-click preset button on the web app's home page.

---

## Entity-Relationship Diagram

```mermaid
erDiagram
    COUNTRY_RECORD {
        string country_id PK
        float  life_expectancy
        float  mean_years_schooling
        float  expected_years_schooling
        float  gni_per_capita
        float  hdi_score
        string hdi_category
    }

    PREDICTION_REQUEST {
        string request_id PK
        float  life_expectancy
        float  mean_years_schooling
        float  expected_years_schooling
        float  gni_per_capita
        string country_id FK
    }

    PREDICTION_RESULT {
        string result_id PK
        string request_id FK
        string predicted_category
        float  confidence_score
        datetime predicted_at
    }

    TRAINED_MODEL {
        string model_id PK
        string algorithm
        float  test_accuracy
        string scaler_ref
        string encoder_ref
        datetime trained_at
    }

    COUNTRY_RECORD ||--o{ PREDICTION_REQUEST : "used to test / generate"
    PREDICTION_REQUEST ||--|| PREDICTION_RESULT : "produces"
    TRAINED_MODEL ||--o{ PREDICTION_RESULT : "generates"
```

*(Renders automatically in GitHub's README preview.)*

---

## Project Flow

```mermaid
flowchart TD
    A[Epic 1: Environment Setup & Package Installation] --> B[Epic 2: Import Required Libraries]
    B --> C[Epic 3: Dataset Download & Understanding]
    C --> D[Epic 4: Data Preprocessing & Label Encoding]
    D --> E[Epic 5: Train/Test Split]
    E --> F[Epic 6: Fitting the Model]
    F --> G[Epic 7: Saving the Model]
    G --> H[Epic 8: Building the Flask Web Application]
    H --> I[User enters indicators in browser]
    I --> J[Flask loads saved model + scaler + encoder]
    J --> K[Model predicts HDI category]
    K --> L[Result rendered: Very High / High / Medium / Low]
```

---

## Pre-requisites

- Python 3.9+
- pip
- Basic familiarity with scikit-learn and Flask
- (Optional) virtualenv / conda for an isolated environment

---

## Repository Structure

```
hdi_project/
├── data/
│   └── hdi_dataset.csv          # Epic 3 output
├── model/
│   ├── hdi_model.pkl            # Epic 7 output — trained classifier
│   ├── scaler.pkl               # Epic 7 output — fitted StandardScaler
│   └── label_encoder.pkl        # Epic 7 output — fitted LabelEncoder
├── templates/
│   ├── index.html               # input form (Epic 8)
│   └── result.html              # prediction result page (Epic 8)
├── static/
│   └── style.css
├── generate_dataset.py          # Epic 3
├── train_model.py               # Epics 4–7
├── app.py                       # Epic 8 (Flask entry point)
├── requirements.txt
└── README.md
```

---

## Epics

### Epic 1: Environment Setup and Package Installation
```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Epic 2: Importing Required Libraries
Core libraries used: `numpy`, `pandas`, `scikit-learn`, `flask`, `joblib`,
`matplotlib`, `seaborn` (imports live at the top of `generate_dataset.py`,
`train_model.py`, and `app.py`).

### Epic 3: Dataset Download and Understanding
`generate_dataset.py` builds a realistic, UNDP-methodology-consistent
dataset of 800 synthetic country-year records — life expectancy, mean and
expected years of schooling, and GNI per capita — then computes the true
HDI score as UNDP does:

```
LEI = (life_expectancy - 20) / (85 - 20)
EI  = mean( mean_years_schooling / 15 , expected_years_schooling / 18 )
II  = ( ln(GNI) - ln(100) ) / ( ln(75000) - ln(100) )
HDI = (LEI × EI × II) ^ (1/3)
```

Countries are bucketed into tiers using the official UNDP thresholds
(Very High ≥ 0.800, High ≥ 0.700, Medium ≥ 0.550, Low < 0.550).

```bash
python3 generate_dataset.py
```

### Epic 4: Data Preprocessing and Label Encoding
`train_model.py` checks for missing values, selects the four feature
columns, encodes the `hdi_category` target with a fixed-order
`LabelEncoder` (`Low < Medium < High < Very High`), and standardizes
features with `StandardScaler`.

### Epic 5: Dividing the Model into Train and Test Data
An 80/20 stratified `train_test_split` (`random_state=42`) keeps class
proportions balanced between train and test sets.

### Epic 6: Fitting the Model
A `RandomForestClassifier` (300 trees, max depth 8, balanced class
weights) is trained on the scaled training data. On the held-out test
set this reaches **~96% accuracy** with strong precision/recall across
all four tiers (see console output of `train_model.py`).

### Epic 7: Saving the Model
The trained model, scaler, and label encoder are persisted with `joblib`
into `model/hdi_model.pkl`, `model/scaler.pkl`, `model/label_encoder.pkl`
so the Flask app can load them without retraining.

### Epic 8: Building the Flask Web Application
`app.py` exposes two routes:
- `GET /` — indicator input form with one-click Scenario 1/2/3 presets
- `POST /predict` — validates input, scales it, runs the loaded model,
  and renders the predicted tier with a confidence score

Run it locally:
```bash
python3 app.py
```
Then open **http://127.0.0.1:5000** in your browser.

---

## Conclusion

This project shows how a country's development can be summarized from
raw health, education, and income statistics into a single, interpretable
tier using a supervised machine learning model — turning the UNDP's HDI
methodology into an interactive tool that governments, researchers, and
policymakers could use to quickly assess a country's standing and
identify areas for intervention.

---

## How to Push This to Your Own GitHub Repository

```bash
cd hdi_project
git init
git add .
git commit -m "Initial commit: HDI prediction ML project (Epics 1-8)"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

After pushing, your project's GitHub link will be:
`https://github.com/<your-username>/<your-repo-name>`

## How to Get a Live Demo Link

The Flask app above runs locally. To get a public demo URL, deploy it
(free tiers available) on any of:
- **Render** — https://render.com (Web Service → connect your GitHub repo)
- **Railway** — https://railway.app
- **PythonAnywhere** — https://www.pythonanywhere.com
- **Hugging Face Spaces** (Docker/Gradio-Flask template) — https://huggingface.co/spaces

All four can build directly from the GitHub repo created above.
