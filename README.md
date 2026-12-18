# RAP–RAS Performance-Integrated LCA Designer

A web app for the framework in *Performance-Integrated Life-Cycle Assessment of RAP–RAS Asphalt Mixtures: A Physics-Informed
GenAI and Probabilistic ML Framework* (Abbas, Kumar and Nehdi, under review). Enter a RAP–RAS mixture and get:

* **Predict** – the dynamic modulus |E\*| on the AASHTO T 378 temperature–frequency grid, the Hamburg rut depth and the
  cradle-to-site GWP (A1–A4, by stage), each with its predictive distribution from PI-Engression (TSTR);
  the probability of meeting each performance criterion and all three together, with a pass/fail verdict;
* **Optimize** – a chance-constrained NSGA-III search over RAP and RAS contents, RAS type, binder grade, binder content and
  production for the entered gradation, the probabilistic Pareto front and a TOPSIS recommendation;
* **Redesign** – the closest change to the entered mixture that lowers GWP by a chosen percentage without lowering its
  reliability;
* engineering input checks (gradation, NMAS, volumetrics, recycled binder ratio, production temperature) and an
  applicability-domain warning for inputs outside the database.

## How it is published

`index.html` runs the whole app **inside the visitor's browser** (Streamlit compiled to WebAssembly with
[stlite](https://github.com/whitphx/stlite)). There is no server, so the app cannot go to sleep or run out of free hours,
and inputs never leave the visitor's computer. Every push to `main` runs `.github/workflows/build.yml`, which publishes the
site on GitHub Pages in about a minute (*Actions → Publish the app → Run workflow* republishes it by hand).

**One-time setup:** *Settings → Pages → Build and deployment → Source: GitHub Actions*.

The first visit takes 30–60 s while Python loads; the optimisation takes about 30–90 s in the browser.

## Folder contents

| Path | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `pilcacore/physics.py` | Binder viscosity, Witczak 1-37A, rutting power law, A1–A4 GWP, Hirsch limit |
| `pilcacore/engine.py` | PI-Engression models in NumPy, covariates, input checks, reliability evaluation |
| `pilcacore/design.py` | Chance-constrained NSGA-III, TOPSIS, counterfactual redesign |
| `models/E.npz`, `RD.npz`, `GWP.npz` | Network weights and scaling of the three trained models |
| `models/meta.json` | Category levels, physics constants, input ranges and applicability-domain statistics |
| `index.html`, `.nojekyll` | Browser version for GitHub Pages |

The experimental and synthetic datasets are **not** stored in this repository; only the trained model weights and summary
statistics of the database (ranges, means and covariance for the applicability check) are included.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

The models are valid within the database: RAP 5–37.5%, RAS 1.2–7.5%, binder grades PG 58-28 to PG 70-22, NMAS 9.5–19 mm,
HMA and WMA. Prediction intervals are not conformally calibrated, and the joint probability assumes independent model
errors. Recommended designs must be verified by laboratory mix design and testing.
