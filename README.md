# FurSight — PetFinder.my AI Fur Good ($50,000 Kaggle Entry)

**Competition:** [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) (Deadline: Feb 28, 2027, 11:59 PM UTC / Mar 1, 2027, 01:59 UTC+2)  
**Targets:** Main Track ($20k/$10k/$5k) + all three $5k Category Awards (*Budget Deployment*, *Community Engagement*, *Premium Feature*).

## 1. Real Datasets Used (No Scraping, Zero Auth Needed)
- **PetFinder.my Adoption Prediction** (`data/adoption/train.csv`): **14,993 real pet profiles**, **5,595 unique `RescuerID`s**, 4,197 overlooked pets (`AdoptionSpeed == 4`, 27.99% base rate), plus official breed, color, and state lookup tables.
- **PetFinder.my Pawpularity** (`data/pawpularity/train.csv`): **9,912 real photo engagement records** (mean 38.04, std 20.59).

## 2. Publication-Grade ML Validation (5-Fold GroupKFold by `RescuerID`)
Zero `RescuerID` overlap between train and validation folds (strictly preventing shelter leakage). All 60 features + 600-term TF-IDF are observable at listing creation time and reproduced identically in client-side JavaScript.

| Model | PR-AUC | ROC-AUC | Brier Score | Top-10% Precision | Top-10% Recall | Lift@10% |
|---|---:|---:|---:|---:|---:|---:|
| Prior / Majority Baseline | 0.2638 | 0.4623 | 0.2020 | 25.7% | 9.2% | 0.92x |
| L2 Logistic Regression | 0.5377 | 0.7549 | 0.1684 | 60.6% | 21.6% | 2.16x |
| HistGradientBoosting | 0.5454 | 0.7603 | 0.1676 | 64.2% | 22.9% | 2.29x |
| LightGBM (160 trees) | 0.5481 | 0.7602 | 0.1665 | 67.1% | 24.0% | 2.40x |
| **Deployed Blend (78% LGB + 22% LR)** | **0.5481** | **0.7596** | **0.1665** | **67.1%** | **24.0%** | **2.40x** |

- **Subgroup Calibration:** Baby 0–3m (18.5% actual vs 19.2% pred), Young 4–12m (38.1% vs 37.3%), Adult 13–36m (42.8% vs 42.0%), Senior 37m+ (34.0% vs 34.2%).
- **Photo Deficit Signal:** 0 photos = **62.5%** overlooked rate; 1 photo = **32.9%**; 2–4 photos = **28.4%**; 5+ photos = **21.7%**.
- **Pawpularity Advisor (n = 9,912, 5-fold CV):** Binary metadata tags alone yield near-zero R² (Ridge RMSE 20.594 vs mean baseline 20.592), while directional levers (`Blur` -3.63 pts, `Face` +2.35 pts, `Info` -0.69 pts) remain consistent and inform our client-side Canvas pixel CV diagnostics.
- **Zero-Cost Browser Export:** `app/model/overlooked-model.json` is **62.0 KB** uncompressed (~8 KB gzipped), with **2.64e-5** max parity error vs Python LightGBM, scoring all 36 catalog profiles in **< 20 ms** directly in the browser (**$0.00/month** server inference cost).

## 3. Project Structure
- `ml/train_pipeline.py` — End-to-end reproducible training, 5-fold GroupKFold CV, error analysis, chart generation, and pure-JSON browser export.
- `ml/petfinder_ai_fur_good_ml.ipynb` — Public Kaggle Notebook ready to run end-to-end on Kaggle or locally.
- `artifacts/metrics_report.json` & `artifacts/plots/*.png` — Verified metrics and calibration/feature-importance figures.
- `app/` — Zero-backend static web application (deployable free on Cloudflare Pages or GitHub Pages):
  - **Sponsor the Overlooked:** Live in-browser ML priority feed, transparent counterfactual feature explanations, custom fresh-pet live scorer, and clearly labeled **Simulated Payment Flow** (RM 15 / RM 30 / RM 80 care micro-sponsorships, 97% shelter / 3% payment rail).
  - **Photo Appeal Coach (*Premium Feature*):** 100% client-side HTML5 Canvas pixel CV (Laplacian sharpness, exposure, contrast, center focus, border clutter), 1-click Auto-Enhance with PNG download, and simulated RM 12 Pro Pass.
  - **Adoption Booster (*Community Engagement*):** 1080×1080 editorial Canvas Adoption Card PNG generator + 12-bit SHA-256 Hashcash Proof-of-Work & daily cap / per-pet cooldown anti-bot protection.
  - **Model & Unit Economics:** Interactive operating cost per 1,000 MAU ($0.00 on static edge free tier up to 50k MAU) vs. net shelter funds raised.

## 4. Next Steps to Publish & Submit on Kaggle
1. Deploy `app/` to free static hosting (**Cloudflare Pages** or **GitHub Pages**) and verify the live HTTPS URL.
2. Upload & run `ml/petfinder_ai_fur_good_ml.ipynb` as a public Kaggle Notebook linked to the competition.
3. Record a clear ≤3-minute YouTube walkthrough demonstrating live fresh-pet scoring, Photo Appeal Coach enhancement, Proof-of-Work Adoption Booster, and the Unit Economics tab.
4. Submit the Kaggle Writeup (≤1,500 words) with the live URL, public GitHub repo, public Kaggle Notebook, and YouTube demo before **Feb 28, 2027 (11:59 PM UTC)**.


## Illustrative Shelter Photography Credit
To keep this MIT repository self-contained without redistributing Kaggle PetFinder image binaries, FurSight bundles 16 compressed open-license dog and cat portraits (sourced from the Stanford Dogs open dataset and TheCatAPI) locally in `app/img/pets/` for instant, zero-hotlink loading on GitHub Pages.
