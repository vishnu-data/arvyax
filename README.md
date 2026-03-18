# ArvyaX Internship Assignment - Solution

## 1) Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python pipeline.py
```

## 2) Approach

- Task framing: two supervised heads from shared features.
- Head A predicts `emotional_state` (multi-class classification).
- Head B predicts `intensity` as ordinal levels 1-5 (treated as classification for calibrated probabilities).
- Features: TF-IDF over `journal_text` + metadata (numeric + categorical).
- Decision engine maps predicted state/intensity with stress/energy/time-of-day into `what_to_do` and `when_to_do`.

## 3) Why Classification for Intensity

- Output is naturally discrete (1 to 5).
- Classification gives class probabilities for uncertainty modeling.
- MAE is still tracked to preserve ordinal error perspective.

## 4) Ablation Study

| setup              |   state_accuracy |   state_f1_macro |   intensity_accuracy |   intensity_f1_macro |   intensity_mae |
|:-------------------|-----------------:|-----------------:|---------------------:|---------------------:|----------------:|
| text_only          |         0.6375   |         0.635706 |             0.208333 |             0.201378 |         1.5     |
| text_plus_metadata |         0.604167 |         0.603819 |             0.2125   |             0.206664 |         1.57917 |

Interpretation:
- State prediction winner on macro F1: text-only.
- Intensity winner on accuracy: text + metadata.
- Intensity winner on MAE (lower is better): text-only.
- Metadata is still used in decision-time reasoning (stress, energy, time-of-day) even when text dominates state classification.

## 5) Feature Understanding

- Estimated state-model contribution share: text=98.57%, metadata=1.43%.
- Top weighted features from the state head:

| feature         |   importance |
|:----------------|-------------:|
| drained         |     0.820646 |
| mentally        |     0.754003 |
| lighter         |     0.740911 |
| felt distracted |     0.731929 |
| tasks           |     0.718249 |
| peaceful        |     0.698409 |
| really          |     0.685043 |
| organized       |     0.683349 |
| really changed  |     0.67832  |
| quiet           |     0.66208  |

## 6) Uncertainty Modeling

- Confidence = `0.6 * max_prob(state) + 0.4 * max_prob(intensity)`.
- `uncertain_flag = 1` if confidence is below calibrated validation threshold (0.336) or margin is below calibrated cutoffs (state=0.050, intensity=0.024).
- This allows safe fallback behavior when signals conflict or text is underspecified.

## 7) Decision Engine (What + When)

- Inputs: predicted state, predicted intensity, stress, energy, time-of-day.
- Actions include: `box_breathing`, `grounding`, `journaling`, `deep_work`, `rest`, `movement`, `pause`, `light_planning`, `sound_therapy`.
- Timing labels: `now`, `within_15_min`, `later_today`, `tonight`, `tomorrow_morning`.

## 8) Robustness Handling

- Very short text: uncertainty rises and recommendation prefers safer low-risk actions.
- Missing values: imputation for metadata plus uncertainty checks.
- Contradictory signals: margin-based uncertainty catches low-agreement scenarios.

## 9) Outputs

- `predictions.csv` (required submission file)
- `predictions_with_message.csv` (optional bonus with supportive response)
- `ERROR_ANALYSIS.md` (10 failure cases)
- `EDGE_PLAN.md` (mobile/on-device plan)
- `ablation_results.csv`, `model_report.json`, `top_features_state.csv`, `error_cases.csv` (supporting artifacts)