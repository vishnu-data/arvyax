# Edge / Offline Plan

## Target Runtime

- On-device inference in a mobile app using an exported linear model (ONNX or TFLite-compatible wrapper).
- Keep the decision engine as deterministic rules in app code for low latency and easy updates.

## Model Size

- Current TF-IDF + linear heads can be constrained to <= 5000 text features.
- Quantized linear weights typically stay in low MB range.
- Metadata encoder footprint is small (<1 MB).

## Latency Budget

- Text vectorization: ~10-30 ms for short journal inputs.
- Two linear heads: <10 ms combined on modern mobile CPUs.
- Rule engine + confidence calculation: <2 ms.
- End-to-end target: <50 ms per request, offline.

## Tradeoffs

- Pros: small model, explainable features, stable offline operation, easy uncertainty fallback.
- Cons: weaker long-context understanding than transformer models.
- Mitigation: periodic cloud retraining, but deploy compact checkpoints to devices.

## Robustness in Production

- Very short text (e.g., 'ok', 'fine'): force uncertain flag and request one follow-up prompt.
- Missing values: impute numerics/categoricals and lower confidence slightly.
- Contradictory inputs: add conflict score (high stress + high energy + calm text) and route to grounding action.
- Drifting behavior: log uncertain cases and retrain monthly with human review.