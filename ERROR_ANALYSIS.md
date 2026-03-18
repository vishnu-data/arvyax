# Error Analysis

This file reviews 10 validation failures from the text + metadata model.
Each row includes the likely failure mode and a concrete improvement.

|   id | text_snippet                                                                             | true_state   | pred_state   |   true_intensity |   pred_intensity |   combined_confidence | failure_reason                | suggested_fix                                                                  |
|-----:|:-----------------------------------------------------------------------------------------|:-------------|:-------------|-----------------:|-----------------:|----------------------:|:------------------------------|:-------------------------------------------------------------------------------|
|  826 | ended up clear enough to plan, but ocean audio was nice.                                 | focused      | calm         |                4 |                2 |              0.215032 | label_noise_or_subtle_context | Use active learning to re-check uncertain and low-agreement samples.           |
|  481 | Honestly mind was all over teh place.                                                    | restless     | focused      |                1 |                1 |              0.239206 | conflicted_reflection         | Use sequence-aware cues and add a contradiction feature for mixed narratives.  |
|  946 | started off more tired than i expected, but this was better than yesterday.              | overwhelmed  | mixed        |                4 |                4 |              0.241104 | ambiguous_language            | Add sentence-level polarity features to separate opposite clauses.             |
|  609 | by the end felt good for a moment.                                                       | focused      | calm         |                5 |                5 |              0.26466  | missing_metadata              | Use confidence-aware imputation and ask for critical missing signals.          |
|  778 | okay session                                                                             | mixed        | calm         |                1 |                5 |              0.270724 | very_short_text               | Route short texts to a lightweight follow-up question before final prediction. |
|  678 | Honestly felt good for a moment. Later it changed mind was all over the place.           | calm         | restless     |                5 |                5 |              0.280568 | conflicting_signals           | Add rules for high-stress/high-energy conflict before action mapping.          |
|  735 | a little lighter                                                                         | restless     | neutral      |                4 |                1 |              0.249943 | conflicted_reflection         | Use sequence-aware cues and add a contradiction feature for mixed narratives.  |
|  762 | after the session i felt clear enough to plan, but my breathing slowed for a moment. ... | focused      | calm         |                4 |                2 |              0.252397 | conflicted_reflection         | Use sequence-aware cues and add a contradiction feature for mixed narratives.  |
|  767 | by the end kinda calm now.                                                               | restless     | focused      |                3 |                3 |              0.266228 | label_noise_or_subtle_context | Use active learning to re-check uncertain and low-agreement samples.           |
| 1011 | for a while i was mostly the same. sleep probably affected it.                           | neutral      | mixed        |                1 |                4 |              0.266712 | label_noise_or_subtle_context | Use active learning to re-check uncertain and low-agreement samples.           |

## Summary Insights

1. Very short reflections remove most semantic signal and force heavy reliance on metadata.
2. Conflicted reflections can contain opposite emotional cues in one sentence.
3. Missing hints (especially face emotion or previous mood) reduce consistency.
4. High-stress and high-energy combinations are often misread without explicit conflict handling.
5. A subset looks like label noise where text and metadata disagree with the provided label.