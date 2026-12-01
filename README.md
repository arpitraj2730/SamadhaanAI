# Grievance Root-Cause Intelligence (CM Helpline 181)
Recommend-only analytics layer: repeat-complaint detection, root-cause clusters, preventive actions, officer feedback, intervention tracking.

**Live app:** <paste your Streamlit link>

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
First run builds synthetic data automatically. Without internet/GPU: `NO_ST=1 streamlit run app.py` (TF-IDF fallback). To save memory on free hosting, remove `sentence-transformers` from requirements.txt.

## Guardrails
Synthetic data only; names/phones/IDs redacted before storage; block/district level only; no automated action; every model output and officer decision is audit-logged.

## Limits
Synthetic labels make F1 optimistic; dedup threshold needs tuning on real data.

## Pilot plan
1 department, 3-5 districts, 8-12 weeks. Wk 1-2 data sign-off + baseline; Wk 3-6 shadow mode (officers rate flags); Wk 7-10 assisted action with control blocks; Wk 11-12 go/no-go (acceptance >= 60%, macro-F1 >= 0.85, repeat rate down vs control, closure >= 70%).
