from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
required=['README.md','AI_USAGE.md','DATA_SOURCES.md','requirements.txt','src/download_data.py','src/prepare_data.py','src/model.py','src/pipeline.py','app/app.py','docs/RESEARCH_PLAN.md','docs/EXPLAIN_EVERYTHING.md']
missing=[p for p in required if not (root/p).exists()]
print('Repository files:', 'PASS' if not missing else 'FAIL')
if missing: print('Missing:', *missing, sep='\n- ')
metrics=root/'data/processed/metrics.json'
if metrics.exists():
    data=json.loads(metrics.read_text()); print('Metrics present: PASS'); print(json.dumps(data,indent=2))
else: print('Metrics present: NOT YET - run download_data and pipeline')
charts=list((root/'charts').glob('*.png')); print(f'Charts present: {len(charts)}')
raise SystemExit(1 if missing else 0)
