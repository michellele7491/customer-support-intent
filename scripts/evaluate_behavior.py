"""Evaluate frozen development behavior cases; no threshold tuning or test access."""
import json,hashlib
from pathlib import Path
import joblib
root=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
p=root/'data/behavior/cases_v1.jsonl';protocol=read(root/'data/behavior/protocol_v1.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()==protocol['sha256']
cases=[json.loads(x) for x in p.read_text().splitlines()]
assert len({c['id'] for c in cases})==len(cases)==protocol['count']
# Only check development data; held-out test remains unopened.
texts=set()
for split in ['train','validation']:
 for line in (root/f'data/processed/{split}.jsonl').read_text().splitlines():texts.add(' '.join(json.loads(line)['text'].casefold().split()))
assert not any(' '.join(c['text'].casefold().split()) in texts for c in cases)
out=root/'reports/experiments/behavior_v1';out.mkdir(parents=True,exist_ok=False)
summary={};records=[]
for run in ['baseline_word_v1','ablation_char_v1']:
 artifact=root/'artifacts'/run/'model.joblib';meta=read(artifact.parent/'metadata.json')
 assert hashlib.sha256(artifact.read_bytes()).hexdigest()==meta['model_sha256']
 model=joblib.load(artifact);ps=model.predict_proba([c['text'] for c in cases]);labels=model.classes_
 rs=[]
 for c,prob in zip(cases,ps):
  predicted=str(labels[prob.argmax()]);single=c['expected_action']=='classify'
  rs.append({**c,'model':run,'predicted':predicted,'score':float(prob.max()),'correct':predicted==c['expected_intents'][0] if single else None,'action_supported':single})
 byslice={}
 for tag in sorted({c['slice'] for c in cases}):
  items=[r for r in rs if r['slice']==tag];byslice[tag]={'n':len(items),'correct':sum(r['correct'] is True for r in items) if items[0]['correct'] is not None else None,'action_support':'classification only' if items[0]['correct'] is not None else 'not implemented','max_score':max(r['score'] for r in items)}
 paired=[]
 for label in labels:
  a=next(r for r in rs if r['id']==label+':paraphrase');b=next(r for r in rs if r['id']==label+':typo')
  paired.append({'label':str(label),'clean_correct':a['correct'],'typo_correct':b['correct'],'prediction_unchanged':a['predicted']==b['predicted']})
 summary[run]={'single_intent_correct':sum(r['correct'] is True for r in rs),'single_intent_total':24,'slices':byslice,'pairs':paired,'model_sha256':meta['model_sha256']};records.extend(rs)
(out/'results.json').write_text(json.dumps({'protocol':protocol,'models':summary},indent=2)+'\n')
(out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
print(json.dumps(summary,indent=2))
