"""Train on train.jsonl and evaluate validation only; never read test examples."""
import argparse, hashlib, json, platform, time, warnings
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.pipeline import Pipeline

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/baseline.json');args=ap.parse_args()
    root=Path(__file__).resolve().parents[2];cfg=json.loads((root/args.config).read_text())
    hashes=json.loads((root/'data/processed/split_hashes.json').read_text()); rows={}
    for split in ['train','validation']:
        p=root/f'data/processed/{split}.jsonl'
        assert digest(p)==hashes[p.name],f'Changed split: {split}'
        rows[split]=[json.loads(x) for x in p.read_text().splitlines()]
    tr,va=rows['train'],rows['validation']
    assert not {r['group_id'] for r in tr}&{r['group_id'] for r in va}
    assert not {r['id'] for r in tr}&{r['id'] for r in va}
    assert set(r['label'] for r in tr)==set(r['label'] for r in va)
    out=root/'reports/experiments'/cfg['run_id'];out.mkdir(parents=True,exist_ok=False)
    artifact=root/'artifacts'/cfg['run_id'];artifact.mkdir(parents=True,exist_ok=False)
    tf=dict(cfg['tfidf']);tf['ngram_range']=tuple(tf['ngram_range'])
    pipe=Pipeline([('tfidf',TfidfVectorizer(**tf)),('classifier',LogisticRegression(random_state=cfg['seed'],**cfg['classifier']))])
    start=time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        pipe.fit([r['text'] for r in tr],[r['label'] for r in tr])
    train_seconds=time.perf_counter()-start
    texts=[r['text'] for r in va];truth=[r['label'] for r in va]
    start=time.perf_counter();probs=pipe.predict_proba(texts);batch_seconds=time.perf_counter()-start
    labels=pipe.classes_.tolist();pred=[labels[i] for i in probs.argmax(axis=1)]
    pipe.predict(texts[:1]);times=[]
    for text in texts[:200]:
        start=time.perf_counter();pipe.predict([text]);times.append((time.perf_counter()-start)*1000)
    report=classification_report(truth,pred,output_dict=True,zero_division=0)
    metrics={'scope':'validation; synthetic/augmented Bitext; eight in-scope intents','train_rows':len(tr),'validation_rows':len(va),'accuracy':accuracy_score(truth,pred),'macro_f1':f1_score(truth,pred,average='macro'),'correct':sum(a==b for a,b in zip(truth,pred)),'errors':sum(a!=b for a,b in zip(truth,pred)),'classification_report':report,'confusion_matrix':confusion_matrix(truth,pred,labels=labels).tolist(),'labels':labels,'train_seconds':train_seconds,'batch_inference_seconds':batch_seconds,'single_request_warm_latency_ms':{'n':len(times),'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95))},'features':len(pipe.named_steps['tfidf'].vocabulary_),'iterations':pipe.named_steps['classifier'].n_iter_.tolist()}
    predictions=[{'id':r['id'],'text':r['text'],'true':r['label'],'predicted':pr,'score':float(max(ps)),'correct':r['label']==pr} for r,pr,ps in zip(va,pred,probs)]
    for name,obj in [('config.json',cfg),('metrics.json',metrics),('errors.json',[r for r in predictions if not r['correct']])]: (out/name).write_text(json.dumps(obj,indent=2)+'\n')
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predictions))
    joblib.dump(pipe,artifact/'model.joblib')
    restored=joblib.load(artifact/'model.joblib');assert restored.predict(texts).tolist()==pred
    assert np.allclose(restored.predict_proba(texts),probs)
    metadata={'config':cfg,'python':platform.python_version(),'platform':platform.platform(),'sklearn':sklearn.__version__,'numpy':np.__version__,'joblib':joblib.__version__,'source_sha256':digest(Path(__file__)),'split_hashes':{k:hashes[k] for k in ['train.jsonl','validation.jsonl']},'model_sha256':digest(artifact/'model.joblib'),'labels':labels,'test_evaluated':False,'serialization_prediction_check':'passed','score_calibrated':False}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n');(artifact/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metrics.items() if k not in ['classification_report','confusion_matrix']},indent=2))
if __name__=='__main__':main()
