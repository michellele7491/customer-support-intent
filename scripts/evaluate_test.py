"""Evaluate the preselected classifier on the frozen held-out split."""
import argparse, hashlib, json, platform, time, shutil
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-root',type=Path,required=True);a=parser.parse_args()
    root=Path(__file__).resolve().parents[1];cfg=json.loads((root/'configs/test_final_v1.json').read_text())
    out=a.run_root/'test_final_v1';run=a.run_root/cfg['run'];test=root/'data/processed/test.jsonl'
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
    done=json.loads((run/'COMPLETE.json').read_text())
    assert done['complete'] and not done['smoke']
    assert done['artifacts']['model.safetensors']==cfg['model_sha256']
    print('Verifying model and split files...',flush=True)
    for name,digest in done['artifacts'].items():assert sha(run/'model'/name)==digest,f'Artifact mismatch: {name}'
    hashes=json.loads((root/'data/processed/split_hashes.json').read_text())
    assert hashes['test.jsonl']==cfg['test_sha256'] and sha(test)==cfg['test_sha256']
    spec={'protocol':cfg,'script_sha256':sha(Path(__file__)),'artifact_hashes':done['artifacts']}
    if out.exists():
        assert (out/'spec.json').is_file() and json.loads((out/'spec.json').read_text())==spec,'Existing evaluation differs; preserve it for review.'
        complete=out/'COMPLETE.json'
        if complete.exists():
            for name,digest in json.loads(complete.read_text())['files'].items():assert sha(out/name)==digest,name
            print('Evaluation already complete; reuse existing results:',out,flush=True);return
        print('Retrying incomplete evaluation with the same frozen specification.',flush=True)
    else:out.mkdir(parents=True)
    dump(out/'spec.json',spec)
    rows=[json.loads(line) for line in test.read_text().splitlines()]
    assert len(rows)==cfg['expected_n'] and len({r['id'] for r in rows})==len(rows)
    test_groups={r['group_id'] for r in rows};test_texts={' '.join(r['text'].casefold().split()) for r in rows}
    for split in ['train','validation']:
        file=root/f'data/processed/{split}.jsonl';assert sha(file)==hashes[file.name]
        others=[json.loads(line) for line in file.read_text().splitlines()]
        assert not test_groups & {r['group_id'] for r in others}, 'Group overlap'
        assert not test_texts & {' '.join(r['text'].casefold().split()) for r in others}, 'Exact normalized overlap'
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':torch.set_num_threads(2)
    model_path=run/'model';tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True).to(device).eval()
    labels=[model.config.id2label[i] for i in range(model.config.num_labels)]
    assert set(r['label'] for r in rows)==set(labels)
    predictions=[];start=time.perf_counter()
    with torch.inference_mode():
        for offset in range(0,len(rows),cfg['batch_size']):
            batch=rows[offset:offset+cfg['batch_size']];texts=[r['text'] for r in batch]
            lengths=[len(x) for x in tok(texts,truncation=False)['input_ids']]
            inputs=tok(texts,padding=True,truncation=True,max_length=cfg['max_length'],return_tensors='pt').to(device)
            probs=model(**inputs).logits.softmax(-1).cpu().tolist()
            for r,prob,length in zip(batch,probs,lengths):
                pred=labels[max(range(len(prob)),key=prob.__getitem__)]
                predictions.append({'id':r['id'],'text':r['text'],'true':r['label'],'predicted':pred,'correct':pred==r['label'],'score':max(prob),'probabilities':dict(zip(labels,prob)),'truncated':length>cfg['max_length']})
            if offset%80==0 or offset+len(batch)==len(rows):print(f'Evaluated {offset+len(batch)}/{len(rows)}',flush=True)
    elapsed=time.perf_counter()-start;truth=[r['true'] for r in predictions];pred=[r['predicted'] for r in predictions]
    metrics={'run':cfg['run'],'n':len(rows),'correct':sum(r['correct'] for r in predictions),'accuracy':accuracy_score(truth,pred),'macro_f1':f1_score(truth,pred,labels=labels,average='macro',zero_division=0),'label_order':labels,'classification_report':classification_report(truth,pred,labels=labels,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(truth,pred,labels=labels).tolist(),'truncated_n':sum(r['truncated'] for r in predictions),'batch_evaluation_seconds':elapsed,'scope':cfg['scope']}
    dump(out/'metrics.json',metrics)
    for name,items in [('predictions.jsonl',predictions),('errors.jsonl',[r for r in predictions if not r['correct']])]:
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items))
    dump(out/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'device':device,'device_name':torch.cuda.get_device_name(0) if device=='cuda' else platform.processor()})
    shutil.copy2(Path(__file__),out/'evaluate_test.py')
    dump(out/'COMPLETE.json',{'complete':True,'files':{f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!='COMPLETE.json'}})
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
