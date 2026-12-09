"""Evaluate frozen synthetic challenge labels against two saved classifiers."""
import argparse, hashlib, json, platform, time
from pathlib import Path
from validate_review import validate

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    import torch, transformers
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    root=Path(__file__).resolve().parents[1];folder=root/'data/evaluation_v1'
    manifest=json.loads((folder/'accepted_manifest_v1.json').read_text());labels_path=folder/manifest['labels_file']
    assert sha(labels_path)==manifest['sha256'], 'Frozen labels hash mismatch'
    assert validate(labels_path)['ready_for_full_evaluation']
    rows=json.loads(labels_path.read_text())['rows'];names=['bert_base_control_v2','bert_base_aug_v2']
    expected_labels=sorted({x for r in rows for x in r['reviewed_intents']})
    # Verify both saved models against the completed training evidence before inference.
    evidence={}
    for name in names:
        run=args.run_root/name;done=json.loads((run/'COMPLETE.json').read_text())
        reference=json.loads((root/'reports/experiments'/name/'COMPLETE.json').read_text())
        assert done['complete'] and not done['smoke'] and done['artifacts']==reference['artifacts'], name
        for file,digest in done['artifacts'].items():
            assert sha(run/'model'/file)==digest, f'Artifact mismatch: {name}/{file}'
        evidence[name]=done
    args.output.mkdir(parents=True,exist_ok=False)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu': torch.set_num_threads(2)
    summary={'scope':manifest,'device':device,'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'max_length':96,'batch_size':8,'script_sha256':sha(Path(__file__)),'models':{}}
    predictions={}
    for name in names:
        print(f'Loading {name} on {device}',flush=True)
        model_path=args.run_root/name/'model'
        tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True).to(device).eval()
        labels=[model.config.id2label[i] for i in range(model.config.num_labels)]
        assert sorted(labels)==expected_labels
        result=[];start=time.perf_counter()
        with torch.inference_mode():
            for offset in range(0,len(rows),8):
                batch=rows[offset:offset+8];texts=[r['text'] for r in batch]
                lengths=[len(ids) for ids in tok(texts,truncation=False)['input_ids']]
                inputs=tok(texts,padding=True,truncation=True,max_length=96,return_tensors='pt').to(device)
                probs=model(**inputs).logits.softmax(-1).cpu().tolist()
                for r,prob,length in zip(batch,probs,lengths):
                    predicted=labels[max(range(len(prob)),key=prob.__getitem__)];single=r['reviewed_action']=='classify'
                    result.append({'id':r['id'],'text':r['text'],'slice':r['slice'],'expected_intents':r['reviewed_intents'],'expected_action':r['reviewed_action'],'predicted':predicted,'score':max(prob),'probabilities':dict(zip(labels,prob)),'correct':predicted==r['reviewed_intents'][0] if single else None,'action_supported':single,'truncated':length>96})
                print(f'{name}: {min(offset+8,len(rows))}/{len(rows)}',flush=True)
        single=[r for r in result if r['expected_action']=='classify'];truth=[r['expected_intents'][0] for r in single];pred=[r['predicted'] for r in single]
        summary['models'][name]={'single_intent_n':len(single),'correct':sum(r['correct'] for r in single),'accuracy':accuracy_score(truth,pred),'macro_f1':f1_score(truth,pred,labels=expected_labels,average='macro',zero_division=0),'label_order':expected_labels,'confusion_matrix':confusion_matrix(truth,pred,labels=expected_labels).tolist(),'slices':{s:{'n':len(part),'correct':sum(r['correct'] is True for r in part) if all(r['correct'] is not None for r in part) else None} for s in sorted({r['slice'] for r in result}) for part in [[r for r in result if r['slice']==s]]},'unsupported_action_n':len(result)-len(single),'elapsed_seconds_including_tokenization':time.perf_counter()-start,'truncated_n':sum(r['truncated'] for r in result),'artifact_hashes':evidence[name]['artifacts']}
        predictions[name]=result
        (args.output/f'{name}_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
        del model
        if device=='cuda': torch.cuda.empty_cache()
    pairs=[{'id':a['id'],'text':a['text'],'expected':a['expected_intents'],'control':a['predicted'],'augmentation':b['predicted'],'control_correct':a['correct'],'augmentation_correct':b['correct']} for a,b in zip(*[predictions[n] for n in names]) if a['correct'] is not None]
    summary['paired']={'fixed':sum(not r['control_correct'] and r['augmentation_correct'] for r in pairs),'regressed':sum(r['control_correct'] and not r['augmentation_correct'] for r in pairs),'both_wrong':sum(not r['control_correct'] and not r['augmentation_correct'] for r in pairs)}
    (args.output/'paired.json').write_text(json.dumps(pairs,indent=2))
    (args.output/'results.json').write_text(json.dumps(summary,indent=2))
    (args.output/'accepted_manifest_v1.json').write_text(json.dumps(manifest,indent=2))
    (args.output/'README.md').write_text('# Synthetic challenge evaluation\n\n48 single-intent cases are scored; 32 action cases are diagnostic only. Clarification, rejection and multi-intent routing are not implemented by these classifiers. Labels were accepted through delegated review, not independent human annotation. This is not a real-customer benchmark. Scores are uncalibrated; runtime is batch evaluation time, not API latency. No training or held-out Bitext test access.\n')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
