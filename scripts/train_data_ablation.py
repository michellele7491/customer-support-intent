"""Fine-tune pinned BERT-base on CUDA; checkpoint to Drive, no test evaluation."""
import argparse,hashlib,json,os,platform,time
from pathlib import Path
import numpy as np
import torch,transformers
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from transformers import AutoTokenizer,AutoModelForSequenceClassification,Trainer,TrainingArguments,DataCollatorWithPadding,set_seed
from transformers.trainer_utils import get_last_checkpoint
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
class Encoded(torch.utils.data.Dataset):
    def __init__(self,rows,tok,label2id,length,with_labels=True):
        self.enc=tok([r['text'] for r in rows],truncation=True,max_length=length)
        self.labels=[label2id[r['label']] for r in rows] if with_labels else None
    def __len__(self):return len(self.enc['input_ids'])
    def __getitem__(self,i):
        x={k:v[i] for k,v in self.enc.items()}
        if self.labels is not None:x['labels']=self.labels[i]
        return x

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    assert torch.cuda.is_available(),'GPU unavailable. Check Colab runtime and quota.'
    cfg=json.loads((ROOT/a.config).read_text());set_seed(cfg['seed'])
    hashes=json.loads((ROOT/'data/processed/split_hashes.json').read_text());rows={}
    for split in ['train','validation']:
        p=ROOT/f'data/processed/{split}.jsonl';assert sha(p)==hashes[p.name],f'Changed {split}'
        rows[split]=[json.loads(x) for x in p.read_text().splitlines()]
    assert not {x['group_id'] for x in rows['train']}&{x['group_id'] for x in rows['validation']}
    augmentation_hash = None
    if cfg.get('augmentation'):
        addition = ROOT / cfg['augmentation']
        manifest = json.loads((addition.parent/'manifest_v1.json').read_text())
        assert sha(addition) == manifest['sha256']
        extra = [json.loads(x) for x in addition.read_text().splitlines()]
        assert len(extra) == manifest['count']
        augmentation_hash = sha(addition)
        rows['train'].extend(extra)
    labels=sorted({r['label'] for r in rows['train']});l2i={x:i for i,x in enumerate(labels)}
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    fingerprint={'config':cfg,'source_sha256':sha(Path(__file__)),'split_hashes':{s:hashes[s+'.jsonl'] for s in rows},'smoke':a.smoke,'augmentation_hash':augmentation_hash}
    spec=out/'run_spec.json'
    if spec.exists():
        assert json.loads(spec.read_text())==fingerprint,'Run configuration or data changed: use a new output directory.'
        if (out/'COMPLETE.json').exists():raise RuntimeError('Run already complete. Read results; do not retrain.')
        assert a.resume,'Existing run: use --resume or a new output directory.'
    else:dump(spec,fingerprint)
    checkpoint=get_last_checkpoint(str(out/'checkpoints')) if (out/'checkpoints').exists() else None
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'])
    model=AutoModelForSequenceClassification.from_pretrained(cfg['model'],revision=cfg['revision'],num_labels=len(labels),id2label=dict(enumerate(labels)),label2id=l2i)
    truncation={s:sum(len(x)>cfg['max_length'] for x in tok([r['text'] for r in rs],truncation=False)['input_ids']) for s,rs in rows.items()}
    train_rows=rows['train'][:32] if a.smoke else rows['train'];val_rows=rows['validation'][:32] if a.smoke else rows['validation']
    train=Encoded(train_rows,tok,l2i,cfg['max_length']);val=Encoded(val_rows,tok,l2i,cfg['max_length'])
    def metrics(p):
        pred=p.predictions.argmax(-1);return {'accuracy':accuracy_score(p.label_ids,pred),'macro_f1':f1_score(p.label_ids,pred,labels=list(range(len(labels))),average='macro',zero_division=0)}
    args=TrainingArguments(output_dir=str(out/'checkpoints'),learning_rate=cfg['learning_rate'],per_device_train_batch_size=cfg['batch_size'],per_device_eval_batch_size=cfg['eval_batch_size'],num_train_epochs=cfg['epochs'],max_steps=2 if a.smoke else 873,weight_decay=cfg['weight_decay'],warmup_ratio=cfg['warmup_ratio'],fp16=cfg['fp16'],seed=cfg['seed'],data_seed=cfg['seed'],eval_strategy='steps',save_strategy='steps',eval_steps=291,save_steps=291,load_best_model_at_end=True,metric_for_best_model='macro_f1',greater_is_better=True,save_total_limit=2,logging_steps=1 if a.smoke else 25,report_to='none',dataloader_num_workers=0)
    trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=val,processing_class=tok,data_collator=DataCollatorWithPadding(tok),compute_metrics=metrics)
    dump(out/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0),'vram_gib':torch.cuda.get_device_properties(0).total_memory/2**30,'truncated_samples':truncation,'labels':labels})
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();result=trainer.train(resume_from_checkpoint=checkpoint if a.resume and checkpoint else None);elapsed=time.perf_counter()-start
    trainer.save_model(str(out/'model'));tok.save_pretrained(out/'model')
    predout=trainer.predict(val);pr=predout.predictions.argmax(-1);truth=predout.label_ids
    probs=torch.tensor(predout.predictions).softmax(-1).numpy()
    dump(out/'metrics.json',{'scope':'smoke only' if a.smoke else 'validation only','accuracy':accuracy_score(truth,pr),'macro_f1':f1_score(truth,pr,labels=list(range(len(labels))),average='macro',zero_division=0),'correct':int((truth==pr).sum()),'n':len(truth),'classification_report':classification_report(truth,pr,labels=list(range(len(labels))),target_names=labels,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(truth,pr,labels=list(range(len(labels)))).tolist(),'current_invocation_train_seconds':elapsed,'peak_cuda_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'best_checkpoint':trainer.state.best_model_checkpoint,'training_metrics':result.metrics,'test_evaluated':False})
    (out/'validation_predictions.jsonl').write_text(''.join(json.dumps({'id':r['id'],'text':r['text'],'true':r['label'],'predicted':labels[int(v)],'score':float(prob.max())})+'\n' for r,v,prob in zip(val_rows,pr,probs)))
    dump(out/'history.json',trainer.state.log_history)
    if not a.smoke:
        bp=ROOT/'data/behavior/cases_v1.jsonl';protocol=json.loads((bp.parent/'protocol_v1.json').read_text());assert sha(bp)==protocol['sha256'];cases=[json.loads(x) for x in bp.read_text().splitlines()]
        logits=trainer.predict(Encoded(cases,tok,l2i,cfg['max_length'],False)).predictions;ps=torch.tensor(logits).softmax(-1).numpy();br=[]
        for c,prob in zip(cases,ps):
            v=labels[int(prob.argmax())];br.append({**c,'predicted':v,'score':float(prob.max()),'correct':v==c['expected_intents'][0] if c['expected_action']=='classify' else None})
        (out/'behavior_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in br));dump(out/'behavior_metrics.json',{s:{'n':sum(r['slice']==s for r in br),'correct':sum(r['slice']==s and r['correct'] is True for r in br) if s in ['paraphrase','typo','negation'] else None} for s in sorted({r['slice'] for r in br})})
    dump(out/'COMPLETE.json',{'complete':True,'smoke':a.smoke,'test_evaluated':False,'artifacts':{p.name:sha(p) for p in (out/'model').iterdir() if p.is_file()}})
    print('Complete:',out,flush=True)
if __name__=='__main__':main()
