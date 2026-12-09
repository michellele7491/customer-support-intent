"""CPU fine-tuning with validation checkpoint selection; test is never loaded."""
import json,random,time,hashlib,resource,platform
from pathlib import Path
import numpy as np
import torch,transformers
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast,BertForSequenceClassification
from sklearn.metrics import accuracy_score,f1_score,classification_report
root=Path(__file__).resolve().parents[2]
run='bert_tiny_v1';out=root/'reports/experiments'/run;out.mkdir(parents=True,exist_ok=False)
art=root/'artifacts'/run;art.mkdir(parents=True,exist_ok=False)
cfg={'seed':20261123,'epochs':5,'batch_size':32,'max_length':96,'learning_rate':5e-5,'weight_decay':.01,'cpu_threads':2,'checkpoint_selection':'validation macro-F1, earliest tie','device':'cpu'}
(out/'config.json').write_text(json.dumps(cfg,indent=2))
random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.set_num_threads(2)
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pre=root/'artifacts/pretrained_bert_tiny';source=json.loads((pre/'source.json').read_text())
for n,h in source['files'].items():assert hashfile(pre/n)==h
hashes=json.loads((root/'data/processed/split_hashes.json').read_text());sets={}
for split in ['train','validation']:
 p=root/f'data/processed/{split}.jsonl';assert hashfile(p)==hashes[p.name];sets[split]=[json.loads(x) for x in p.read_text().splitlines()]
assert not {r['group_id'] for r in sets['train']}&{r['group_id'] for r in sets['validation']}
labels=sorted({r['label'] for r in sets['train']});l2i={x:i for i,x in enumerate(labels)}
tok=BertTokenizerFast.from_pretrained(pre,local_files_only=True)
model=BertForSequenceClassification.from_pretrained(pre,num_labels=len(labels),id2label=dict(enumerate(labels)),label2id=l2i,local_files_only=True)
def collate(rows):
 b=tok([r['text'] for r in rows],padding=True,truncation=True,max_length=96,return_tensors='pt');b['labels']=torch.tensor([l2i[r['label']] for r in rows]);return b
loader=DataLoader(sets['train'],batch_size=32,shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(cfg['seed']))
opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01)
def predict(rows):
 model.eval(); probs=[]
 with torch.inference_mode():
  for i in range(0,len(rows),32):
   b=tok([r['text'] for r in rows[i:i+32]],padding=True,truncation=True,max_length=96,return_tensors='pt');probs.extend(model(**b).logits.softmax(-1).tolist())
 return np.array(probs)
best=-1;history=[];start=time.perf_counter()
for epoch in range(1,6):
 model.train();total=0;n=0;t=time.perf_counter()
 for batch in loader:
  opt.zero_grad(set_to_none=True);loss=model(**batch).loss;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();total+=loss.item()*len(batch['labels']);n+=len(batch['labels'])
 probs=predict(sets['validation']);truth=[r['label'] for r in sets['validation']];pred=[labels[i] for i in probs.argmax(1)];f1=f1_score(truth,pred,average='macro')
 entry={'epoch':epoch,'train_loss':total/n,'validation_macro_f1':f1,'validation_accuracy':accuracy_score(truth,pred),'seconds':time.perf_counter()-t};history.append(entry);print(json.dumps(entry),flush=True)
 (out/'history.json').write_text(json.dumps(history,indent=2))
 if f1>best:
  best=f1;best_epoch=epoch;model.save_pretrained(art);tok.save_pretrained(art)
train_seconds=time.perf_counter()-start
model=BertForSequenceClassification.from_pretrained(art,local_files_only=True);probs=predict(sets['validation']);pred=[labels[i] for i in probs.argmax(1)]
rows=[{'id':r['id'],'text':r['text'],'true':r['label'],'predicted':v,'score':float(p.max()),'correct':r['label']==v} for r,v,p in zip(sets['validation'],pred,probs)]
(out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
metrics={'selected_epoch':best_epoch,'accuracy':accuracy_score(truth,pred),'macro_f1':f1_score(truth,pred,average='macro'),'errors':sum(not r['correct'] for r in rows),'classification_report':classification_report(truth,pred,output_dict=True,zero_division=0),'train_and_validation_seconds':train_seconds,'process_peak_rss_bytes_macos':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'parameters':sum(p.numel() for p in model.parameters()),'test_evaluated':False}
(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
p=root/'data/behavior/cases_v1.jsonl';protocol=json.loads((p.parent/'protocol_v1.json').read_text());assert hashfile(p)==protocol['sha256'];cases=[json.loads(x) for x in p.read_text().splitlines()];bp=predict(cases);br=[]
for c,pr in zip(cases,bp):
 v=labels[pr.argmax()];br.append({**c,'predicted':v,'score':float(pr.max()),'correct':v==c['expected_intents'][0] if c['expected_action']=='classify' else None})
(out/'behavior_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in br))
(out/'behavior_metrics.json').write_text(json.dumps({s:{'n':sum(r['slice']==s for r in br),'correct':sum(r['slice']==s and r['correct'] is True for r in br) if s in ['paraphrase','typo','negation'] else None} for s in sorted({r['slice'] for r in br})},indent=2))
meta={'source':source,'config':cfg,'split_hashes':{k:hashes[k] for k in ['train.jsonl','validation.jsonl']},'torch':torch.__version__,'transformers':transformers.__version__,'platform':platform.platform(),'code_sha256':hashfile(Path(__file__)),'artifact_hashes':{p.name:hashfile(p) for p in art.iterdir() if p.is_file()},'behavior_sha256':protocol['sha256']}
(out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(metrics),flush=True)
