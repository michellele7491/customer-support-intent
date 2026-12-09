"""Audit Bitext and create deterministic, lexical-group-disjoint splits."""
import csv, hashlib, json, random, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import sklearn
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
ROOT = Path(__file__).resolve().parents[1]
INTENTS = ['cancel_order', 'change_shipping_address', 'track_order', 'check_refund_policy', 'get_refund', 'track_refund', 'payment_issue', 'contact_human_agent']
SEED = 20261123

def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'\{\{.*?\}\}', ' entity ', text)
    return ' '.join(re.findall(r'\w+', text))

def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def main():
    raw = ROOT / 'data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv'
    source = json.loads((ROOT / 'data/raw/source.json').read_text())
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == source['files'][raw.name]['sha256']
    rows = list(csv.DictReader(raw.open()))
    norm_labels = defaultdict(set)
    for r in rows: norm_labels[normalize(r['instruction'])].add(r['intent'])
    selected = []
    seen = set()
    for i,r in enumerate(rows):
        n = normalize(r['instruction'])
        if r['intent'] not in INTENTS or not n or len(norm_labels[n]) > 1 or n in seen: continue
        seen.add(n)
        selected.append({'id':f'bitext:{i+1}', 'text':r['instruction'], 'label':r['intent'], 'flags':r['flags'], 'normalized':n})
    # Similarity is used only to design the split, never as model features fitted on test.
    x = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), dtype=np.float64).fit_transform([r['normalized'] for r in selected])
    nn = NearestNeighbors(metric='cosine', algorithm='brute', n_jobs=2).fit(x)
    parent = list(range(len(selected)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a,b):
        a,b = find(a),find(b)
        if a != b: parent[max(a,b)] = min(a,b)
    pairs=[]
    for start in range(0,len(selected),256):
        distances, indices = nn.radius_neighbors(x[start:start+256],radius=.100001)
        for offset,(ds,js) in enumerate(zip(distances,indices)):
            i=start+offset
            for d,j in zip(ds,js):
                j=int(j)
                if j>i:
                    union(i,j); pairs.append((i,j,round(1-float(d),6)))
    groups=defaultdict(list)
    for i in range(len(selected)): groups[find(i)].append(i)
    mixed=[g for g,ix in groups.items() if len({selected[i]['label'] for i in ix})>1]
    buckets={k:[] for k in ['train','validation','test']}
    rng=random.Random(SEED)
    for label in INTENTS:
        gs=[ix for g,ix in groups.items() if g not in mixed and selected[ix[0]]['label']==label]
        rng.shuffle(gs); gs.sort(key=len,reverse=True)
        n=sum(map(len,gs)); target={'train':.7*n,'validation':.15*n,'test':.15*n}; counts=Counter()
        for ix in gs:
            split=max(target,key=lambda s:(target[s]-counts[s])/target[s])
            for i in ix:
                r=dict(selected[i]); r.pop('normalized'); r['group_id']=f'group:{find(i)}'; buckets[split].append(r)
            counts[split]+=len(ix)
    membership={r['id']:s for s,rs in buckets.items() for r in rs}
    overlap=sum(membership.get(selected[a]['id']) != membership.get(selected[b]['id']) for a,b,_ in pairs if selected[a]['id'] in membership and selected[b]['id'] in membership)
    assert overlap==0
    for a in buckets:
        for b in buckets:
            if a!=b: assert not {r['group_id'] for r in buckets[a]} & {r['group_id'] for r in buckets[b]}
        assert set(Counter(r['label'] for r in buckets[a]))==set(INTENTS)
        rs=sorted(buckets[a],key=lambda r:int(r['id'].split(':')[1]))
        (ROOT/f'data/processed/{a}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
    audit={'raw_rows':len(rows),'raw_intents':dict(sorted(Counter(r['intent'] for r in rows).items())), 'missing':{k:sum(not r[k].strip() for r in rows) for k in rows[0]}, 'exact_instruction_duplicate_excess':len(rows)-len({r['instruction'] for r in rows}), 'normalized_duplicate_excess':len(rows)-len(norm_labels),'normalized_label_conflicts':sum(len(v)>1 for v in norm_labels.values()),'selected_intents':INTENTS,'selected_before_filter':sum(r['intent'] in INTENTS for r in rows),'selected_after_normalized_dedup':len(selected),'near_duplicate_threshold':.9,'near_duplicate_pairs':len(pairs),'groups':len(groups),'largest_group':max(map(len,groups.values())),'mixed_label_groups_quarantined':len(mixed),'quarantined_rows':sum(len(groups[g]) for g in mixed),'cross_split_near_duplicate_pairs':overlap,'split_counts':{s:dict(sorted(Counter(r['label'] for r in rs).items())) for s,rs in buckets.items()},'seed':SEED,'sklearn':sklearn.__version__,'source_revision':source['revision']}
    save('reports/data_audit.json',audit)
    save('reports/quarantine.json',[selected[i] for g in mixed for i in groups[g]])
    sample=[]
    for label in INTENTS:
        pool=[r for r in buckets['train'] if r['label']==label]
        for r in rng.sample(pool,3): sample.append({**r,'review_status':'pending','review_note':''})
    save('reports/label_review_sample.json',sample)
    save('data/processed/split_hashes.json', {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'data/processed').glob('*.jsonl'))})
    print(json.dumps(audit,indent=2))
if __name__=='__main__': main()
