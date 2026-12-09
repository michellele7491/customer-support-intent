"""Validate a human review export without changing labels or running models."""
import argparse,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def validate(path):
    folder=ROOT/'data/evaluation_v1';protocol=json.loads((folder/'protocol.json').read_text());raw=folder/'candidates.jsonl'
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==protocol['candidate_sha256']
    data=json.loads(Path(path).read_text());assert data['candidate_sha256']==protocol['candidate_sha256']
    source={r['id']:r for r in map(json.loads,raw.read_text().splitlines())};rows=data['rows'];assert len(rows)==len(source)==len({r['id'] for r in rows})
    valid_labels={'cancel_order','change_shipping_address','track_order','check_refund_policy','get_refund','track_refund','payment_issue','contact_human_agent'}
    count={'reviewed':0,'pending':0,'uncertain':0}
    for r in rows:
        assert r['id'] in source and r['text']==source[r['id']]['text']
        status=r['review_status'];assert status in count;count[status]+=1
        labels=r['reviewed_intents'];assert isinstance(labels,list) and len(labels)==len(set(labels)) and set(labels)<=valid_labels
        action=r['reviewed_action'];assert action in [None,'classify','clarify','handoff_or_reject','clarify_or_route_multiple']
        if status=='reviewed':
            assert action is not None
            if action=='classify':assert len(labels)==1
            if action=='clarify_or_route_multiple':assert len(labels)>=2
    return {'counts':count,'ready_for_full_evaluation':count['reviewed']==len(source),'export_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('review');a=ap.parse_args();print(json.dumps(validate(a.review),indent=2))
