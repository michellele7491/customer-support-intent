"""Single-process intent suggestion API with department routing and mandatory human review."""
import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from app.routing import DEPARTMENT_NAMES, TRANSFER_REASONS, Router, TicketStore

ROOT = Path(__file__).resolve().parents[1]
LABELS = sorted(['cancel_order', 'change_shipping_address', 'check_refund_policy',
                 'contact_human_agent', 'get_refund', 'payment_issue', 'track_order', 'track_refund'])

class Request(BaseModel):
    text: str = Field(min_length=1, max_length=2000, strict=True)

    @field_validator('text')
    @classmethod
    def not_blank(cls, text):
        if not text.strip():
            raise ValueError('Text must not be blank')
        return text.strip()

Department = Literal['orders_shipping', 'refunds', 'payments', 'general_support']
Reason = Literal['wrong_department', 'out_of_scope', 'multiple_intents', 'needs_clarification']

class Transfer(BaseModel):
    to_department: Department
    reason: Reason

class Confirm(BaseModel):
    intent: str = Field(min_length=1, max_length=64)

class Predictor:
    def __init__(self, run):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        protocol = json.loads((ROOT/'configs/test_final_v1.json').read_text())
        done = json.loads((run/'COMPLETE.json').read_text())
        if not done.get('complete') or done.get('smoke'):
            raise ValueError('Expected completed full training run')
        if done['artifacts']['model.safetensors'] != protocol['model_sha256']:
            raise ValueError('Model version differs from selected classifier')
        for name, digest in done['artifacts'].items():
            path = run/'model'/name
            if path.parent != run/'model':
                raise ValueError('Invalid manifest filename')
            h = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
            if h.hexdigest() != digest: raise ValueError(f'Artifact mismatch: {name}')
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cpu': torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(run/'model', local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(run/'model', local_files_only=True).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if sorted(self.labels) != LABELS: raise ValueError('Unexpected label mapping')
        self.version = protocol['model_sha256'][:12]
        self.lock = threading.Lock()

    def predict(self, text):
        with self.lock, self.torch.inference_mode():
            count = len(self.tokenizer(text, truncation=False)['input_ids'])
            inputs = self.tokenizer(text, truncation=True, max_length=96, return_tensors='pt').to(self.device)
            scores = self.model(**inputs).logits.softmax(-1)[0].cpu().tolist()
        ordered = sorted(zip(self.labels, scores), key=lambda pair: pair[1], reverse=True)
        return {'intent': ordered[0][0], 'score': ordered[0][1],
                'top_intents': [{'intent': label, 'score': score} for label, score in ordered[:3]],
                'probabilities': dict(ordered),
                'model_version': self.version, 'device': self.device,
                'truncated': count > 96, 'token_count': count,
                'requires_human_confirmation': True, 'action_executed': False}

def create_app(predictor=None, feedback_path=None):
    router = Router()
    store = TicketStore(router, feedback_path or os.environ.get('FEEDBACK_LOG'))

    @asynccontextmanager
    async def lifespan(app):
        if predictor is None:
            run = os.environ.get('MODEL_RUN_DIR')
            if not run: raise RuntimeError('Set MODEL_RUN_DIR to the completed bert_base_aug_v2 run')
            app.state.predictor = Predictor(Path(run))
        else: app.state.predictor = predictor
        yield

    api = FastAPI(title='Customer Support Intent', version='2.0.0', lifespan=lifespan)

    @api.get('/health')
    def health():
        p = api.state.predictor
        return {'status': 'ready', 'model_version': p.version, 'device': p.device}

    @api.get('/')
    def index():
        return FileResponse(ROOT/'app/static/index.html')

    def classify(text):
        start = time.perf_counter()
        result = api.state.predictor.predict(text)
        department, score, _ = router.route(result)
        result.update(department=department, department_name=DEPARTMENT_NAMES[department], department_score=score)
        result['server_ms'] = (time.perf_counter()-start)*1000
        return result

    def find(ticket_id):
        try:
            return store.get(ticket_id)
        except KeyError:
            raise HTTPException(404, 'Ticket not found')

    @api.post('/predict')
    def predict(request: Request):
        return classify(request.text)

    # Simulated help desk: one queue per department account, in memory, single process.
    @api.get('/departments')
    def departments():
        return {'departments': router.describe(), 'transfer_reasons': TRANSFER_REASONS}

    @api.post('/tickets', status_code=201)
    def create_ticket(request: Request):
        return store.create(request.text, classify(request.text))

    @api.get('/tickets')
    def list_tickets(department: Optional[Department] = None):
        return {'tickets': store.list(department)}

    @api.post('/tickets/{ticket_id}/transfer')
    def transfer(ticket_id: str, body: Transfer):
        find(ticket_id)
        try:
            return store.transfer(ticket_id, body.to_department, body.reason)
        except PermissionError as error:
            raise HTTPException(409, str(error))

    @api.post('/tickets/{ticket_id}/confirm')
    def confirm(ticket_id: str, body: Confirm):
        find(ticket_id)
        try:
            return store.confirm(ticket_id, body.intent)
        except ValueError as error:
            raise HTTPException(422, str(error))
        except PermissionError as error:
            raise HTTPException(409, str(error))

    @api.get('/feedback')
    def feedback():
        return {'count': len(store.reports), 'reports': store.reports[::-1]}

    @api.get('/feedback.jsonl')
    def feedback_export():
        return Response(store.feedback_jsonl(), media_type='application/x-ndjson',
                        headers={'Content-Disposition': 'attachment; filename=feedback.jsonl'})
    return api

app = create_app()
