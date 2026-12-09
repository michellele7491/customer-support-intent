"""Department routing and a simulated ticket queue for the web demo.

Everything is kept in memory in one process; restarting the server clears the queue.
Misroute and intent-correction reports are what a team would collect to retrain the model.
"""
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPARTMENT_NAMES = {
    'orders_shipping': 'Đơn hàng và vận chuyển',
    'refunds': 'Hoàn tiền',
    'payments': 'Thanh toán',
    'general_support': 'Chăm sóc khách hàng chung',
}
# Labels staff may choose that the classifier cannot predict; handled by general support.
MANUAL_LABELS = ['needs_clarification', 'out_of_scope', 'multiple_intents']
TRANSFER_REASONS = {
    'wrong_department': 'Sai bộ phận',
    'out_of_scope': 'Ngoài phạm vi',
    'multiple_intents': 'Nhiều yêu cầu',
    'needs_clarification': 'Cần hỏi lại khách',
}
MAX_TICKETS = 500


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class Router:
    """Maps intents to departments with the mapping fixed in configs/routing_v1.json."""

    def __init__(self, config_path=ROOT / 'configs/routing_v1.json'):
        config = json.loads(Path(config_path).read_text(encoding='utf-8'))
        self.departments = config['departments']
        self.of = {intent: dept for dept, intents in self.departments.items() for intent in intents}
        assert set(self.departments) == set(DEPARTMENT_NAMES)

    def choices(self, department):
        """Intents staff of a department can confirm."""
        extra = MANUAL_LABELS if department == 'general_support' else []
        return self.departments[department] + extra

    def route(self, prediction):
        """Department with the highest summed probability (top intent's department if none saved)."""
        probabilities = prediction.get('probabilities')
        if not probabilities:
            return self.of[prediction['intent']], None, None
        scores = {dept: 0.0 for dept in self.departments}
        for intent, p in probabilities.items():
            scores[self.of[intent]] += p
        best = max(scores, key=scores.get)
        return best, scores[best], scores

    def describe(self):
        return [{'id': d, 'name': DEPARTMENT_NAMES[d], 'intents': self.choices(d)} for d in self.departments]


class TicketStore:
    def __init__(self, router, feedback_path=None):
        self.router = router
        self.tickets = {}
        self.sequence = 0
        self.reports = []
        self.feedback_path = Path(feedback_path) if feedback_path else None
        self.lock = threading.Lock()

    def create(self, text, prediction):
        department, score, scores = self.router.route(prediction)
        with self.lock:
            self.sequence += 1
            sequence = self.sequence
        ticket = {
            'id': uuid.uuid4().hex[:8], 'sequence': sequence, 'created_at': now(), 'text': text,
            'predicted_intent': prediction['intent'], 'predicted_score': prediction.get('score'),
            'top_intents': prediction.get('top_intents', []), 'model_version': prediction.get('model_version'),
            'routed_department': department, 'department_score': score, 'department_scores': scores,
            'department': department, 'status': 'open', 'confirmed_intent': None,
            'history': [{'at': now(), 'event': 'routed', 'to': department}],
            'requires_human_confirmation': True, 'action_executed': False,
        }
        with self.lock:
            if len(self.tickets) >= MAX_TICKETS:
                oldest = min(self.tickets.values(), key=lambda t: t['sequence'])
                self.tickets.pop(oldest['id'])
            self.tickets[ticket['id']] = ticket
        return ticket

    def list(self, department=None):
        with self.lock:
            rows = [t for t in self.tickets.values() if department is None or t['department'] == department]
        return sorted(rows, key=lambda t: t['sequence'], reverse=True)

    def get(self, ticket_id):
        ticket = self.tickets.get(ticket_id)
        if ticket is None:
            raise KeyError(ticket_id)
        return ticket

    def transfer(self, ticket_id, to_department, reason):
        if to_department not in self.router.departments:
            raise ValueError('Unknown department')
        if reason not in TRANSFER_REASONS:
            raise ValueError('Unknown reason')
        with self.lock:
            ticket = self.get(ticket_id)
            if ticket['status'] == 'confirmed':
                raise PermissionError('Ticket already confirmed')
            if to_department == ticket['department']:
                raise PermissionError('Ticket is already in this department')
            source = ticket['department']
            ticket['department'] = to_department
            ticket['history'].append({'at': now(), 'event': 'transferred', 'from': source,
                                      'to': to_department, 'reason': reason})
            self._report(ticket, 'misroute', from_department=source, to_department=to_department, reason=reason)
        return ticket

    def confirm(self, ticket_id, intent):
        with self.lock:
            ticket = self.get(ticket_id)
            if ticket['status'] == 'confirmed':
                raise PermissionError('Ticket already confirmed')
            if intent not in self.router.choices(ticket['department']):
                raise ValueError('Intent does not belong to this department; transfer the ticket instead')
            ticket['status'] = 'confirmed'
            ticket['confirmed_intent'] = intent
            ticket['history'].append({'at': now(), 'event': 'confirmed', 'intent': intent})
            if intent != ticket['predicted_intent']:
                self._report(ticket, 'intent_correction', corrected_intent=intent)
        return ticket

    def _report(self, ticket, kind, **details):
        report = {'at': now(), 'type': kind, 'ticket_id': ticket['id'], 'text': ticket['text'],
                  'model_version': ticket['model_version'], 'predicted_intent': ticket['predicted_intent'],
                  'predicted_score': ticket['predicted_score'], 'routed_department': ticket['routed_department'],
                  'department_score': ticket['department_score'], **details}
        self.reports.append(report)
        if self.feedback_path:
            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with self.feedback_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(report, ensure_ascii=False) + '\n')

    def feedback_jsonl(self):
        with self.lock:
            return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in self.reports)
