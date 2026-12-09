"""Department routing and simulated ticket queue; runs without the model or FastAPI."""
import json
import tempfile
import unittest
from pathlib import Path
from app.routing import Router, TicketStore

def prediction(intent, score=0.9, probabilities=None):
    return {'intent': intent, 'score': score, 'top_intents': [{'intent': intent, 'score': score}],
            'model_version': 'fixture', 'probabilities': probabilities}

class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.router = Router()
        self.store = TicketStore(self.router)

    def test_mapping_covers_eight_intents(self):
        self.assertEqual(len(self.router.of), 8)
        self.assertEqual(self.router.of['cancel_order'], 'orders_shipping')
        self.assertEqual(self.router.of['track_refund'], 'refunds')

    def test_route_uses_summed_probability(self):
        probs = {'cancel_order': .30, 'track_order': .25, 'payment_issue': .45}
        probs.update({k: 0.0 for k in self.router.of if k not in probs})
        department, score, _ = self.router.route(prediction('payment_issue', .45, probs))
        self.assertEqual(department, 'orders_shipping')
        self.assertAlmostEqual(score, .55)

    def test_route_without_probabilities_uses_top_intent(self):
        self.assertEqual(self.router.route(prediction('get_refund'))[0], 'refunds')

    def test_transfer_records_misroute_report(self):
        t = self.store.create('What will the weather be like tomorrow?', prediction('track_order'))
        self.assertEqual(t['department'], 'orders_shipping')
        self.store.transfer(t['id'], 'general_support', 'out_of_scope')
        self.assertEqual(self.store.list('general_support')[0]['id'], t['id'])
        self.assertEqual(self.store.list('orders_shipping'), [])
        report = self.store.reports[-1]
        self.assertEqual((report['type'], report['from_department'], report['to_department'], report['reason']),
                         ('misroute', 'orders_shipping', 'general_support', 'out_of_scope'))

    def test_confirm_correction_and_rules(self):
        t = self.store.create('Do not cancel my order. Where is it?', prediction('cancel_order'))
        with self.assertRaises(ValueError):
            self.store.confirm(t['id'], 'get_refund')
        self.store.confirm(t['id'], 'track_order')
        self.assertEqual(self.store.reports[-1]['corrected_intent'], 'track_order')
        with self.assertRaises(PermissionError):
            self.store.transfer(t['id'], 'refunds', 'wrong_department')
        with self.assertRaises(PermissionError):
            self.store.confirm(t['id'], 'track_order')

    def test_confirm_same_intent_has_no_report(self):
        t = self.store.create('Where is my order?', prediction('track_order'))
        self.store.confirm(t['id'], 'track_order')
        self.assertEqual(self.store.reports, [])

    def test_invalid_transfer(self):
        t = self.store.create('Where is my order?', prediction('track_order'))
        with self.assertRaises(PermissionError):
            self.store.transfer(t['id'], 'orders_shipping', 'wrong_department')
        with self.assertRaises(ValueError):
            self.store.transfer(t['id'], 'marketing', 'wrong_department')
        with self.assertRaises(KeyError):
            self.store.transfer('missing', 'refunds', 'wrong_department')

    def test_general_support_can_label_unsupported(self):
        t = self.store.create('Translate this sentence into French.', prediction('contact_human_agent'))
        self.store.confirm(t['id'], 'out_of_scope')
        self.assertEqual(self.store.get(t['id'])['confirmed_intent'], 'out_of_scope')

    def test_feedback_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'feedback.jsonl'
            store = TicketStore(self.router, path)
            t = store.create('Where is my order?', prediction('get_refund'))
            store.transfer(t['id'], 'orders_shipping', 'wrong_department')
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(store.feedback_jsonl().count('\n'), 1)

if __name__ == '__main__':
    unittest.main()
