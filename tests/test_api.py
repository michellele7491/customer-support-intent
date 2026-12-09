"""API contract checks with a test double; not model accuracy tests."""
import unittest
from fastapi.testclient import TestClient
from app.main import create_app

LABELS = ['cancel_order', 'change_shipping_address', 'check_refund_policy', 'contact_human_agent',
          'get_refund', 'payment_issue', 'track_order', 'track_refund']

class Stub:
    version='fixture';device='cpu'
    def predict(self,text):
        probabilities={label:0.01 for label in LABELS};probabilities['track_order']=0.93
        return {'intent':'track_order','score':0.93,'top_intents':[{'intent':'track_order','score':0.93}],
                'probabilities':probabilities,'model_version':'fixture',
                'requires_human_confirmation':True,'action_executed':False}

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(create_app(Stub()));self.client.__enter__()
    def tearDown(self):self.client.__exit__(None,None,None)
    def test_valid(self):
        r=self.client.post('/predict',json={'text':'Where is my order?'})
        self.assertEqual(r.status_code,200);self.assertTrue(r.json()['requires_human_confirmation']);self.assertFalse(r.json()['action_executed']);self.assertGreaterEqual(r.json()['server_ms'],0)
        self.assertEqual(r.json()['department'],'orders_shipping');self.assertAlmostEqual(r.json()['department_score'],0.95)
    def test_bad_inputs(self):
        for body in [{},{'text':''},{'text':'  '},{'text':123},{'text':'a'*2001}]:
            with self.subTest(body=str(body)[:30]):
                self.assertEqual(self.client.post('/predict',json=body).status_code,422)
                self.assertEqual(self.client.post('/tickets',json=body).status_code,422)
    def test_health_and_web(self):
        self.assertEqual(self.client.get('/health').json()['model_version'],'fixture')
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(len(self.client.get('/departments').json()['departments']),4)
    def test_ticket_flow(self):
        t=self.client.post('/tickets',json={'text':'What will the weather be like tomorrow?'})
        self.assertEqual(t.status_code,201);t=t.json();self.assertEqual(t['department'],'orders_shipping')
        self.assertEqual(len(self.client.get('/tickets',params={'department':'orders_shipping'}).json()['tickets']),1)
        r=self.client.post(f"/tickets/{t['id']}/transfer",json={'to_department':'general_support','reason':'out_of_scope'})
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()['department'],'general_support')
        r=self.client.post(f"/tickets/{t['id']}/confirm",json={'intent':'out_of_scope'})
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()['status'],'confirmed')
        feedback=self.client.get('/feedback').json()
        self.assertEqual(feedback['count'],2);self.assertEqual({x['type'] for x in feedback['reports']},{'misroute','intent_correction'})
        self.assertEqual(self.client.get('/feedback.jsonl').text.count('\n'),2)
    def test_ticket_errors(self):
        t=self.client.post('/tickets',json={'text':'Where is my order?'}).json()
        self.assertEqual(self.client.post('/tickets/missing/transfer',json={'to_department':'refunds','reason':'wrong_department'}).status_code,404)
        self.assertEqual(self.client.post(f"/tickets/{t['id']}/transfer",json={'to_department':'marketing','reason':'wrong_department'}).status_code,422)
        self.assertEqual(self.client.post(f"/tickets/{t['id']}/transfer",json={'to_department':'orders_shipping','reason':'wrong_department'}).status_code,409)
        self.assertEqual(self.client.post(f"/tickets/{t['id']}/confirm",json={'intent':'get_refund'}).status_code,422)
        self.assertEqual(self.client.get('/tickets',params={'department':'marketing'}).status_code,422)
if __name__=='__main__':unittest.main()
