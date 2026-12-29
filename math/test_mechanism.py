"""Scientific-integrity checks that run without a model/GPU."""
import json
import unittest
from mechanism import Convergence, answer, data_hash, empirical_prefix_bound, key, proposal_prompt, question
import math


class Integrity(unittest.TestCase):
    def test_verification_rejects_ambiguous_or_missing_targets(self):
        self.assertEqual(answer('<think>999</think><answer>123,456\n</answer>'),123456)
        self.assertIsNone(answer('<answer>123,456</answer>',strict=True))
        self.assertIsNone(answer('The answer is 123456'))
        self.assertIsNone(answer('<answer>123 or 456</answer>'))
        self.assertEqual(answer('<answer>5</answer><answer>6</answer>'),6)
        self.assertIsNone(question('<question>099 * 222</question>'))
        self.assertIsNone(question('<question>100 * 200</question><question>300 * 400</question>'))
        q=question('<question>123 * 456</question>')
        self.assertEqual(q['answer'],56088)
        self.assertEqual(question('123 * 456')['answer'],56088)
        self.assertIsNone(question('123 * 456 = 56088'))
        self.assertIsNone(question('123 * 456 and 123 * 789'))
        self.assertEqual(key(q),key({'a':456,'b':123}))

    def test_convergence_requires_confirmation_or_two_reductions(self):
        c=Convergence()
        decisions=[c.observe(e,.01,.999) for e in range(2,14,2)]
        self.assertEqual(decisions, ['continue']*3+['confirm_at_lower_lr','continue','fit_confirmed'])
        c=Convergence()
        decisions=[c.observe(e,.5,.9) for e in range(2,28,2)]
        self.assertEqual(decisions.count('reduce_lr'),2)
        self.assertEqual(decisions[-1],'plateau_confirmed')
        with self.assertRaises(ValueError):c.observe(28,float('nan'),.9)

    def test_resume_controller_matches_uninterrupted_decisions(self):
        a=Convergence()
        for e in range(2,14,2):a.observe(e,1/e,.97)
        b=Convergence(**json.loads(json.dumps(a.state())))
        for e in range(14,40,2):
            self.assertEqual(a.observe(e,.07,.98),b.observe(e,.07,.98))
            self.assertEqual(a.state(),b.state())

    def test_data_identity_and_feedback(self):
        rs=[dict(id='1',prompt_ids=[2],response_ids=[3,4])]
        self.assertEqual(data_hash(rs),data_hash(json.loads(json.dumps(rs))))
        self.assertNotEqual(data_hash(rs),data_hash(rs+rs))
        self.assertNotEqual(data_hash(rs),data_hash([dict(id='1',prompt_ids=[2],response_ids=[3,5])]))
        p=proposal_prompt([dict(a=123,b=456,correct=1,attempts=4)])
        self.assertIn('123 × 456: 1/4 correct attempts.',p)
        self.assertNotIn('56088',p)

    def test_empirical_bound_preserves_conflicting_prefixes(self):
        records=[dict(prompt_ids=[10],response_ids=[1,3]),dict(prompt_ids=[10],response_ids=[2,3])]
        b=empirical_prefix_bound(records)
        self.assertAlmostEqual(b['nll_lower_bound'],math.log(2)/2)
        self.assertAlmostEqual(b['token_accuracy_upper_bound'],.75)
        self.assertEqual(empirical_prefix_bound([records[0]]*3)['nll_lower_bound'],0.)
        records[1]['prompt_ids']=[11]
        self.assertEqual(empirical_prefix_bound(records)['nll_lower_bound'],0.)


if __name__=='__main__':unittest.main()
