import unittest
from .summarize import acceptance, aggregate
from .common import select


class MetricsTests(unittest.TestCase):
    def test_acceptance_excludes_bonus_and_distinguishes_output_clipping(self):
        spec = dict(acceptance_histogram=[1,0,1]+[0]*13,num_spec_steps=2,
                    num_accepted_draft_tokens=2,num_draft_tokens=30)
        row = dict(speculative=spec,tokens=[100,101,102])
        result = acceptance([row])
        self.assertEqual(result['mean_acceptance_length'],2)
        self.assertAlmostEqual(result['draft_acceptance_rate'],2/30)
        self.assertEqual(result['zero_acceptance_fraction'],.5)
        metrics = dict(first_token_latency=.1,first_token_ts=1.1,last_token_ts=2,queued_ts=1,num_preemptions=0)
        row.update(id='a',metrics=metrics,finish_reason='length')
        batch = dict(rows=[row],seconds=2,batch_size=1,
                     memory=dict(peak_allocated_bytes=10,peak_reserved_bytes=20))
        self.assertEqual(aggregate([batch])['output_tokens_per_second'],1.5)

    def test_acceptance_rejects_inconsistent_counter(self):
        with self.assertRaises(ValueError):
            acceptance([dict(speculative=dict(acceptance_histogram=[1]*16,num_spec_steps=2,
                num_accepted_draft_tokens=0,num_draft_tokens=30))])

    def test_selection_is_order_independent_and_excludes_validation(self):
        rows = [dict(id=f'{source}:{i}',source=source,split='train')
                for source in ('HuggingFaceH4/ultrachat_200k','openai/gsm8k') for i in range(50)]
        rows.append(dict(id='excluded',source='openai/gsm8k',split='validation'))
        a,b = select(rows),select(list(reversed(rows)))
        self.assertEqual(a,b)
        self.assertEqual(len(a['prompts']),64)
        self.assertEqual(len(a['extended_ids']),16)
        self.assertNotIn('excluded',{r['id'] for r in a['prompts']})


if __name__=='__main__':
    unittest.main()
