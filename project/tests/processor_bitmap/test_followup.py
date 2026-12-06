import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'analysis/processor_bitmap'))
from followup_analysis import pairs,ci,throughput_million
class Followup(unittest.TestCase):
 def test_throughput_unit_conversion(self):
  self.assertAlmostEqual(throughput_million(4.096),1.0)
  self.assertAlmostEqual(throughput_million(8.192),.5)
 def test_same_seed_different_runs_are_not_collapsed(self):
  rows=[dict(run=run,E=64,repetition=rep,variant=v,time_ms=t,seed=3600) for run in ('old','new') for rep in (0,1) for v,t in [('baseline',2),('bitmap',1)]]
  self.assertEqual(len(pairs(rows,'time_ms')),4)
 def test_pairing_rejects_duplicates(self):
  r=dict(run='new',E=64,repetition=0,variant='baseline',time_ms=2)
  with self.assertRaises(ValueError):pairs([r,r],'time_ms')
 def test_unmatched_not_in_paired_stats(self):
  self.assertEqual(pairs([dict(run='new',E=64,repetition=0,variant='baseline',time_ms=2)],'time_ms'),[])
 def test_bootstrap_is_reproducible_and_uses_pair_values(self):
  self.assertEqual(ci([1,2,3]),ci([1,2,3]));self.assertEqual(ci([2,2]),(2,2));self.assertEqual(ci([2]),(None,None))
if __name__=='__main__':unittest.main()
