import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'analysis/processor_bitmap'))
from combine_orders import reachable
class Orders(unittest.TestCase):
 def test_nonassociativity_is_accepted_exactly(self):
  c=np.array([[256,256],[1,1],[-256,-256]],dtype=np.float32)
  self.assertTrue(reachable(c,np.array([0,1],dtype=np.float32))['all_reachable'])
 def test_invalid_value_is_rejected(self):
  c=np.array([[256],[1],[-256]],dtype=np.float32)
  self.assertEqual(reachable(c,np.array([2],dtype=np.float32))['unreachable'],1)
 def test_missing_small_contribution_can_collide_with_rounding(self):
  # Explicitly demonstrates why reachability alone cannot prove exactly-once updates.
  c=np.array([[256],[1],[-256]],dtype=np.float32)
  self.assertTrue(reachable(c,np.array([0],dtype=np.float32))['all_reachable'])
 def test_nonfinite_is_not_accepted(self):
  with self.assertRaises(ValueError):reachable(np.array([[np.nan]],dtype=np.float32),np.array([0],dtype=np.float32))
if __name__=='__main__':unittest.main()
