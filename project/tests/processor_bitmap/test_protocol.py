"""Host models test ownership/order invariants, not CUDA memory-model proof."""
import unittest,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'analysis/processor_bitmap'))
from numerics import metrics
import numpy as np

def gather(words,n,cursor):
    claims=[];nwords=(n+31)//32
    for w in range(nwords):
        word=(w+cursor//32)%nwords;mask=words[word];words[word]=0
        for j in range(32):
            bit=(j+cursor%32)%32
            if mask&(1<<bit):claims.append(word*32+bit)
    return claims

class Protocol(unittest.TestCase):
    def test_multiword_and_rotation(self):
        for n in (1,31,32,33,215,1024,1025,2049):
            for cursor in (0,1,31,32,n-1):
                words=[0]*((n+31)//32)
                for p in range(n):words[p//32]|=1<<(p%32)
                claims=gather(words,n,cursor)
                self.assertEqual(sorted(claims),list(range(n)))
                self.assertEqual(len(set(claims)),n);self.assertFalse(any(words))
    def test_rmw_interleavings(self):
        # Every linearization of two different publications and a word claim.
        import itertools
        for order in itertools.permutations(['p0','p31','claim']):
            word=0;claimed=0
            for op in order:
                if op=='claim':claimed=word;word=0
                else:word|=1<<(0 if op=='p0' else 31)
            self.assertEqual(word|claimed,0x80000001);self.assertEqual(word&claimed,0)
    def test_eager_pipeline_randomized(self):
        rng=random.Random(36);n=215;words=[0]*7;rQ=list(range(n));assigned=[None]*n;executing=[None]*n;done=[];task=0
        for _ in range(40000):
            action=rng.randrange(4);p=rng.randrange(n)
            if action==0 and rQ:
                p=rQ.pop(0);self.assertIsNone(assigned[p]);assigned[p]=task;task+=1
            elif action==1 and assigned[p] is not None and executing[p] is None:
                executing[p]=assigned[p];assigned[p]=None
                self.assertFalse(words[p//32]&(1<<(p%32)))
                words[p//32]|=1<<(p%32)
            elif action==2 and executing[p] is not None:done.append(executing[p]);executing[p]=None
            else:rQ.extend(gather(words,n,rng.randrange(n)))
            self.assertEqual(len(rQ),len(set(rQ)))
        self.assertEqual(len(done),len(set(done)))
        owned=done+[t for t in assigned if t is not None]+[t for t in executing if t is not None]
        self.assertEqual(sorted(owned),list(range(task)))
    def test_shutdown_single_bit_does_not_destroy_neighbor(self):
        words=[(1<<3)|(1<<9)];old=words[0];words[0]&=~(1<<3)
        self.assertTrue(old&(1<<3));self.assertEqual(words[0],1<<9)
    def test_numerics_nonfinite(self):
        r=metrics(np.array([np.nan,1],dtype=np.float32),np.array([1,1],dtype=np.float32))
        self.assertFalse(r['tolerance_pass']);self.assertEqual(r['actual_nonfinite'],1)
    def test_near_zero(self):
        r=metrics(np.array([.02,1],dtype=np.float32),np.array([0,1],dtype=np.float32))
        self.assertEqual(r['near_zero_failures'],1);self.assertFalse(r['tolerance_pass'])

if __name__=='__main__':unittest.main()
