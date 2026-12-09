import argparse
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).parent))
from live import Huihui, generate, input_ids


class Pixel:
    def __init__(self):
        self.calls=[]

    def complete(self, text, max_chars):
        self.calls.append(text)
        return '候補'


class SplitUTF8Target:
    token_piece=staticmethod(Huihui.token_piece)

    def __init__(self):
        self.steps=0
        self.prefixes=[]

    def tokens(self, text, **kwargs):
        self.prefixes.append((text,kwargs))
        return [2]

    def candidates(self, guess, limit):
        return [310] if limit else []

    def request(self, msg):
        if msg.startswith('BEGIN '):
            return ['BEGUN','1']
        outputs=['1@e3','2@81','3@82','99@']
        token=outputs[self.steps]
        self.steps+=1
        n=len(msg.split())-2
        return ['IDS',str(n),'0',str(int(self.steps==4)),'0',str(self.steps),token]


class TestBoundaries(unittest.TestCase):
    def test_partial_utf8_then_eog(self):
        p=Pixel()
        args=argparse.Namespace(max_new=8,pixel_context=32,draft_ids=3,draft_chars=4,stream=False)
        result=generate(SplitUTF8Target(),p,'本文',[2],'packed',args)
        self.assertEqual(result['text'],'あ')
        self.assertEqual(result['output_ids'],[1,2,3,99])
        self.assertEqual(result['eos'],True)
        self.assertEqual(p.calls,['本文','本文あ'])

    def test_reservation_before_prefill(self):
        with self.assertRaisesRegex(ValueError,'exceed'):
            generate(None,None,'',[2]*131072,'off',argparse.Namespace(max_new=2))

    def test_chat_does_not_parse_user_special_tokens(self):
        t=SplitUTF8Target()
        input_ids(t,'<turn|>',True)
        self.assertEqual(t.prefixes[1],('<turn|>',{}))
        self.assertTrue(t.prefixes[0][1]['special'] and t.prefixes[-1][1]['special'])

if __name__=='__main__':
    unittest.main()
