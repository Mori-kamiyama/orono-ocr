"""Orono turbo unit tests (no GPU, no weights): python -m unittest discover -s turbo/tests"""
from pathlib import Path
import sys
import unittest

import numpy as np

TURBO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TURBO), str(TURBO / 'lib')]

from orono_contract import Detection  # noqa: E402
import orono_turbo_workers as tw  # noqa: E402


def vline(i, x, y0=10, y1=200):
    return Detection(f'p:{i:04d}', ((x, y0), (x + 20, y0), (x + 20, y1), (x, y1)), 0.9, 'vertical')


class NdlOrderTest(unittest.TestCase):
    def test_vertical_columns_right_to_left(self):
        self.assertEqual(tw.ndl_order([vline(0, 10), vline(1, 60), vline(2, 110)], 200, 300),
                         ['p:0002', 'p:0001', 'p:0000'])

    def test_permutation(self):
        lines = [vline(i, 15 + 40 * (i % 4), 10 + 250 * (i // 4), 230 + 250 * (i // 4)) for i in range(8)]
        self.assertEqual(sorted(tw.ndl_order(lines, 200, 520)), sorted(l.line_id for l in lines))
        self.assertEqual(tw.ndl_order([], 10, 10), [])


class DecoderTest(unittest.TestCase):
    def test_python_decoder_matches_native(self):
        decoder = tw.decoder()
        python = tw.PythonMaxRegret()
        rng = np.random.default_rng(0)
        for n in (1, 2, 5, 17, 40):
            ids = [f'l{i}' for i in range(n)]
            nxt = rng.normal(size=(n + 1, n + 1)).astype(np.float32) * 3
            prv = rng.normal(size=(n + 1, n + 1)).astype(np.float32) * 3
            got = python.order(ids, nxt, prv)[0]
            self.assertEqual(sorted(got), sorted(ids))
            if not isinstance(decoder, tw.PythonMaxRegret):
                self.assertEqual(decoder.order(ids, nxt, prv)[0], got)


class DocumentTest(unittest.TestCase):
    def test_document(self):
        import orono_turbo as ot
        info = dict(detector=dict(name='Koume', version='x'), recognizer=dict(name='Kibinago', version='y'),
                    reading_order=dict(ot.NDL_MODEL))
        doc = ot.document('/a/page.jpg', (300, 200), [vline(0, 10), vline(1, 60)],
                          {'p:0000': 'あ', 'p:0001': 'い'}, ['p:0001', 'p:0000'], info)
        self.assertEqual([l['id'] for l in doc['lines']], ['0:line:0001', '0:line:0000'])
        self.assertEqual((doc['pages'][0]['width'], doc['pages'][0]['height']), (200, 300))


if __name__ == '__main__':
    unittest.main()
