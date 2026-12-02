import json
import unittest
from tokenizers import Tokenizer, pre_tokenizers
from ..config import EOT, EXAMPLES, OUT, load
from ..inspect import byte_symbols


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load()
        cls.model = json.loads((OUT/"tokenizer.json").read_text())

    def test_round_trip(self):
        for text in [*EXAMPLES, "\x00\x01\x7f", "\U0010ffff", "a\u200db"]:
            with self.subTest(text=text):
                enc = self.tok.encode(text)
                self.assertEqual(self.tok.decode(enc.ids),text)

    def test_vocabulary_and_exports(self):
        vocab = self.tok.get_vocab()
        self.assertEqual(vocab,json.loads((OUT/"vocab.json").read_text()))
        self.assertEqual(sorted(vocab.values()),list(range(8192)))
        self.assertEqual(set(byte_symbols().values()),set(pre_tokenizers.ByteLevel.alphabet()))
        self.assertTrue(set(byte_symbols().values()).issubset(vocab))
        self.assertIsNone(self.model["model"]["unk_token"])
        self.assertIsNone(self.model["normalizer"])
        self.assertIsNone(self.model["post_processor"])
        rules = (OUT/"merges.txt").read_text().splitlines()[1:]
        model_rules = [" ".join(pair) if isinstance(pair,list) else pair
                       for pair in self.model["model"]["merges"]]
        self.assertEqual(rules,model_rules)
        self.assertEqual(len(rules),8192-257)

    def test_serialization(self):
        copy = Tokenizer.from_str(self.tok.to_str())
        copy.encode_special_tokens = True
        for s in EXAMPLES:
            a,b = self.tok.encode(s),copy.encode(s)
            self.assertEqual((a.ids,a.tokens),(b.ids,b.tokens))
        manifest = json.loads((OUT/"manifest.json").read_text())
        self.assertEqual(manifest["pre_save_reload_examples_passed"],len(EXAMPLES))

    def test_document_boundary(self):
        boundary = self.tok.token_to_id(EOT)
        self.assertEqual(self.tok.get_added_tokens_decoder()[boundary].special,True)
        self.assertEqual(self.tok.decode([boundary],skip_special_tokens=False),EOT)
        self.assertEqual(self.tok.decode([boundary]),"")
        for text in [EOT,"abc"+EOT+"xyz", EOT+EOT, *EXAMPLES]:
            ids = self.tok.encode(text).ids
            self.assertNotIn(boundary,ids)
            self.assertEqual(self.tok.decode(ids),text)
            self.assertEqual(self.tok.decode(ids+[boundary]),text)
