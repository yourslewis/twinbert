import importlib
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class TransformersUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.fake_modules = []

    def tearDown(self):
        for name in self.fake_modules:
            sys.modules.pop(name, None)

    def install_runtime_stubs(self):
        class FakeNumpy:
            float = float
            int64 = int

            @staticmethod
            def asarray(value, dtype=None):
                return FakeArray(value)

        class FakeArray(list):
            def tolist(self):
                return list(self)

            def __getitem__(self, key):
                if isinstance(key, tuple):
                    row, col = key
                    value = super().__getitem__(row)
                    if isinstance(col, slice):
                        return FakeArray(value[col])
                    return value[col]
                value = super().__getitem__(key)
                return FakeArray(value) if isinstance(value, list) else value

        class FakeModule:
            pass

        def module(name):
            fake = FakeModule()
            fake.__name__ = name
            return fake

        fake_torch = module("torch")
        fake_nn = module("torch.nn")
        fake_functional = module("torch.nn.functional")
        fake_optim = module("torch.optim")
        fake_lr_scheduler = module("torch.optim.lr_scheduler")
        fake_utils_data = module("torch.utils.data")
        fake_transformers = module("transformers")
        fake_modeling_bert = module("transformers.models.bert.modeling_bert")

        class Module:
            pass

        class Linear:
            def __init__(self, *args, **kwargs):
                pass

        class AdamW:
            def __init__(self, *args, **kwargs):
                pass

            def step(self, closure=None):
                return None

        class LambdaLR:
            def __init__(self, *args, **kwargs):
                pass

        class Dataset:
            pass

        class DataLoader:
            pass

        class BertTokenizer:
            __module__ = "transformers"

            def __init__(self, vocab_file):
                self.vocab = {}
                path = pathlib.Path(vocab_file)
                if not path.exists():
                    path = ROOT / "scripts" / vocab_file
                with open(path, "r", encoding="utf-8") as handle:
                    for idx, token in enumerate(line.strip() for line in handle if line.strip()):
                        self.vocab[token] = idx

            def tokenize(self, text):
                tokens = []
                for word in text.split():
                    if word in self.vocab:
                        tokens.append(word)
                    elif word.endswith("s") and word[:-1] in self.vocab:
                        tokens.extend([word[:-1], "##s"])
                    else:
                        tokens.append("[UNK]")
                return tokens

            def convert_tokens_to_ids(self, tokens):
                return [self.vocab.get(token, self.vocab["[UNK]"]) for token in tokens]

        for cls_name in ["BertConfig", "BertModel", "BertEncoder", "BertLayerNorm"]:
            cls = type(cls_name, (), {"__module__": "transformers"})
            setattr(fake_transformers, cls_name, cls)
            setattr(fake_modeling_bert, cls_name, cls)
        class BertLMPredictionHead:
            __module__ = "transformers"

            def __init__(self, *args, **kwargs):
                self.transform = lambda value: value

        fake_modeling_bert.BertLMPredictionHead = BertLMPredictionHead
        fake_transformers.BertTokenizer = BertTokenizer
        fake_transformers.__file__ = "/external/site-packages/transformers/__init__.py"
        fake_nn.Module = Module
        fake_nn.Linear = Linear
        fake_optim.AdamW = AdamW
        fake_lr_scheduler.LambdaLR = LambdaLR
        fake_utils_data.Dataset = Dataset
        fake_utils_data.DataLoader = DataLoader
        fake_torch.nn = fake_nn
        fake_torch.optim = fake_optim
        fake_torch.device = lambda value: value
        fake_torch.LongTensor = lambda value: value
        fake_torch.FloatTensor = lambda value: value

        stubs = {
            "numpy": FakeNumpy,
            "torch": fake_torch,
            "torch.nn": fake_nn,
            "torch.nn.functional": fake_functional,
            "torch.optim": fake_optim,
            "torch.optim.lr_scheduler": fake_lr_scheduler,
            "torch.utils.data": fake_utils_data,
            "transformers": fake_transformers,
            "transformers.models.bert.modeling_bert": fake_modeling_bert,
            "ptmodels.external.lamboptimizer.lamb": module("ptmodels.external.lamboptimizer.lamb"),
        }
        stubs["ptmodels.external.lamboptimizer.lamb"].Lamb = AdamW
        stubs["utilities.binaryfile"] = module("utilities.binaryfile")
        stubs["utilities.metricutil"] = module("utilities.metricutil")
        stubs["utilities.metricutil"].roc = lambda *args, **kwargs: 0.0
        stubs["utilities.featureinstance"] = module("utilities.featureinstance")
        stubs["utilities.featureinstance"].l3g = lambda *args, **kwargs: None
        stubs["utilities.featureinstance"].OneHotTokenizer = lambda *args, **kwargs: None
        stubs["utilities.featureinstance"].triletter = object()
        stubs["ptmodels.ptmodel_shortphrases_cdssm"] = module("ptmodels.ptmodel_shortphrases_cdssm")
        stubs["ptmodels.ptmodel_shortphrases_cdssm"].ptmodel_shortphrases_cdssm = object
        stubs["ptmodels.ptmodel_shortphrases_bertpretrain"] = module("ptmodels.ptmodel_shortphrases_bertpretrain")
        stubs["ptmodels.ptmodel_shortphrases_bertpretrain"].ptmodel_shortphrases_bertpretrain = object

        for name, fake in stubs.items():
            sys.modules[name] = fake
        self.fake_modules = list(stubs)

    def test_transformers_compat_imports_external_transformers_package(self):
        self.install_runtime_stubs()
        compat = importlib.import_module("ptmodels.transformers_compat")
        transformers = importlib.import_module("transformers")

        transformers_path = pathlib.Path(transformers.__file__).resolve()
        self.assertNotIn(ROOT, transformers_path.parents)
        self.assertNotIn("ptmodels/external", str(transformers_path))
        self.assertTrue(compat.BertTokenizer.__module__.startswith("transformers"))
        self.assertTrue(compat.BertConfig.__module__.startswith("transformers"))

    def test_model_modules_no_longer_import_vendored_transformers(self):
        self.install_runtime_stubs()
        for module_name in [
            "ptmodels.twinbert_simmodel",
            "ptmodels.ptmodel_shortphrases_bertlite",
            "ptmodels.ptmodel_shortphrases_bertbasedfinetunedsimmodel",
        ]:
            module = importlib.import_module(module_name)
            if hasattr(module, "BertTokenizer"):
                self.assertTrue(module.BertTokenizer.__module__.startswith("transformers"))
            if hasattr(module, "BertConfig"):
                self.assertTrue(module.BertConfig.__module__.startswith("transformers"))

    def test_fixture_shortphrase_wordpiece_parsing_uses_repo_test_data(self):
        self.install_runtime_stubs()
        bertlite = importlib.import_module("ptmodels.ptmodel_shortphrases_bertlite")
        compat = importlib.import_module("ptmodels.transformers_compat")
        fixture_dir = ROOT / "tests" / "fixtures" / "shortphrases"
        tokenizer = compat.BertTokenizer(vocab_file=str(fixture_dir / "vocab.txt"))
        old_tokenizer = bertlite.berttokenizer
        bertlite.berttokenizer = tokenizer
        try:
            labels, qseq, qmask, kseq, kmask = bertlite.parse_shortphrases_to_wordpiecefeatures(
                str(fixture_dir / "pairs.tsv"),
                0,
                2,
                None,
            )
        finally:
            bertlite.berttokenizer = old_tokenizer

        self.assertEqual(labels.tolist(), [1.0, 0.0])
        self.assertEqual(qmask.tolist(), [[1, 1] + [0] * 10, [1, 1] + [0] * 10])
        self.assertEqual(kmask.tolist(), [[1, 1, 1] + [0] * 9, [1, 1] + [0] * 10])
        self.assertEqual(qseq[0, :2].tolist(), tokenizer.convert_tokens_to_ids(["hello", "world"]))
        self.assertEqual(kseq[0, :3].tolist(), tokenizer.convert_tokens_to_ids(["hello", "world", "##s"]))


if __name__ == "__main__":
    unittest.main()
