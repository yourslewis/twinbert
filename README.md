# twinbert

TwinBERT is a PyTorch research codebase for training and evaluating BERT-style phrase-pair similarity models. The repository contains dataset loaders, model definitions, legacy training scripts, and lightweight tests for import and fixture behavior.

## Repository Layout

- `scripts/datasets/`: dataset abstractions and shortphrase text/binary loaders.
- `scripts/ptmodels/`: PyTorch model wrappers, TwinBERT similarity modules, optimizers, and compatibility code.
- `scripts/utilities/`: token vocabularies and feature utilities used by the training scripts.
- `scripts/unittests/`: original script-style training examples.
- `tests/`: focused automated tests and small fixtures that can run without private datasets.

## Dependencies

The code expects a Python environment with the runtime ML stack installed:

- Python 3.9+
- `torch`
- `transformers`
- `numpy`

This repo no longer imports BERT classes from the vendored `ptmodels.external.bertutils.pytorch_pretrained_bert` implementation. Current model code imports Hugging Face classes through `scripts/ptmodels/transformers_compat.py`, which resolves the installed external `transformers` package.

## Running Tests

From the repository root:

```bash
python -m unittest tests.test_transformers_upgrade -v
```

The focused test suite verifies that:

- TwinBERT resolves tokenizer/config classes from the external Hugging Face `transformers` package rather than the local vendored implementation.
- Model modules import through the compatibility layer.
- The checked-in shortphrase TSV and vocab fixtures parse into expected labels, token ids, and masks.

The tests include runtime stubs so the import-path and fixture behavior can be checked in minimal CI environments. Real training or inference still requires the dependencies above.

## Test Data

Small public fixtures live in `tests/fixtures/shortphrases/`:

- `pairs.tsv`: tab-separated rows with `label`, `query`, and `key` phrase fields.
- `vocab.txt`: a tiny BERT-style vocabulary used by the fixture parser test.

Private or large production datasets should not be committed. Point the dataset loaders at external data paths when running training scripts.

## Notes For Training

Most training entry points under `scripts/unittests/` are legacy script-style examples with machine-specific defaults. Treat them as references and override paths, device settings, batch sizes, and checkpoint locations for your environment.
