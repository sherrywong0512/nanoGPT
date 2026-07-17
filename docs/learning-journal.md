# Learning checklist

This file separates repository evidence from personal understanding. Do not mark an item complete merely because AI generated the related code or explanation.

## Understand

- [ ] I can explain why text must be converted to integer IDs.
- [ ] I can trace one batch from `train.bin` through `get_batch()` into the model.
- [ ] I can explain embeddings, causal attention, MLP, residual connections, and the language-model head in plain language.
- [ ] I can explain what cross-entropy loss measures.
- [ ] I can explain why backpropagation and the optimizer are separate steps.
- [ ] I can trace how a checkpoint is saved and later used by `sample.py`.

## Reproduce

- [ ] I created the virtual environment myself.
- [ ] I ran a new baseline under a new run name.
- [ ] I found the raw stdout, parsed metrics, manifest, and summary.
- [ ] I reproduced the comparison and dashboard commands.
- [ ] I can explain why an existing run is not overwritten.

## Evaluate

- [ ] I can explain the experiment's single changed config variable.
- [ ] I can explain why the mean timing was misleading and why the median was added.
- [ ] I can state all five limitations in the experiment report without notes.
- [ ] I can explain why lower validation loss does not automatically mean a better product.

## Connect to Agent engineering

- [ ] I can explain how `run`, `compare`, and `dashboard` resemble tools an Agent could call.
- [ ] I can explain why structured outputs are safer than asking a model to invent metrics from prose logs.
- [ ] I can propose one approval boundary before an Agent starts a costly training run.

