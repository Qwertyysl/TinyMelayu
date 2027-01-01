The ten test sentences (the first ten lines of `tools/eval_sentences.tsv`) in both voices.

- `nusatts/`: this engine with `models/nusatts.ntts` (4 bits, 24.9 MB).
- `original/`: the unchanged PyTorch model, as the reference.
- `precision/`: four of the sentences in f32, 8 and 4 bits from the same random numbers, to hear what quantisation does.

The first two use different random numbers, so rhythm and melody differ a little between files of the same name. All of it is synthetic speech.
Nobody has rated these recordings yet: please listen, above all for a Malaysian accent.
