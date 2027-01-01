The ten test sentences (the first ten lines of `tools/eval_sentences.tsv`) in both voices.

- `nusatts/`: this engine with 4-bit weights. The model now in the repository has 3 bits; on the one text that was
  compared, a Malay listener heard no difference.
- `original/`: the unchanged PyTorch model, as the reference.
- `precision/`: four of the sentences in f32, 8 and 4 bits from the same random numbers, to hear what quantisation does.

The first two use different random numbers, so rhythm and melody differ a little between files of the same name. All of it is synthetic speech.
Nobody has rated these recordings yet: please listen, above all for a Malaysian accent.
