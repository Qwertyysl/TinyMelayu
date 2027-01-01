`nusatts.ntts` is Tiny-TTS `xl` (Apache-2.0, see ../NOTICE) with 4-bit weights: 24.9 MB, two Malaysian voices, Malay and Malaysian English.

`scripts/get-model.sh` replaces it with one made from the newest published revision. `PRECISION=q8 scripts/get-model.sh` makes the 42 MB
version, which is closer to the original and about a quarter faster. The fp32 original is not stored here; the script downloads it.
