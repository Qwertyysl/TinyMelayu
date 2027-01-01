# HTTP API

| | |
|---|---|
| `GET /health` | state, workers busy, requests waiting; never asks for a key |
| `GET /v1/voices` | voices, their languages and styles, vocal sounds |
| `GET /v1/models` | the model, its precision and the revision it comes from |
| `POST /v1/audio/speech` | the whole recording |
| `POST /v1/audio/speech/stream` | the same audio in pieces, as it is made |

```json
{"input": "Okay, nanti aku update kau bila dah siap.", "language": "ms", "voice": "malay_female", "format": "wav"}
```

| Field | Values | Without it |
|---|---|---|
| `input` | text, up to 5,000 characters (`--max-chars`) | required |
| `language` | `ms` Malay, `en-my` (or `en`) Malaysian English; each with words of the other | `ms` |
| `voice` | `malay_female`, `malay_male` | `malay_female` |
| `format` or `response_format` | `wav`, `pcm` (16-bit little-endian, mono, 24 kHz) | `wav` |
| `style` or `emotion` | `happy`, `sad`, `whisper`, … see `/v1/voices` | plain |
| `speed` | 0.5 to 2 | 1 |
| `pitch` | -6 to 6 semitones | 0 |
| `pause` | the silence between sentences, times the usual | 1 |
| `seed` | a whole number; the same one gives the same audio | 7 |

Use `language` for the language that most of the text is in. Vocal sounds go in the text: `Alamak [laugh] betul ke?`

Answers carry `x-audio-seconds` and, unless streamed, `x-synthesis-seconds`. A streamed WAV has the largest possible length in its header, because
the real one is not known yet. Errors are `{"error": {"message": "…"}}`: 400 or 422 for a request that cannot be spoken, 401 without the right key,
413 for a body that is too large, 503 with `Retry-After` when the queue is full.

When a client leaves, its request stops. On SIGTERM the service takes no new requests and lets running ones end, for `--grace` seconds at most.
