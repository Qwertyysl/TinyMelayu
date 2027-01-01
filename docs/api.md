# HTTP API

| | |
|---|---|
| `GET /health` | state, workers busy, requests waiting; never asks for a key |
| `GET /v1/voices` | voices, their languages and styles, vocal sounds |
| `GET /v1/models` | the model, its precision and the revision it comes from |
| `POST /v1/audio/speech` | the whole recording |
| `POST /v1/audio/speech/stream` | the same audio in pieces, as it is made |
| `GET /v1/audio/speech/duplex` | WebSocket: text goes in while speech comes out, and can be interrupted |
| `GET /` | a page to try the WebSocket in a browser |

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

Use `language` for the language that most of the text is in. With `ms`, a sentence that is all English is still spoken as Malaysian English. Vocal sounds go in the text: `Alamak [laugh] betul ke?`

Answers carry `x-audio-seconds` and, unless streamed, `x-synthesis-seconds`. A streamed WAV has the largest possible length in its header, because
the real one is not known yet. Errors are `{"error": {"message": "…"}}`: 400 or 422 for a request that cannot be spoken, 401 without the right key,
413 for a body that is too large, 503 with `Retry-After` when the queue is full.

## Full duplex

One WebSocket for a whole conversation. Text may come in pieces of any size, as a language model writes it, while the speech for earlier text goes
out. **The server speaks; it does not listen.** It has no speech recognition. A voice assistant needs that and a language model next to it, and
it is the client that decides when the user has begun to talk and sends `interrupt`.

The client sends JSON text messages:

| Message | |
|---|---|
| `{"type":"config","voice":"malay_male","language":"ms"}` | any of `language`, `voice`, `style`, `speed`, `pitch`, `pause`, `seed`; what is left out goes back to its default. For the text after it; best sent between turns |
| `{"type":"text","text":"Selamat pa"}` | more text. A sentence is spoken once the next word has begun, so that "RM1." can still become "RM1.50" |
| `{"type":"flush"}` | the turn is complete: speak what is left |
| `{"type":"interrupt"}` | stop at once, and forget all text so far |

The server sends sound as binary messages (16-bit little-endian, mono, 24 kHz, no header) and events as JSON:

| Event | |
|---|---|
| `ready` | the connection works; `sample_rate`, `voices` |
| `sentence` | the sound that follows is `text`; it begins `start` seconds into the turn |
| `done` | all sound of the turn was sent; `seconds` |
| `interrupted` | the answer to `interrupt`. No sound of the old turn comes after it |
| `error` | `message`; the connection stays open |

Sound is made faster than it is played, so the client holds some that was not heard yet. **On an interruption it must empty its player itself**,
and ignore binary messages until `interrupted` comes. With `start` it knows which sentences the user really heard. Read the socket all the time,
not only when the player needs more.

- Sentences have at least 4 words, unless a turn ends; longer than 40 words, they are cut. Without an end of sentence or `flush` nothing is spoken.
- Up to `--max-chars` characters may wait to be spoken. More are refused with an error.
- A quiet connection takes no worker. Up to 64 may be open (`--connections`), more get 503. One that is idle for 5 minutes is closed.
- To stop, the server ends the sentences that are complete and closes with code 1001.
- A browser cannot send the `Authorization` header here. It gives the key as a protocol: `new WebSocket(url, ["nusatts", "key." + key])`, for keys
  of letters, digits, `-`, `.` and `_`. Without a key on the server, only pages from the server itself may connect, so that no website you
  visit can use it. Programs are not affected.

## Ending

When a client leaves, its request stops. On SIGTERM the service takes no new requests and lets running ones end, for `--grace` seconds at most.
