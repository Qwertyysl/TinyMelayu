# Talking with the voice

The page can also hold a conversation: a small language model answers, and the voice speaks the answer while it is being written. Both run on a
CPU. `.github/workflows/talk.yml` runs them on a GitHub runner for 15 to 60 minutes.

## On GitHub

1. Once: Settings > Secrets and variables > Actions > New repository secret, named `TALK_KEY`, with a password of at least 12 characters.
2. Get the workflow onto `main`; GitHub offers the button only then.
3. Actions > Talk > Run workflow. After some minutes the step "Open the page" shows a link ending in `trycloudflare.com`. Open it, type the password.

To end it early, cancel the run. Each session has a new link.

- **It is for short tests.** GitHub's terms allow its runners for testing the project in the repository, and not as a server for an application.
  So a session starts only by hand, one at a time, and ends by itself.
- **The link is not secret.** Anyone can read the log of a public repository. The page opens for everybody; the language model answers only with
  the password.
- **Messages** pass through Cloudflare, which makes the link, to the runner. Nothing is kept there when the session ends. The voice itself is
  still made in your browser.

## On your own machine

```sh
llama-server -m gemma-4-E2B_q4_0-it.gguf -c 4096 -np 1 --jinja &      # from llama.cpp, listens on 127.0.0.1:8080
npm install --no-save ws && scripts/build-site.sh
LLM_NAME="Gemma 4 E2B" node scripts/talk.mjs                          # http://127.0.0.1:8090
```

## Which language model

Eleven were asked the same seven things in Malay, mixed Malay and English, and English (1 January 2027, 4-bit files, one answer each, read by
the developer's assistant and not by a panel). Speed is on two threads of a 2.1 GHz Xeon that ran a second model at the same time.

| Model | File | Tokens a second | Malay |
|---|---|---|---|
| **Gemma 4 E2B, QAT** (default) | 3.3 GB | 11.1 | natural, to the point |
| SEA-LION v5 E2B | 3.4 GB | 8 | natural, to the point |
| Qwen3.5 4B | 3.0 GB | 5.4 | mostly natural, slow |
| Malaysian Llama 3.2 3B | 2.2 GB | 6.2 | very colloquial; claimed to have checked a hotel booking |
| Qwen3.5 2B | 1.2 GB | 12 | wrong and odd answers |
| Sailor2 1B, LFM3 1.7B, Qwen3.5 0.8B, Malaysian Gemma 3 1B, Llama 3.2 1B and Qwen2.5 1.5B | 0.5 to 1.1 GB | 13 to 24 | often nonsense, Indonesian, or lists |

None of 1.2 GB or less could hold a conversation in Malay, which is why the model is not in the browser. The chosen one is still small: it gets
facts wrong, and it did not name Malaysia's capital when asked.
