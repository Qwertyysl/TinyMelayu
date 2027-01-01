//! The `nusatts` command.
mod bench;

use anyhow::{bail, Context, Result};
use lexopt::prelude::*;
use nusatts_audio::{pcm16, wav_bytes, wav_header, SAMPLE_RATE};
use nusatts_inference::{Engine, Request, Scratch};
use nusatts_phonemizer::{analyse, phonemize, Lang};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const HELP: &str = "nusatts - Malaysian text to speech, in Rust

  nusatts say [options] TEXT          speak TEXT (or standard input where TEXT is - or left out)
      -o, --output FILE               a WAV file [speech.wav]; - writes to standard output as the audio is made
      -l, --language ms|en-my         Malay or Malaysian English, either with words of the other [ms]
      -v, --voice NAME                malay_female, malay_male [malay_female]
      -s, --style NAME                happy, sad, whisper, ... (see `voices`)
          --speed X                   0.5 to 2 [1]
          --pitch X                   semitones, -6 to 6 [0]
          --pause X                   the silence between sentences, times the usual [1]
          --seed N                    the same number gives the same audio [7]
          --raw                       16-bit samples without a WAV header
  nusatts serve [options]             the HTTP service
          --listen ADDRESS            [127.0.0.1:8080]
          --workers N                 requests spoken at the same time [the number of CPU cores]
          --queue N                   requests that may wait [32]
          --connections N             open full-duplex connections [64]
          --max-chars N               characters in a request [5000]
          --grace SECONDS             for running requests when told to stop [30]
      NUSATTS_API_KEY, when set, is asked of every client
  nusatts voices                      voices, styles, vocal sounds
  nusatts phonemize [-l LANG] TEXT    how TEXT is read: the language of each word and the phonemes
  nusatts info                        where the model file came from
  nusatts bench [options]             measure this machine (see docs/benchmarks.md)
          --sentences FILE            a line each: language, tab, text
          --threads N                 sentences spoken at the same time [1]
  nusatts compare --against FILE      how far the model's numbers are from those of another conversion (f32)
  nusatts convert --input DIR [options]
          --input DIR                 am.pt, voc.pt, meta.json and styles.json of Tiny-TTS
      -o, --output FILE               [models/nusatts.ntts]
          --precision f32|q8|q4|q3       of all weights
          --text P, --decoder P, --vocoder P     of one network [q3, q3, q3]
          --styles all|few|none|LIST  LIST is separated by ; [few]
          --revision HASH             where the files came from, if not the revision this version was written for

  -m, --model FILE                    the model, for every command but convert [NUSATTS_MODEL, or models/nusatts.ntts]
  -h, --help    -V, --version";

#[derive(Default)]
struct Args {
    model: Option<PathBuf>,
    output: Option<PathBuf>,
    input: Option<PathBuf>,
    sentences: Option<PathBuf>,
    against: Option<PathBuf>,
    request: Request,
    text: Vec<String>,
    raw: bool,
    listen: Option<String>,
    workers: Option<usize>,
    queue: Option<usize>,
    max_chars: Option<usize>,
    connections: Option<usize>,
    grace: Option<u64>,
    threads: Option<usize>,
    text_precision: Option<String>,
    decoder: Option<String>,
    vocoder: Option<String>,
    styles: Option<String>,
    revision: Option<String>,
}

fn parse() -> Result<Option<(String, Args)>> {
    let mut p = lexopt::Parser::from_env();
    let (mut command, mut a) = (None, Args::default());
    while let Some(x) = p.next()? {
        match x {
            Short('h') | Long("help") => return Ok(None),
            Short('V') | Long("version") => return Ok(Some(("version".into(), a))),
            Short('m') | Long("model") => a.model = Some(p.value()?.into()),
            Short('o') | Long("output") => a.output = Some(p.value()?.into()),
            Short('l') | Long("language") => a.request.lang = p.value()?.string()?.parse().map_err(anyhow::Error::msg)?,
            Short('v') | Long("voice") => a.request.voice = p.value()?.string()?,
            Short('s') | Long("style") => a.request.style = Some(p.value()?.string()?),
            Long("speed") => a.request.speed = p.value()?.parse()?,
            Long("pitch") => a.request.pitch = p.value()?.parse()?,
            Long("pause") => a.request.pause = p.value()?.parse()?,
            Long("seed") => a.request.seed = p.value()?.parse()?,
            Long("raw") => a.raw = true,
            Long("listen") => a.listen = Some(p.value()?.string()?),
            Long("workers") => a.workers = Some(p.value()?.parse()?),
            Long("queue") => a.queue = Some(p.value()?.parse()?),
            Long("connections") => a.connections = Some(p.value()?.parse()?),
            Long("max-chars") => a.max_chars = Some(p.value()?.parse()?),
            Long("grace") => a.grace = Some(p.value()?.parse()?),
            Long("threads") => a.threads = Some(p.value()?.parse()?),
            Long("sentences") => a.sentences = Some(p.value()?.into()),
            Long("against") => a.against = Some(p.value()?.into()),
            Long("input") => a.input = Some(p.value()?.into()),
            Long("precision") => {
                let all = Some(p.value()?.string()?);
                (a.text_precision, a.decoder, a.vocoder) = (all.clone(), all.clone(), all);
            }
            Long("text") => a.text_precision = Some(p.value()?.string()?),
            Long("decoder") => a.decoder = Some(p.value()?.string()?),
            Long("vocoder") => a.vocoder = Some(p.value()?.string()?),
            Long("styles") => a.styles = Some(p.value()?.string()?),
            Long("revision") => a.revision = Some(p.value()?.string()?),
            Value(v) if command.is_none() => command = Some(v.string()?),
            Value(v) => a.text.push(v.string()?),
            _ => return Err(x.unexpected().into()),
        }
    }
    Ok(command.map(|c| (c, a)))
}

impl Args {
    fn model(&self) -> PathBuf {
        self.model.clone().or_else(|| std::env::var_os("NUSATTS_MODEL").map(Into::into)).unwrap_or_else(|| "models/nusatts.ntts".into())
    }

    fn load(&self) -> Result<Engine> {
        let m = self.model();
        Engine::load(&m).with_context(|| format!("loading the model {} (scripts/get-model.sh makes it)", m.display()))
    }

    fn text(&self) -> Result<String> {
        let t = self.text.join(" ");
        if !t.is_empty() && t != "-" {
            return Ok(t);
        }
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).context("reading the text from standard input")?;
        Ok(s)
    }
}

fn say(mut a: Args) -> Result<()> {
    a.request.text = a.text()?;
    let engine = a.load()?;
    let (start, mut s) = (Instant::now(), Scratch::default());
    let spoken = engine.prepare(&a.request).map_err(anyhow::Error::msg)?;
    let path = a.output.unwrap_or_else(|| "speech.wav".into());
    if path.as_os_str() == "-" {
        let mut out = std::io::stdout().lock();
        if !a.raw {
            out.write_all(&wav_header(None))?;
        }
        // a player that was closed is a reason to stop, not an error
        spoken.stream(0.16, 0.32, &mut s, |w| out.write_all(&pcm16(w)).and_then(|_| out.flush()).is_ok());
        return Ok(());
    }
    let wav = spoken.whole(&mut s, || true).unwrap_or_default();
    let took = start.elapsed().as_secs_f32();
    std::fs::write(&path, if a.raw { pcm16(&wav) } else { wav_bytes(&wav) }).with_context(|| format!("cannot write {}", path.display()))?;
    let seconds = wav.len() as f32 / SAMPLE_RATE as f32;
    eprintln!("{}: {seconds:.2} s of audio in {took:.2} s (real-time factor {:.3})", path.display(), took / seconds);
    Ok(())
}

fn serve(a: Args) -> Result<()> {
    let listen = a.listen.as_deref().unwrap_or("127.0.0.1:8080");
    let config = nusatts_server::Config {
        listen: listen.parse().with_context(|| format!("--listen {listen:?}: expected an address and a port, as 127.0.0.1:8080"))?,
        workers: a.workers.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        queue: a.queue.unwrap_or(32),
        sessions: a.connections.unwrap_or(64),
        max_chars: a.max_chars.unwrap_or(5000),
        api_key: std::env::var("NUSATTS_API_KEY").ok().filter(|k| !k.is_empty()),
        grace: Duration::from_secs(a.grace.unwrap_or(30)),
    };
    nusatts_server::serve(a.load()?, config)
}

fn convert(a: Args) -> Result<()> {
    let p = |x: &Option<String>| x.as_deref().unwrap_or("q3").parse();
    let output = a.output.unwrap_or_else(|| "models/nusatts.ntts".into());
    if let Some(d) = output.parent() {
        std::fs::create_dir_all(d)?;
    }
    nusatts_convert::convert(&nusatts_convert::Options {
        input: a.input.context("--input is needed: the folder with am.pt, voc.pt, meta.json and styles.json")?,
        output: output.clone(),
        text: p(&a.text_precision)?,
        decoder: p(&a.decoder)?,
        vocoder: p(&a.vocoder)?,
        styles: a.styles.unwrap_or_else(|| "few".into()),
        revision: a.revision,
    })?;
    eprintln!("{}: {:.2} MB", output.display(), std::fs::metadata(&output)?.len() as f64 / 1e6);
    Ok(())
}

fn main() -> Result<()> {
    let Some((command, a)) = parse()? else {
        println!("{HELP}");
        return Ok(());
    };
    match command.as_str() {
        "version" => println!("nusatts {}", env!("CARGO_PKG_VERSION")),
        "say" => say(a)?,
        "serve" => serve(a)?,
        "convert" => convert(a)?,
        "bench" => bench::run(&a.model(), a.sentences.as_deref(), a.threads.unwrap_or(1).max(1), &a.request)?,
        "compare" => bench::compare(&a.load()?, &Engine::load(a.against.as_ref().context("--against is needed")?)?, a.sentences.as_deref())?,
        "info" => println!("{}", serde_json::to_string_pretty(&a.load()?.about)?),
        "voices" => {
            let e = a.load()?;
            for v in e.voices() {
                println!("{v} ({})\n  styles: {}", e.languages().join(", "), e.styles(v).join("; "));
            }
            println!("vocal sounds, written as [laugh] in a text: {}", e.sounds().join(", "));
        }
        "phonemize" => {
            let (t, l): (String, Lang) = (a.text()?, a.request.lang);
            println!("{}\n{}", analyse(&t, l).iter().map(|t| format!("{}/{:?}", t.word, t.tag).to_string()).collect::<Vec<_>>().join(" "), phonemize(&t, l));
        }
        c => bail!("unknown command {c:?} (see nusatts --help)"),
    }
    Ok(())
}
