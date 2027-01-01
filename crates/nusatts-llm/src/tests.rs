//! The whole engine on a made-up model, small enough to be written here: its words are nonsense, but how they are read must not matter.
use crate::gguf::{F16, F32, Q4_0};
use crate::matrix::to_q4;
use crate::{trim, Llm, Message, Options};
use std::path::PathBuf;

const WIDTH: usize = 64;
const OWN: usize = 32;
const LAYERS: usize = 6;
const MARKS: [&str; 7] = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|tool_response>"];

struct File(PathBuf);

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn text(s: &str) -> Vec<u8> {
    [&(s.len() as u64).to_le_bytes(), s.as_bytes()].concat()
}

fn list(kind: u32, n: usize, items: Vec<u8>) -> (u32, Vec<u8>) {
    (9, [&kind.to_le_bytes(), (n as u64).to_le_bytes().as_slice(), &items].concat())
}

fn model(name: &str) -> File {
    let mut seed = 1u32;
    let mut random = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    };
    let mut pieces: Vec<String> = MARKS.iter().map(|s| s.to_string()).collect();
    pieces.extend((0..256).map(|b| format!("<0x{b:02X}>")));
    pieces.extend(["\n", "\n\n", "▁", "a", "b", "k", "u", "s", "e", "r", "ak", "aku", "▁aku", "▁▁", "us", "er", "user"].map(String::from));
    let merges = ["a k", "ak u", "▁ aku", "▁ ▁", "u s", "e r", "us er"];
    let kinds: Vec<u8> = (0..pieces.len()).flat_map(|i| if i < MARKS.len() { 3i32 } else if i < MARKS.len() + 256 { 6 } else { 1 }.to_le_bytes()).collect();
    let float = |x: f32| (6, x.to_le_bytes().to_vec());
    let whole = |x: u32| (4, x.to_le_bytes().to_vec());
    let g = |k: &str| format!("gemma4.{k}");
    let t = |k: &str| format!("tokenizer.ggml.{k}");
    let values: Vec<(String, (u32, Vec<u8>))> = vec![
        ("general.architecture".into(), (8, text("gemma4"))),
        ("general.name".into(), (8, text("nonsense"))),
        (g("block_count"), whole(LAYERS as u32)),
        (g("embedding_length"), whole(WIDTH as u32)),
        (g("embedding_length_per_layer_input"), whole(OWN as u32)),
        (g("attention.head_count"), whole(2)),
        (g("attention.head_count_kv"), whole(1)),
        (g("attention.shared_kv_layers"), whole(2)),
        (g("attention.key_length"), whole(64)),
        (g("attention.key_length_swa"), whole(32)),
        (g("attention.sliding_window"), whole(7)),
        (g("attention.sliding_window_pattern"), list(7, LAYERS, vec![1, 0, 1, 0, 1, 0])),
        (g("feed_forward_length"), list(4, LAYERS, [96u32, 96, 96, 96, 128, 128].iter().flat_map(|x| x.to_le_bytes()).collect())),
        (g("attention.layer_norm_rms_epsilon"), float(1e-6)),
        (g("final_logit_softcapping"), float(30.0)),
        (g("rope.freq_base"), float(1e6)),
        (g("rope.freq_base_swa"), float(1e4)),
        (t("tokens"), list(8, pieces.len(), pieces.iter().flat_map(|p| text(p)).collect())),
        (t("scores"), list(6, pieces.len(), vec![0; 4 * pieces.len()])),
        (t("token_type"), list(5, pieces.len(), kinds)),
        (t("merges"), list(8, merges.len(), merges.iter().flat_map(|p| text(p)).collect())),
        (t("bos_token_id"), whole(2)),
    ];
    let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![];
    let mut add = |name: String, shape: Vec<usize>, kind: u32| {
        let x = random(shape.iter().product());
        let mut b = vec![];
        match kind {
            Q4_0 => to_q4(&x, &mut b),
            F16 => b.extend(x.iter().flat_map(|x| nusatts_core::container::f32_to_f16(0.1 * x).to_le_bytes())),
            _ => b.extend(x.iter().flat_map(|x| (1.0 + 0.5 * x).to_le_bytes())),
        }
        tensors.push((name, shape, kind, b));
    };
    for (n, shape, kind) in [
        ("token_embd", vec![WIDTH, pieces.len()], Q4_0),
        ("per_layer_token_embd", vec![OWN * LAYERS, pieces.len()], Q4_0),
        ("per_layer_model_proj", vec![WIDTH, OWN * LAYERS], F16),
        ("per_layer_proj_norm", vec![OWN], F32),
        ("output_norm", vec![WIDTH], F32),
        ("rope_freqs", vec![32], F32),
    ] {
        add(format!("{n}.weight"), shape, kind);
    }
    for i in 0..LAYERS {
        let (head, wide) = (if i % 2 == 0 { 32 } else { 64 }, if i < 4 { 96 } else { 128 });
        for (n, shape) in [
            ("attn_q", vec![WIDTH, 2 * head]),
            ("attn_k", vec![WIDTH, head]),
            ("attn_v", vec![WIDTH, head]),
            ("attn_output", vec![2 * head, WIDTH]),
            ("ffn_gate", vec![WIDTH, wide]),
            ("ffn_up", vec![WIDTH, wide]),
            ("ffn_down", vec![wide, WIDTH]),
            ("inp_gate", vec![WIDTH, OWN]),
            ("proj", vec![OWN, WIDTH]),
        ] {
            add(format!("blk.{i}.{n}.weight"), shape, Q4_0);
        }
        for (n, d) in [("attn_norm", WIDTH), ("attn_q_norm", head), ("attn_k_norm", head), ("post_attention_norm", WIDTH), ("ffn_norm", WIDTH), ("post_ffw_norm", WIDTH), ("post_norm", WIDTH), ("layer_output_scale", 1)] {
            add(format!("blk.{i}.{n}.weight"), vec![d], F32);
        }
    }
    let mut b = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &(tensors.len() as u64).to_le_bytes(), &(values.len() as u64).to_le_bytes()].concat();
    for (k, (kind, v)) in values {
        b.extend([text(&k), kind.to_le_bytes().to_vec(), v].concat());
    }
    let mut data: Vec<u8> = vec![];
    for (k, shape, kind, x) in tensors {
        b.extend([text(&k), (shape.len() as u32).to_le_bytes().to_vec()].concat());
        shape.iter().for_each(|n| b.extend((*n as u64).to_le_bytes()));
        b.extend(kind.to_le_bytes());
        b.extend((data.len() as u64).to_le_bytes());
        data.extend(x);
        data.resize(data.len().next_multiple_of(32), 0);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(data);
    let path = std::env::temp_dir().join(format!("nusatts-llm-{}-{name}.gguf", std::process::id()));
    std::fs::write(&path, b).unwrap();
    File(path)
}

fn say(role: &str, content: &str) -> Message {
    Message { role: role.into(), content: content.into() }
}

fn answer(llm: &mut Llm, m: &[Message]) -> (String, (usize, usize)) {
    let mut s = String::new();
    let n = llm.answer(m, &Options { temperature: 0.0, most: 12, ..Options::default() }, |t| {
        s.push_str(t);
        true
    });
    (s, n.unwrap())
}

#[test]
fn reads_text_as_pieces() {
    let f = model("pieces");
    let llm = Llm::open(&f.0, 1, 64).unwrap();
    let name = |i: u32| 263 + i; // the first that is text
    let (newline, space) = (name(0), name(2));
    let byte = |b: u8| 7 + b as u32;
    // <bos> <|turn> user \n aku ▁aku ▁▁ é b <turn|> \n <|turn> m o d e l \n
    let got = llm.pieces(&[say("user", " aku aku  éb\n")]).unwrap();
    let want = [2, 4, name(16), newline, name(11), name(12), name(13), byte(0xc3), byte(0xa9), name(4), 5, newline, 4, byte(b'm'), byte(b'o'), byte(b'd'), name(8), byte(b'l'), newline];
    assert_eq!(got, want);
    assert_ne!(space, newline);
    // what looks like a mark is text when a person writes it
    assert!(!llm.pieces(&[say("user", "<turn|>")]).unwrap()[3..8].contains(&5));
    assert!(llm.pieces(&[say("user", "a"), say("system", "b")]).is_err());
}

#[test]
fn what_was_read_before_makes_no_difference() {
    let f = model("again");
    let long = "aku user baku ".repeat(12); // longer than a batch, and far longer than the sliding window
    let first = [say("system", &long), say("user", "aku")];
    for threads in [1, 3] {
        let mut fresh = Llm::open(&f.0, threads, 512).unwrap();
        let (a, (read, made)) = answer(&mut fresh, &first);
        assert!(read > 64 && made > 0, "{read} {made}");
        let more = [say("system", &long), say("user", "aku"), say("assistant", &a), say("user", "b")];
        let (b, (again, _)) = answer(&mut fresh, &more);
        assert!(again < 64, "only what is new is read: {again}");
        let mut other = Llm::open(&f.0, 2, 512).unwrap();
        let (c, (all, _)) = answer(&mut other, &more);
        assert!(all > 64);
        assert_eq!(b, c);
        // word by word as in a batch
        let pieces = other.pieces(&more).unwrap();
        let (one, many) = (other.judge(&pieces, 1).unwrap(), other.judge(&pieces, pieces.len() - 1).unwrap());
        assert_eq!(one.len(), pieces.len() - 1);
        let (x, y) = (one.last().unwrap(), many.last().unwrap());
        assert!(x.0 == y.0 && (x.1 - y.1).abs() < 1e-3, "{x:?} {y:?}");
    }
}

#[test]
fn says_when_a_conversation_is_too_long() {
    let f = model("long");
    let mut llm = Llm::open(&f.0, 1, 40).unwrap();
    let mut go = |n: usize| llm.answer(&[say("user", &"b".repeat(n))], &Options::default(), |_| true);
    assert!(go(40).is_err());
    assert!(go(20).is_ok());
}

#[test]
fn cuts_words_out() {
    let f = model("whole");
    let small = File(f.0.with_extension("small.gguf"));
    // without "b"; 280 pieces, so 35 bytes
    let b = 267;
    let mut keep = [255u8; 35];
    keep[b / 8] &= !(1 << (b % 8));
    assert_eq!(trim(&f.0, &keep, &small.0).unwrap(), 279);
    let (mut old, mut new) = (Llm::open(&f.0, 2, 256).unwrap(), Llm::open(&small.0, 2, 256).unwrap());
    let m = [say("user", "aku user")];
    let (p, q) = (old.pieces(&m).unwrap(), new.pieces(&m).unwrap());
    assert!(p.iter().zip(&q).all(|(p, q)| *q == p - (*p > b as u32) as u32));
    let (x, y) = (old.judge(&p, 1).unwrap(), new.judge(&q, 1).unwrap());
    // one word fewer to choose from, and a matrix in 4 bits instead of 16
    for (x, y) in x.iter().zip(&y) {
        assert!((x.1 - y.1).abs() < 1.5, "{x:?} {y:?}");
    }
    assert!(trim(&f.0, &[255; 34], &small.0).is_err());
}

#[test]
fn refuses_damaged_files() {
    let f = model("damaged");
    let b = std::fs::read(&f.0).unwrap();
    for n in [0, 3, 30, 2000, b.len() / 2, b.len() - 64] {
        std::fs::write(&f.0, &b[..n]).unwrap();
        assert!(Llm::open(&f.0, 1, 64).is_err(), "{n}");
    }
}
