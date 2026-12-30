//! Word assembly, punctuation/quote formatting, and VAD-guided sentence chunking for TinyASR.

use super::vad::{Vad, VadState, CHUNK as VAD_CHUNK};
use super::zipformer::{LangInfo, PackModel, Token, Units};

const SR: usize = 16_000;
const FR: usize = 640; // 40 ms per encoder output frame (25 Hz)
const PAD_FRAMES: usize = 12; // 480 ms pad around speech
const CAP_FRAMES: usize = 500; // 20 s max piece length
const LONG_PAUSE: usize = 75; // 3 s silence ends a sentence
const EOU_PAUSE: usize = 6; // 240 ms pause before consulting EOU head
const MAX_CTX_FRAMES: usize = 100; // 4 s left context

pub const EOU_TOKEN: u32 = 12;

#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
    pub join: bool,
}

#[derive(Clone, Debug, Default)]
struct W {
    w: String,
    t: f64,
    te: f64,
    tw: f64,
    ts: Vec<(usize, f64)>,
    join: bool,
}

fn words_from_tokens(pieces: &[String], tk: &[Token], t0: f64) -> Vec<W> {
    let mut out: Vec<W> = Vec::new();
    for k in tk.iter().filter(|k| k.id != EOU_TOKEN) {
        let p = pieces.get(k.id as usize).map_or("", String::as_str);
        let t = t0 + k.frame as f64 * 0.04;
        match out.last_mut() {
            Some(last) if !p.starts_with('▁') => {
                last.ts.push((last.w.len(), t));
                last.w.push_str(p);
                last.te = t;
                if p.chars().any(char::is_alphanumeric) {
                    last.tw = t;
                }
            }
            _ => out.push(W {
                w: p.replace('▁', ""),
                t,
                te: t,
                tw: t,
                ts: vec![(0, t)],
                join: false,
            }),
        }
    }
    out.retain(|w| !w.w.is_empty());
    out
}

fn wide(c: char) -> bool {
    c >= '\u{2E80}' && c.is_alphabetic()
}

fn char_units(w: W, out: &mut Vec<W>) {
    let ch: Vec<(usize, char)> = w.w.char_indices().collect();
    let run = |c: char| c.is_alphanumeric() && !wide(c);
    let opening = |c: char| matches!(c, '«' | '“' | '「' | '『' | '《' | '(' | '（' | '"');
    let mut cl: Vec<(usize, usize)> = Vec::new();
    let mut a = 0;
    for i in 1..=ch.len() {
        let new = i == ch.len() || {
            let (c, p) = (ch[i].1, ch[i - 1].1);
            !opening(p)
                && (wide(c)
                    || opening(c)
                    || run(c) && !(run(p) || matches!(p, '.' | ',' | ':' | '\'' | '-' | '%')))
        };
        if new {
            cl.push((a, i));
            a = i;
        }
    }
    let time = |bt: usize| w.ts.iter().rev().find(|(o, _)| *o <= bt).map_or(w.t, |x| x.1);
    for (k, &(x, y)) in cl.iter().enumerate() {
        let (b0, b1) = (ch[x].0, ch[y - 1].0);
        let end = if y < ch.len() { ch[y].0 } else { w.w.len() };
        let (t, te) = (time(b0), time(b1));
        out.push(W {
            w: w.w[b0..end].into(),
            t,
            te,
            tw: te,
            ts: vec![(0, t)],
            join: k > 0 || w.join,
        });
    }
}

fn units(ws: Vec<W>, mode: Units) -> Vec<W> {
    match mode {
        Units::Word => ws,
        Units::Char => {
            let mut out = Vec::with_capacity(ws.len());
            for w in ws {
                if w.w.chars().any(wide) {
                    char_units(w, &mut out);
                } else {
                    out.push(w);
                }
            }
            out
        }
        Units::Khmer => ws,
    }
}

fn is_end(w: &str, lang: &LangInfo) -> bool {
    let Some(c) = w.chars().last() else {
        return false;
    };
    matches!(c, '.' | '?' | '!' | '…' | '។' | '؟') || lang.ends.contains(c)
}

fn cap_first(w: &mut W) {
    let mut it = w.w.char_indices();
    if let Some((_, c)) = it.next() {
        if c.is_lowercase() {
            let rest = it.as_str();
            let up: String = c.to_uppercase().collect();
            w.w = format!("{up}{rest}");
        }
    }
}

fn show_quotes(s: String, lang: &LangInfo) -> String {
    let Some((l, r)) = lang.quotes else {
        return s;
    };
    s.replace('«', &l.to_string()).replace('»', &r.to_string())
}

/// Assemble words into final text, honoring `Word::join` (no space before CJK/Khmer units).
pub fn assemble_text(words: &[Word]) -> String {
    let mut out = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

/// Compute per-512-sample Silero VAD probabilities once for an audio clip.
pub fn compute_vad_probs(vad: &Vad, audio: &[f32]) -> Vec<f32> {
    let total_frames = audio.len().div_ceil(FR);
    let padded_len = total_frames * FR;
    let n_chunks = padded_len / VAD_CHUNK;
    let mut probs = Vec::with_capacity(n_chunks);
    let mut vst = VadState::new();
    let mut tmp = [0.0f32; VAD_CHUNK];
    for idx in 0..n_chunks {
        let at = idx * VAD_CHUNK;
        let p = if at + VAD_CHUNK <= audio.len() {
            vad.chunk(&mut vst, &audio[at..at + VAD_CHUNK])
        } else {
            tmp.fill(0.0);
            if at < audio.len() {
                let take = audio.len() - at;
                tmp[..take].copy_from_slice(&audio[at..]);
            }
            vad.chunk(&mut vst, &tmp)
        };
        probs.push(p);
    }
    probs
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StageTiming {
    pub vad_ms: f64,
    pub mel_ms: f64,
    pub embed_ms: f64,
    pub stacks_ms: f64,
    pub dec_ms: f64,
    pub eou_checks: usize,
    pub pieces: usize,
}

/// Transcribe a full 16 kHz mono recording into exact-timestamped words using Silero VAD
/// pause cutting, EOU head (when present), 20 s piece cap, and full-context beam search.
/// If `precomputed_vad` is supplied, reuses those per-512-sample probabilities instead of
/// running Silero VAD again.
pub fn transcribe_recording(
    model: &PackModel,
    vad: &Vad,
    audio: &[f32],
    lang: usize,
    beam: usize,
    precomputed_vad: Option<&[f32]>,
) -> (Vec<Word>, StageTiming) {
    let mut timing = StageTiming::default();
    if audio.is_empty() {
        return (Vec::new(), timing);
    }
    let total_frames = audio.len().div_ceil(FR);
    let mut padded = vec![0.0f32; total_frames * FR];
    padded[..audio.len()].copy_from_slice(audio);

    let owned_probs;
    let vad_probs = match precomputed_vad {
        Some(p) => p,
        None => {
            let t_vad = std::time::Instant::now();
            owned_probs = compute_vad_probs(vad, audio);
            timing.vad_ms = t_vad.elapsed().as_secs_f64() * 1000.0;
            &owned_probs
        }
    };

    // Map per-512-sample probabilities to per-40ms-frame hysteresis speech flags.
    let mut vf = vec![false; total_frames];
    let mut vad_in = false;
    let mut vad_idx = 0usize;
    let (vad_on, vad_off) = (model.vad_on, model.vad_off);
    for (f, slot) in vf.iter_mut().enumerate() {
        let end = (f + 1) * FR;
        while (vad_idx + 1) * VAD_CHUNK <= end && vad_idx < vad_probs.len() {
            let p = vad_probs[vad_idx];
            vad_in = p > vad_on || (vad_in && p > vad_off);
            vad_idx += 1;
        }
        *slot = vad_in;
    }

    let lang_info = &model.langs[lang];
    let mut all_words: Vec<Word> = Vec::new();
    let mut open0 = 0usize;
    let mut ctx_frames = 0usize;
    let mut ended = true;
    let mut last_end = 0.0f64;

    while open0 < total_frames {
        // Skip leading silence.
        let Some(sp) = (open0..total_frames).find(|&f| vf[f]) else {
            break;
        };
        if sp > open0 + PAD_FRAMES {
            open0 = sp.saturating_sub(PAD_FRAMES);
            ctx_frames = 0;
            ended = true;
        }

        // Find end of this piece: long silence (3 s), EOU at pause, or 20 s cap.
        let limit = (open0 + CAP_FRAMES).min(total_frames);
        let mut cut = limit;
        let mut pause_run = 0usize;
        let mut seen_speech = false;
        let mut cut_at_eou = false;
        let mut cached_enc: Option<(Vec<f32>, usize)> = None;

        for f in open0..limit {
            if vf[f] {
                seen_speech = true;
                pause_run = 0;
            } else if seen_speech {
                pause_run += 1;
                if pause_run >= LONG_PAUSE {
                    cut = (f + 1).min(limit);
                    cut_at_eou = true;
                    break;
                }
                if model.has_head() && pause_run == EOU_PAUSE && f + 1 < limit {
                    timing.eou_checks += 1;
                    let s0 = open0.saturating_sub(ctx_frames);
                    let slice = &padded[s0 * FR..(f + 1) * FR];
                    if let Some((enc, te, (m_ms, e_ms, s_ms))) = model.encode_audio_timed(slice, lang) {
                        timing.mel_ms += m_ms;
                        timing.embed_ms += e_ms;
                        timing.stacks_ms += s_ms;
                        let t_h = std::time::Instant::now();
                        let (_, prob) = model.head_on(&enc, te, lang);
                        timing.dec_ms += t_h.elapsed().as_secs_f64() * 1000.0;
                        if let Some(p) = prob {
                            if p >= 0.5 {
                                cut = f + 1;
                                cut_at_eou = true;
                                cached_enc = Some((enc, te));
                                break;
                            }
                        }
                    }
                }
            }
        }
        if !seen_speech {
            break;
        }

        timing.pieces += 1;
        let s0 = open0.saturating_sub(ctx_frames);
        let seg_audio = &padded[s0 * FR..cut * FR];
        let enc_opt = match cached_enc {
            Some(v) => Some(v),
            None => model.encode_audio_timed(seg_audio, lang).map(|(enc, te, (m_ms, e_ms, s_ms))| {
                timing.mel_ms += m_ms;
                timing.embed_ms += e_ms;
                timing.stacks_ms += s_ms;
                (enc, te)
            }),
        };
        let mut ws = if let Some((enc, te)) = enc_opt {
            let t_d = std::time::Instant::now();
            let toks = model.search(&enc, te, lang, beam);
            timing.dec_ms += t_d.elapsed().as_secs_f64() * 1000.0;
            let t0 = (s0 * FR) as f64 / SR as f64;
            let open_t = (open0 * FR) as f64 / SR as f64;
            let mut ws = words_from_tokens(&model.pieces, &toks, t0);
            if ctx_frames > 0 {
                ws.retain(|w| w.t >= open_t - 0.02);
            }
            ws
        } else {
            Vec::new()
        };

        // If we hit the 20 s cap mid-utterance, trim back to the last sentence boundary or longest pause.
        let mut next_open0 = cut;
        let mut next_ctx = 0usize;
        if !cut_at_eou && cut < total_frames && ws.len() > 1 {
            if let Some(idx) = ws.iter().rposition(|w| is_end(&w.w, lang_info)) {
                let end_t = ws[idx].te;
                ws.truncate(idx + 1);
                next_open0 = ((end_t * SR as f64 / FR as f64).ceil() as usize)
                    .clamp(open0 + 1, cut);
                next_ctx = 0;
                cut_at_eou = true;
            } else {
                // Keep up to the largest inter-word gap in the second half.
                let half = ws.len() / 2;
                let mut best_idx = ws.len() - 1;
                let mut best_gap = -1.0f64;
                for i in half..ws.len() - 1 {
                    let gap = ws[i + 1].t - ws[i].te;
                    if gap > best_gap {
                        best_gap = gap;
                        best_idx = i;
                    }
                }
                let end_t = ws[best_idx].te;
                ws.truncate(best_idx + 1);
                next_open0 = ((end_t * SR as f64 / FR as f64).ceil() as usize)
                    .clamp(open0 + 1, cut);
                next_ctx = MAX_CTX_FRAMES.min(next_open0.saturating_sub(open0));
            }
        }

        if ended {
            if let Some(first) = ws.first_mut() {
                cap_first(first);
            }
        }
        let ws = units(ws, lang_info.units);
        for w in ws {
            let start = w.t.max(last_end);
            let end = (w.tw + 0.04).max(start);
            last_end = end;
            all_words.push(Word {
                text: show_quotes(w.w, lang_info),
                start: start as f32,
                end: end as f32,
                join: w.join,
            });
        }

        ended = cut_at_eou || cut >= total_frames;
        open0 = next_open0;
        ctx_frames = next_ctx;
    }

    (all_words, timing)
}
