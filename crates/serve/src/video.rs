//! Local, bounded MP4 input. The subprocess receives a seekable descriptor,
//! never a path, URL or arbitrary filter expression supplied by the client.
use crate::decisions::{MAX_BODY_BYTES, MAX_IMAGE_BYTES};
use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub(crate) fn available() -> bool {
    ["ffprobe", "ffmpeg"].iter().all(|name| {
        Command::new(name)
            .args(["-hide_banner", "-protocols"])
            .stderr(Stdio::null())
            .output()
            .is_ok_and(|s| {
                s.status.success()
                    && String::from_utf8_lossy(&s.stdout)
                        .lines()
                        .take_while(|line| !line.starts_with("Output:"))
                        .any(|line| line.trim() == "fd")
            })
    })
}

pub(crate) fn inline(url: &str) -> Result<Vec<u8>> {
    let data = url
        .strip_prefix("data:video/mp4;base64,")
        .context("expected inline base64 MP4 video")?;
    let bytes = crate::decisions::decode_base64(data).map_err(anyhow::Error::msg)?;
    ensure!(
        bytes.len() <= MAX_IMAGE_BYTES,
        "video exceeds media byte limit"
    );
    ensure!(is_mp4(&bytes), "expected an MP4 file type box");
    Ok(bytes)
}

pub(crate) fn is_mp4(data: &[u8]) -> bool {
    data.get(4..8) == Some(b"ftyp")
}

fn capture(mut command: Command, input: &mut File, limit: usize) -> Result<Vec<u8>> {
    input.rewind()?;
    let mut output = tempfile::tempfile()?;
    let mut child = command
        .stdin(input.try_clone()?)
        .stdout(output.try_clone()?)
        .stderr(Stdio::null())
        .spawn()?;
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() >= Duration::from_secs(30) {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("video decode time limit exceeded");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    ensure!(status.success(), "could not decode MP4 video track");
    ensure!(
        output.metadata()?.len() <= limit as u64,
        "video decoder exceeded byte budget"
    );
    output.rewind()?;
    let mut bytes = Vec::new();
    output.read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub(crate) struct Frames {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub rate: f64,
}
impl Frames {
    pub fn stride(&self) -> usize {
        self.width as usize * self.height as usize * 3
    }
}

/// At two samples per second, a pair describes one second. For long clips
/// choose a lower uniform rate over the entire duration before decoding.
pub(crate) fn decode(bytes: &[u8], remaining: usize, stills: bool) -> Result<Frames> {
    let mut input = tempfile::tempfile()?;
    input.write_all(bytes)?;
    let mut probe = Command::new("ffprobe");
    probe.args([
        "-v",
        "error",
        "-protocol_whitelist",
        "fd",
        "-f",
        "mov",
        "-max_pixels",
        "8847360",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,duration:stream_side_data=rotation",
        "-of",
        "json",
        "fd:",
    ]);
    let metadata: serde_json::Value =
        serde_json::from_slice(&capture(probe, &mut input, MAX_IMAGE_BYTES)?)?;
    let stream = &metadata["streams"][0];
    let duration = stream["duration"]
        .as_str()
        .context("missing video duration")?
        .parse::<f64>()?;
    let mut w = stream["width"].as_u64().unwrap_or_default();
    let mut h = stream["height"].as_u64().unwrap_or_default();
    ensure!(
        duration.is_finite()
            && duration > 0.
            && w > 0
            && h > 0
            && w.saturating_mul(h) <= 4096 * 2160,
        "invalid duration or video exceeds 4K"
    );
    if stream["side_data_list"][0]["rotation"]
        .as_i64()
        .unwrap_or_default()
        % 180
        != 0
    {
        std::mem::swap(&mut w, &mut h);
    }
    // The 320px control exercises a 10x10 merged grid, retaining aspect ratio.
    let scale = (320. / w.max(h) as f64).min(1.);
    let width = ((w as f64 * scale).round() as u32).max(1);
    let height = ((h as f64 * scale).round() as u32).max(1);
    let stride = 3 * width as usize * height as usize;
    // A 320px side gives at most 10 merged rows per axis. Each span also
    // has two special tokens and a timestamp (at most one BPE ID per byte).
    let label = format!("<{duration:.1} seconds>").len();
    // Inkling uses a 40px grid and opens/closes separate user messages
    // for each frame. Reserve six special tokens for both boundaries.
    let pair_cost = if stills {
        2 * (8 * 8 + 6 + label)
    } else {
        10 * 10 + 2 + label
    };
    let max_pairs = (remaining / pair_cost).min(MAX_BODY_BYTES / (2 * stride));
    ensure!(max_pairs > 0, "insufficient context for a video frame pair");
    let rate = 2f64.min((max_pairs * 2) as f64 / duration);
    let limit = ((duration * rate).ceil() as usize).min(2 * max_pairs);
    let mut ff = Command::new("ffmpeg");
    ff.args([
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "fd",
        "-f",
        "mov",
        "-max_pixels",
        "8847360",
        "-threads",
        "1",
        "-i",
        "fd:",
        "-map",
        "0:v:0",
        "-vf",
        &format!("fps={rate:.12}:round=up,scale={width}:{height}"),
        "-frames:v",
        &limit.to_string(),
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]);
    let rgb = capture(ff, &mut input, MAX_BODY_BYTES)?;
    ensure!(
        !rgb.is_empty() && rgb.len() % stride == 0,
        "incomplete RGB video frame"
    );
    Ok(Frames {
        width,
        height,
        rgb,
        rate,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn disabled_video_cannot_become_a_text_only_request() {
        let v = serde_json::json!([{"role":"user","content":[{"type":"video_url"}]}]);
        assert!(crate::http::parse_messages_mm(&v, false).is_err());
    }

    #[test]
    fn only_inline_mp4_is_accepted() {
        assert!(super::inline("https://example.com/file.mp4").is_err());
        assert!(super::inline("data:video/mp4;base64,YWJj").is_err());
    }
}
