//! Directory for the Apple silicon FV51 checkpoint. Shapes describe packed storage.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

#[derive(Debug, Deserialize)]
pub struct Tensor {
    pub name: String,
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
}

#[derive(Deserialize)]
struct Header {
    format: String,
    entries: Vec<Tensor>,
}

pub const DRAFT_FILE: &str = "neutrino-2-draft-mac-v4.weights";

pub type Directory = BTreeMap<String, Tensor>;

pub fn open(path: &Path) -> Result<Directory> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    parse(file, size, false)
}

/// Open the optional v4 EAGLE3 draft checkpoint (`FEAG3M01` magic).
pub fn open_draft(path: &Path) -> Result<Directory> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    parse(file, size, true)
}

/// Parse a complete image in memory (used by tests).
#[cfg(test)]
pub(crate) fn parse_bytes(data: &[u8], draft: bool) -> Result<Directory> {
    parse(data, data.len() as u64, draft)
}

pub mod host;

fn parse(mut file: impl Read, size: u64, draft: bool) -> Result<Directory> {
    let mut magic = [0; 8];
    let mut length = [0; 8];
    file.read_exact(&mut magic)?;
    let (signature, format) = if draft {
        (b"FEAG3M01", "fermion_v51_eagle3_v2_nf4_mac_v2")
    } else {
        (b"FV51MAC1", "fermion_v51_mac_v1")
    };
    ensure!(&magic == signature, "unexpected Neutrino checkpoint type");
    file.read_exact(&mut length)?;
    let len = u64::from_le_bytes(length);
    ensure!(
        len <= 4 * 1024 * 1024 - 16 && len + 16 <= size,
        "invalid FV51 header length"
    );
    let mut json = vec![0; len as usize];
    file.read_exact(&mut json)?;
    let mut header: Header = serde_json::from_slice(&json)?;
    ensure!(
        header.format == format && !header.entries.is_empty(),
        "invalid FV51 directory"
    );
    header.entries.sort_unstable_by_key(|t| t.offset);
    let mut end = 16 + len;
    let mut index = Directory::new();
    for t in header.entries {
        let width: u64 = match t.dtype.as_str() {
            "<f4" | "<u4" | "<i4" => 4,
            "<f2" => 2,
            "|u1" | "|i1" => 1,
            other => bail!("unsupported FV51 dtype {other}"),
        };
        let bytes = t.shape.iter().try_fold(width, |n, &d| n.checked_mul(d));
        ensure!(
            bytes == Some(t.nbytes) && t.nbytes > 0,
            "bad size for {}",
            t.name
        );
        ensure!(t.offset >= end, "overlap at {}", t.name);
        end = t
            .offset
            .checked_add(t.nbytes)
            .context("tensor range overflow")?;
        ensure!(end <= size, "truncated tensor {}", t.name);
        ensure!(
            !t.name.is_empty() && index.insert(t.name.clone(), t).is_none(),
            "empty or duplicate tensor name"
        );
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn draft_requires_its_own_magic_and_layout() {
        let header = json!({
            "format": "fermion_v51_eagle3_v2_nf4_mac_v2",
            "entries": [{"name":"vocab_ids","offset":512,"nbytes":8,"dtype":"<i4","shape":[2]}]
        })
        .to_string();
        let mut data = b"FEAG3M01".to_vec();
        data.extend((header.len() as u64).to_le_bytes());
        data.extend(header.as_bytes());
        assert_eq!(parse(&data[..], 520, true).unwrap()["vocab_ids"].nbytes, 8);
        assert!(parse(&data[..], 519, true).is_err());
        assert!(parse(&data[..], 520, false).is_err());
        data[..8].copy_from_slice(b"FV51MAC1");
        assert!(parse(&data[..], 520, false).is_err());
        assert!(parse(&data[..], 520, true).is_err());
    }

    #[test]
    fn bounded_directory() {
        let a = json!({"name":"a","offset":512,"nbytes":8,"dtype":"<f2","shape":[2,2]});
        let check = |entries| {
            let json = json!({"format":"fermion_v51_mac_v1","entries":entries}).to_string();
            let mut buf = b"FV51MAC1".to_vec();
            buf.extend((json.len() as u64).to_le_bytes());
            buf.extend(json.as_bytes());
            parse(buf.as_slice(), 528, false)
        };
        assert_eq!(check(json!([a])).unwrap()["a"].offset, 512);
        for (field, value) in [
            ("offset", json!(0)),
            ("offset", json!(521)),
            ("offset", json!(u64::MAX)),
            ("shape", json!([u64::MAX, 2])),
            ("dtype", json!("unknown")),
            ("nbytes", json!(7)),
        ] {
            let mut bad = a.clone();
            bad[field] = value;
            assert!(check(json!([bad])).is_err());
        }
        let mut b = a.clone();
        b["offset"] = json!(520);
        assert!(check(json!([a, b])).is_err());
        b["name"] = json!("b");
        b["offset"] = json!(516);
        assert!(check(json!([a, b])).is_err());
    }
}

#[cfg(all(target_os = "macos", feature = "vulkan"))]
pub mod metal;
