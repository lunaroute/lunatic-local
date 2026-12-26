//! Test-support reader for the Caramel-2 golden fixtures (numpy `.npy`, f32 or f64).

use anyhow::{bail, Context, Result};
use std::path::Path;

/// Read a little-endian `.npy` file (`<f4` or `<f8`), returning `(shape, data as f32)`.
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure_npy_magic(&bytes, path)?;
    let (hdr_len, hdr_start) = header_bounds(&bytes, path)?;
    let hdr = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len])?;
    let descr = hdr
        .split("'<")
        .nth(1)
        .and_then(|s| s.split('\'').next())
        .with_context(|| format!("npy header has no descr: {hdr}"))?;
    let f64 = match descr {
        "f4" => false,
        "f8" => true,
        other => bail!("{}: unsupported npy dtype '<{other}' (expected f4 or f8)", path.display()),
    };
    let shape = parse_shape(hdr)?;
    let n: usize = shape.iter().product();
    let data = &bytes[hdr_start + hdr_len..];
    let out = if f64 {
        ensure_n(data, n, 8, path)?;
        data.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect()
    } else {
        ensure_n(data, n, 4, path)?;
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    Ok((shape, out))
}

fn ensure_n(data: &[u8], n: usize, width: usize, path: &Path) -> Result<()> {
    if data.len() < n * width {
        bail!("{}: npy data truncated ({} bytes, need {})", path.display(), data.len(), n * width);
    }
    Ok(())
}

fn ensure_npy_magic(bytes: &[u8], path: &Path) -> Result<()> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("bad npy magic in {}", path.display());
    }
    Ok(())
}

fn header_bounds(bytes: &[u8], path: &Path) -> Result<(usize, usize)> {
    match bytes[6] {
        1 => Ok((u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)),
        2 | 3 => Ok((u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, 12)),
        other => bail!("{}: unsupported npy version {other}", path.display()),
    }
}

fn parse_shape(hdr: &str) -> Result<Vec<usize>> {
    let s = hdr
        .split("shape")
        .nth(1)
        .and_then(|s| s.split('(').nth(1))
        .and_then(|s| s.split(')').next())
        .context("npy header has no shape")?;
    Ok(s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<usize>().with_context(|| format!("npy shape token '{t}'")))
        .collect::<Result<Vec<_>>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npy(descr: &str, shape: &[usize], body: &[u8]) -> Vec<u8> {
        let shape_txt = format!("({}, )", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "));
        let mut hdr = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_txt}, }}");
        // v1: 10-byte prefix; total prefix + header must be a multiple of 64 and end with '\n'.
        while (10 + hdr.len() + 1) % 64 != 0 {
            hdr.push(' ');
        }
        hdr.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn read_npy_reads_f32_and_f64() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f32p = dir.path().join("a.npy");
        std::fs::write(
            &f32p,
            &npy("<f4", &[2, 3], &[1.5f32, -2.25, 3.0, 0.0, 7.5, 8.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()),
        )?;
        let (shape, data) = read_npy(&f32p)?;
        assert_eq!(shape, vec![2, 3]);
        assert_eq!(data, vec![1.5, -2.25, 3.0, 0.0, 7.5, 8.0]);

        let f64p = dir.path().join("b.npy");
        std::fs::write(
            &f64p,
            &npy("<f8", &[3], &[1.0f64, 0.5, -0.25].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
        )?;
        let (shape, data) = read_npy(&f64p)?;
        assert_eq!(shape, vec![3]);
        assert_eq!(data, vec![1.0, 0.5, -0.25]);

        let bad = dir.path().join("c.npy");
        std::fs::write(&bad, &npy("<i4", &[1], &[0, 0, 0, 0]))?;
        let err = read_npy(&bad).unwrap_err().to_string();
        assert!(err.contains("unsupported npy dtype"), "{err}");
        Ok(())
    }
}

#[cfg(test)]
mod fixture_tests {
    use super::*;

    fn fixture_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2")
    }

    #[test]
    fn fixture_manifest_matches_files() -> Result<()> {
            let dir = fixture_dir();
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json"))?)?;
        let files = manifest["files"].as_object().context("manifest has no files")?;
        assert!(files.len() >= 60, "expected the full fixture set, found {}", files.len());
        for (name, meta) in files {
            let path = dir.join(name);
            assert!(path.is_file(), "missing fixture {name}");
            if name.ends_with(".npy") {
                let (shape, data) = read_npy(&path)?;
                let want: Vec<usize> = meta["shape"].as_array().context("npy entry without shape")?.iter()
                    .map(|v| Ok(v.as_u64().context("bad dim")? as usize)).collect::<Result<Vec<_>>>()?;
                assert_eq!(shape, want, "{name}: manifest shape {want:?} != file shape {shape:?}");
                assert_eq!(data.len(), shape.iter().product::<usize>(), "{name}: data length");
            }
        }
        Ok(())
    }
}
