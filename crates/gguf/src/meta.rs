//! GGUF metadata values. Kept generic so any file parses, with typed accessors
//! for the handful of keys the engine reads.

use crate::Reader;
use anyhow::{bail, Result};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32),
    F32(f32), Bool(bool), Str(String), Arr(Vec<Value>),
    U64(u64), I64(i64), F64(f64),
}

impl Value {
    fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64, Value::I8(v) => *v as u64,
            Value::U16(v) => *v as u64, Value::I16(v) => *v as u64,
            Value::U32(v) => *v as u64, Value::I32(v) => *v as u64,
            Value::U64(v) => *v, Value::I64(v) => *v as u64,
            _ => return None,
        })
    }
}

pub struct Meta {
    pub(crate) map: HashMap<String, Value>,
}

impl Meta {
    pub fn get(&self, key: &str) -> Option<&Value> { self.map.get(key) }
    /// All keys in file order — used by the model crate to build the graph.
    pub fn entries(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.map.iter()
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.map.get(key)?.as_u64().map(|v| v as u32)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.map.get(key)?.as_u64()
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.map.get(key)? {
            Value::F32(v) => Some(*v),
            Value::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.map.get(key)? { Value::Bool(b) => Some(*b), _ => None }
    }

    pub fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        match self.map.get(key)? {
            Value::Arr(items) => Some(
                items.iter().filter_map(|v| match v { Value::Bool(b) => Some(*b), _ => None }).collect(),
            ),
            _ => None,
        }
    }

    pub fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        match self.map.get(key)? {
            Value::Arr(items) => Some(
                items.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect(),
            ),
            _ => None,
        }
    }

    pub fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        match self.map.get(key)? {
            Value::Arr(items) => Some(items.iter().filter_map(|v| v.as_u64()).collect()),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.map.get(key)? { Value::Str(s) => Some(s), _ => None }
    }

    pub fn get_str_array(&self, key: &str) -> Option<Vec<String>> {
        match self.map.get(key)? {
            Value::Arr(items) => Some(
                items.iter().filter_map(|v| match v { Value::Str(s) => Some(s.clone()), _ => None })
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Borrowed string-array items: host code that only reads a large vocabulary/merges table
    /// does not need to clone every string out of metadata.
    pub fn get_str_refs(&self, key: &str) -> Option<Vec<&str>> {
        match self.map.get(key)? {
            Value::Arr(items) => Some(
                items.iter().filter_map(|v| match v { Value::Str(s) => Some(s.as_str()), _ => None })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        match self.map.get(key)? {
            Value::Arr(items) => Some(
                items.iter().filter_map(|v| match v { Value::I32(f) => Some(*f), _ => None }).collect(),
            ),
            _ => None,
        }
    }

    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        match self.map.get(key)? {
            Value::Arr(items) => Some(
                items.iter().filter_map(|v| match v { Value::F32(f) => Some(*f), _ => None }).collect(),
            ),
            _ => None,
        }
    }

    /// Stable fingerprint of architecture-defining keys, for sidecar freshness.
    pub fn hparams_fingerprint(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut keys: Vec<&String> = self.map.keys().filter(|k| {
            k.starts_with("general.architecture") || k.contains(".block_count")
                || k.contains(".embedding_length") || k.contains(".attention.")
                || k.contains(".ssm.") || k.contains(".nextn") || k.contains(".rope.")
                || k.contains(".feed_forward") || k.contains(".expert")
        }).collect();
        keys.sort();
        let mut h = Sha256::new();
        for k in keys {
            h.update(k.as_bytes());
            h.update(format!("{:?}", self.map[k]).as_bytes());
        }
        h.finalize().into()
    }
}

const MAX_ARRAY_ELEMS: u64 = 1 << 22;

pub(crate) fn read_value(r: &mut Reader) -> Result<Value> {
    let t = r.u32()?;
    Ok(match t {
        0 => Value::U8(r.bytes(1)?[0]),
        1 => Value::I8(r.bytes(1)?[0] as i8),
        2 => Value::U16(r.u16()?),
        3 => Value::I16(r.u16()? as i16),
        4 => Value::U32(r.u32()?),
        5 => Value::I32(r.u32()? as i32),
        6 => Value::F32(f32::from_bits(r.u32()?)),
        7 => Value::Bool(r.bytes(1)?[0] != 0),
        8 => Value::Str(r.string()?),
        9 => {
            let et = r.u32()?;
            let n = r.u64()?;
            let min_size = match et {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                8 | 10..=12 => 8,
                _ if n == 0 => 1,
                9 => bail!("nested arrays are not part of GGUF"),
                _ => bail!("unsupported GGUF array element type {et}"),
            };
            if n > MAX_ARRAY_ELEMS {
                bail!("GGUF array count {n} exceeds limit {MAX_ARRAY_ELEMS}");
            }
            r.check_count(n, min_size)?;
            let mut items = Vec::with_capacity(n.min(1 << 20) as usize);
            for _ in 0..n {
                items.push(if et == 8 {
                    Value::Str(r.string()?)
                } else {
                    read_scalar(r, et)?
                });
            }
            Value::Arr(items)
        }
        10 => Value::U64(r.u64()?),
        11 => Value::I64(r.u64()? as i64),
        12 => Value::F64(f64::from_bits(r.u64()?)),
        other => bail!("unknown GGUF metadata value type {other}"),
    })
}

fn read_scalar(r: &mut Reader, t: u32) -> Result<Value> {
    Ok(match t {
        0 => Value::U8(r.bytes(1)?[0]),
        1 => Value::I8(r.bytes(1)?[0] as i8),
        2 => Value::U16(r.u16()?),
        3 => Value::I16(r.u16()? as i16),
        4 => Value::U32(r.u32()?),
        5 => Value::I32(r.u32()? as i32),
        6 => Value::F32(f32::from_bits(r.u32()?)),
        7 => Value::Bool(r.bytes(1)?[0] != 0),
        10 => Value::U64(r.u64()?),
        11 => Value::I64(r.u64()? as i64),
        12 => Value::F64(f64::from_bits(r.u64()?)),
        other => bail!("unsupported GGUF array element type {other}"),
    })
}
