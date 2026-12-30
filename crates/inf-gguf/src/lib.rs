//! GGUF v2/v3 reader (memory-mapped, read-only) for `inferdna2`.
//!
//! Scope: metadata, tensor table, tensor data slices, quant type/block layouts,
//! and split GGUF sets (`GgufSet`, `<base>-00001-of-0000N.gguf`). GGUF writing
//! remains out of scope.

#![allow(non_camel_case_types)]

pub mod iq_tables;

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// ggml tensor element/quant types (values from `ggml.h`, current master).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
    PTQ1_0 = 143,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            40 => Self::NVFP4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            43 => Self::F8_E4M3,
            143 => Self::PTQ1_0,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1_M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::MXFP4 => "MXFP4",
            Self::NVFP4 => "NVFP4",
            Self::Q1_0 => "Q1_0",
            Self::Q2_0 => "Q2_0",
            Self::F8_E4M3 => "F8_E4M3",
            Self::PTQ1_0 => "PTQ1_0",
        }
    }

    /// (elements per block, bytes per block) for types this engine knows how to size.
    pub fn block_layout(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::BF16 => (1, 2),
            Self::F64 => (1, 8),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2_K => (256, 84),
            Self::Q3_K => (256, 110),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::Q8_K => (256, 292),
            Self::IQ2_XXS => (256, 66),
            Self::IQ2_XS => (256, 74),
            Self::IQ1_S => (256, 50),
            Self::IQ1_M => (256, 56),
            Self::IQ2_S => (256, 82),
            Self::IQ3_XXS => (256, 98),
            Self::IQ3_S => (256, 110),
            Self::IQ4_XS => (256, 136),
            Self::IQ4_NL => (32, 18),
            // MXFP4: 32 packed 4-bit nibbles (16 B) + 1 e8m0 shared scale
            Self::MXFP4 => (32, 17),
            // ternary, group 128: qs[24] + qh[2] + d(f16) = 28 bytes
            Self::PTQ1_0 => (128, 28),
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64,
            Value::I8(v) => *v as u64,
            Value::U16(v) => *v as u64,
            Value::I16(v) => *v as u64,
            Value::U32(v) => *v as u64,
            Value::I32(v) => *v as u64,
            Value::U64(v) => *v,
            Value::I64(v) => *v as u64,
            _ => return None,
        })
    }
    pub fn as_i64(&self) -> Option<i64> {
        self.as_u64().map(|v| v as i64)
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Value::F32(v) => Some(*v),
            Value::F64(v) => Some(*v as f32),
            Value::U32(v) => Some(*v as f32),
            Value::I32(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml `ne` dimensions: dims[0] is the contiguous dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub raw_type: u32,
    /// Offset relative to the start of the tensor data section.
    pub offset: u64,
    /// Absolute file offset of this tensor's data.
    pub file_offset: u64,
    /// Byte size in the file.
    pub byte_size: u64,
    pub n_elements: u64,
}

impl TensorInfo {
    pub fn n_dims(&self) -> usize {
        self.dims.len()
    }
    /// Number of rows when interpreting the tensor as a matrix `[out, in]`
    /// (ggml stores the contiguous dim first).
    pub fn in_dim(&self) -> u64 {
        *self.dims.first().unwrap_or(&0)
    }
    pub fn out_dim(&self) -> u64 {
        *self.dims.get(1).unwrap_or(&1)
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn need(&self, n: usize) -> Result<(), String> {
        if self.pos + n > self.data.len() {
            Err(format!(
                "GGUF truncated: need {n} bytes at offset {}, file is {} bytes",
                self.pos,
                self.data.len()
            ))
        } else {
            Ok(())
        }
    }
    fn u8(&mut self) -> Result<u8, String> {
        self.need(1)?;
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16, String> {
        self.need(2)?;
        let v = u16::from_le_bytes(self.data[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, String> {
        self.need(4)?;
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn u64(&mut self) -> Result<u64, String> {
        self.need(8)?;
        let v = u64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn bool(&mut self) -> Result<bool, String> {
        Ok(self.u8()? != 0)
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        self.need(len)?;
        let s = std::str::from_utf8(&self.data[self.pos..self.pos + len])
            .map_err(|e| format!("invalid UTF-8 string in GGUF: {e}"))?
            .to_string();
        self.pos += len;
        Ok(s)
    }
    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > 8 {
            return Err("GGUF metadata nesting too deep".into());
        }
        let ty = self.u32()?;
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.bool()?),
            8 => Value::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let count = self.u64()? as usize;
                // Guard against corrupt/huge counts before allocating.
                if count > self.data.len() {
                    return Err(format!("GGUF array length {count} exceeds file size"));
                }
                let mut items = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    // Array elements have an explicit element type, not a tag.
                    // Reuse the same decoding but without reading another tag.
                    items.push(self.value_typed(elem_ty, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => return Err(format!("unsupported GGUF metadata value type {other}")),
        })
    }
    fn value_typed(&mut self, ty: u32, depth: usize) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.bool()?),
            8 => Value::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let count = self.u64()? as usize;
                if count > self.data.len() {
                    return Err(format!("GGUF nested array length {count} exceeds file size"));
                }
                let mut items = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    items.push(self.value_typed(elem_ty, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => return Err(format!("unsupported GGUF array element type {other}")),
        })
    }
}

pub struct Gguf {
    pub path: PathBuf,
    pub version: u32,
    pub metadata: HashMap<String, Value>,
    /// Metadata in original file order (useful for dumps).
    pub metadata_order: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_index: HashMap<String, usize>,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_size: u64,
    mmap: Mmap,
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_size = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();
        if file_size < 24 {
            return Err(format!("{}: file too small to be GGUF", path.display()));
        }
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        let data: &[u8] = &mmap;
        if &data[0..4] != GGUF_MAGIC {
            return Err(format!("{}: not a GGUF file (bad magic)", path.display()));
        }
        let mut r = Reader::new(data);
        r.pos = 4;
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(format!(
                "{}: unsupported GGUF version {version} (expected 2 or 3)",
                path.display()
            ));
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        if tensor_count > 1_000_000 || kv_count > 1_000_000 {
            return Err(format!(
                "{}: implausible counts (tensors={tensor_count}, kv={kv_count})",
                path.display()
            ));
        }

        let mut metadata = HashMap::new();
        let mut metadata_order = Vec::new();
        for i in 0..kv_count {
            let key = r.string().map_err(|e| format!("metadata key #{i}: {e}"))?;
            let val = r
                .value(0)
                .map_err(|e| format!("metadata value for '{key}': {e}"))?;
            metadata_order.push(key.clone());
            if metadata.insert(key.clone(), val).is_some() {
                // Keep last; GGUF should not duplicate keys.
            }
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(format!("invalid general.alignment {alignment}"));
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for i in 0..tensor_count {
            let name = r.string().map_err(|e| format!("tensor #{i} name: {e}"))?;
            let n_dims = r
                .u32()
                .map_err(|e| format!("tensor '{name}' n_dims: {e}"))? as usize;
            if n_dims == 0 || n_dims > 8 {
                return Err(format!("tensor '{name}': invalid n_dims {n_dims}"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            // llama.cpp writes padded 4-D shapes ([n], [n,m], [n,m,1,1], ...);
            // normalize trailing unit dimensions so 1-D/2-D tensor checks hold.
            while dims.len() > 1 && *dims.last().unwrap() == 1 {
                dims.pop();
            }
            let raw_type = r.u32()?;
            let offset = r.u64()?;
            let ty = GgmlType::from_u32(raw_type)
                .ok_or_else(|| format!("tensor '{name}': unknown ggml type {raw_type}"))?;
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                raw_type,
                offset,
                file_offset: 0,
                byte_size: 0,
                n_elements: 0,
            });
        }

        let data_offset = align_up(r.pos as u64, alignment);
        if data_offset > file_size {
            return Err(format!(
                "GGUF header/tensor table ({data_offset} B) exceeds file size {file_size}"
            ));
        }

        let mut tensor_index = HashMap::new();
        for (i, t) in tensors.iter_mut().enumerate() {
            t.n_elements = t.dims.iter().product();
            let (block_elems, block_bytes) = t.ty.block_layout().ok_or_else(|| {
                format!(
                    "tensor '{}': quant type {} ({}) size is not implemented yet",
                    t.name,
                    t.raw_type,
                    t.ty.name()
                )
            })?;
            if t.n_elements % block_elems != 0 {
                return Err(format!(
                    "tensor '{}': {} elements not divisible by block size {block_elems} for {}",
                    t.name,
                    t.n_elements,
                    t.ty.name()
                ));
            }
            t.byte_size = (t.n_elements / block_elems) * block_bytes;
            t.file_offset = data_offset + t.offset;
            if t.file_offset + t.byte_size > file_size {
                return Err(format!(
                    "tensor '{}' data [{}+{}] exceeds file size {file_size}",
                    t.name, t.file_offset, t.byte_size
                ));
            }
            if tensor_index.insert(t.name.clone(), i).is_some() {
                return Err(format!("duplicate tensor name '{}'", t.name));
            }
        }

        Ok(Self {
            path,
            version,
            metadata,
            metadata_order,
            tensors,
            tensor_index,
            alignment,
            data_offset,
            file_size,
            mmap,
        })
    }

    pub fn value(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.value(key).and_then(|v| v.as_str())
    }
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.value(key).and_then(|v| v.as_u64()).map(|v| v as u32)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.value(key).and_then(|v| v.as_u64())
    }
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.value(key).and_then(|v| v.as_f32())
    }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.value(key).and_then(|v| v.as_bool())
    }
    pub fn get_array(&self, key: &str) -> Option<&[Value]> {
        self.value(key).and_then(|v| v.as_array())
    }
    pub fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        self.get_array(key).map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Raw bytes of a tensor's data (quantized blocks as stored in the file).
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensor(name)?;
        let start = t.file_offset as usize;
        Some(&self.mmap[start..start + t.byte_size as usize])
    }

    pub fn tensor_bytes_at(&self, idx: usize) -> &[u8] {
        let t = &self.tensors[idx];
        let start = t.file_offset as usize;
        &self.mmap[start..start + t.byte_size as usize]
    }

    /// The tensor data section as a contiguous byte slice (file offset `data_offset`).
    pub fn tensor_data_section(&self) -> &[u8] {
        &self.mmap[self.data_offset as usize..]
    }

    /// Best-effort architecture name (`general.architecture`).
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }
}

pub fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

// ---- split GGUF sets ----

/// A logical GGUF model backed by one or more shard files. Tensor data stays in
/// each shard's own memory map; `tensor_bytes` / `tensors` transparently index
/// the owning shard. Metadata is read from the shard(s) that carry it (normally
/// shard 0; split shards only carry `split.*`).
pub struct GgufSet {
    pub path: PathBuf,
    pub shards: Vec<Gguf>,
    pub split_count: u32,
    index: HashMap<String, (usize, usize)>,
}

/// Parse `<base>-00001-of-00002.gguf` into `(base, no, count)` (1-based shard
/// number). Returns `None` when the file name does not follow the convention.
fn split_name_parts(name: &str) -> Option<(String, usize, usize)> {
    let stem = name.strip_suffix(".gguf")?;
    let b = stem.as_bytes();
    if b.len() < 16 {
        return None;
    }
    let i = b.len() - 15;
    if b[i] != b'-'
        || !b[i + 1..i + 6].iter().all(u8::is_ascii_digit)
        || &b[i + 6..i + 10] != b"-of-"
        || !b[i + 10..i + 15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let no: usize = std::str::from_utf8(&b[i + 1..i + 6]).ok()?.parse().ok()?;
    let count: usize = std::str::from_utf8(&b[i + 10..i + 15]).ok()?.parse().ok()?;
    if no == 0 || count == 0 || no > count {
        return None;
    }
    Some((stem[..i].to_string(), no, count))
}

impl GgufSet {
    /// Open a GGUF file or split GGUF set. For split sets, `path` may name any
    /// shard; shards are opened 1..=split.count using the `<base>-0000i-of-0000N`
    /// naming convention. Tensor names must be unique across shards.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let first = Gguf::open(&path)?;
        let meta_count = first.get_u32("split.count").unwrap_or(1);
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("{}: non-UTF-8 file name", path.display()))?;
        let parts = split_name_parts(file_name);
        let split_count = if meta_count > 1 {
            if let Some((_, _, name_count)) = &parts {
                if *name_count as u32 != meta_count {
                    return Err(format!(
                        "split.count {meta_count} in metadata disagrees with filename count {name_count}"
                    ));
                }
            }
            meta_count
        } else if let Some((_, _, name_count)) = &parts {
            if *name_count > 1 {
                *name_count as u32
            } else {
                1
            }
        } else {
            1
        };
        let mut shards = Vec::new();
        if split_count > 1 {
            let (base, _, _) = parts.ok_or_else(|| {
                format!(
                    "{}: split GGUF (split.count={split_count}) but filename does not match \
                     <base>-00001-of-0000N.gguf",
                    path.display()
                )
            })?;
            let dir = path.parent().unwrap_or_else(|| Path::new("."));
            for i in 0..split_count {
                let p = dir.join(format!("{base}-{:05}-of-{:05}.gguf", i + 1, split_count));
                let g = Gguf::open(&p)
                    .map_err(|e| format!("split shard {} of {split_count}: {e}", i + 1))?;
                let no = g.get_u32("split.no").unwrap_or(i);
                if no != i {
                    return Err(format!(
                        "{}: split.no={no} but expected shard index {i}",
                        p.display()
                    ));
                }
                if let Some(c) = g.get_u32("split.count") {
                    if c != split_count {
                        return Err(format!(
                            "{}: split.count={c} but expected {split_count}",
                            p.display()
                        ));
                    }
                }
                shards.push(g);
            }
        } else {
            shards.push(first);
        }
        let mut index = HashMap::new();
        for (si, s) in shards.iter().enumerate() {
            for (ti, t) in s.tensors.iter().enumerate() {
                if let Some((prev_s, prev_t)) = index.insert(t.name.clone(), (si, ti)) {
                    return Err(format!(
                        "duplicate tensor '{}' in shards {} (tensor {}) and {} (tensor {})",
                        t.name, prev_s + 1, prev_t, si + 1, ti
                    ));
                }
            }
        }
        Ok(Self {
            path,
            shards,
            split_count,
            index,
        })
    }

    pub fn is_split(&self) -> bool {
        self.split_count > 1
    }

    /// The shard that carries model metadata (normally shard 0). Falls back to
    /// the first shard with `general.architecture`; otherwise shard 0.
    pub fn primary(&self) -> &Gguf {
        self.shards
            .iter()
            .find(|s| s.architecture().is_some())
            .unwrap_or(&self.shards[0])
    }

    pub fn total_tensors(&self) -> usize {
        self.index.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.file_size).sum()
    }

    /// All tensors in shard order, with the owning shard index.
    pub fn tensors(&self) -> Vec<(&TensorInfo, usize)> {
        let mut v = Vec::with_capacity(self.index.len());
        for (si, s) in self.shards.iter().enumerate() {
            for t in &s.tensors {
                v.push((t, si));
            }
        }
        v
    }

    pub fn value(&self, key: &str) -> Option<&Value> {
        self.shards.iter().find_map(|s| s.value(key))
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.value(key).and_then(|v| v.as_str())
    }
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.value(key).and_then(|v| v.as_u64()).map(|v| v as u32)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.value(key).and_then(|v| v.as_u64())
    }
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.value(key).and_then(|v| v.as_f32())
    }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.value(key).and_then(|v| v.as_bool())
    }
    pub fn get_array(&self, key: &str) -> Option<&[Value]> {
        self.value(key).and_then(|v| v.as_array())
    }
    pub fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        self.get_array(key).map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
    }
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    pub fn shard_of(&self, name: &str) -> Option<usize> {
        self.index.get(name).map(|&(s, _)| s)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index
            .get(name)
            .map(|&(s, i)| &self.shards[s].tensors[i])
    }

    /// Owning shard index plus tensor metadata for `name`.
    pub fn tensor_with_shard(&self, name: &str) -> Option<(usize, &TensorInfo)> {
        self.index
            .get(name)
            .map(|&(s, i)| (s, &self.shards[s].tensors[i]))
    }

    /// Raw bytes of a tensor's data (quantized blocks as stored), wherever the
    /// owning shard lives. The slice borrows the shard's memory map.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let &(s, i) = self.index.get(name)?;
        Some(self.shards[s].tensor_bytes_at(i))
    }
}

/// Dequantize a single quantized row into f32 using the reference ggml math.
/// `in_dim` must be a multiple of the type's block size. Used for tests and the
/// IQ2_S: 82 B / 256 (d f16; qs[32] grid index bytes, then 32 sign bytes inside
/// qs[64]; qh[8] high grid bits; scales[8] two 4-bit scales per 32-value block).
fn dequant_iq2_s(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    let nb = out.len() / 256;
    if data.len() < nb * 82 {
        return Err("IQ2_S row too short".into());
    }
    let sgn = |mask: u8, j: usize| if mask & (1u8 << j) != 0 { -1.0f32 } else { 1.0f32 };
    for i in 0..nb {
        let b = &data[i * 82..(i + 1) * 82];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let mut y = i * 256;
        for ib in 0..8 {
            let sc = b[74 + ib];
            let db = [
                d * (0.5 + (sc & 0xf) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            let qh = b[66 + ib] as u32;
            for l in 0..4 {
                let qb = b[2 + 4 * ib + l] as u32;
                let idx = (qb | (((qh << (8 - 2 * l)) & 0x300))) as usize;
                let signs = b[2 + 32 + 4 * ib + l];
                let g = IQ2S_GRID[idx];
                for j in 0..8 {
                    out[y] = db[l / 2] * ((g >> (8 * j)) & 0xff) as f32 * sgn(signs, j);
                    y += 1;
                }
            }
        }
    }
    Ok(())
}

/// IQ3_XXS: 98 B / 256 (d f16; qs[64] grid index bytes; scales_and_signs[32] =
/// 8 x u32, each 4 x 7-bit ksigns index + 4-bit scale in the top nibble).
fn dequant_iq3_xxs(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    let nb = out.len() / 256;
    if data.len() < nb * 98 {
        return Err("IQ3_XXS row too short".into());
    }
    let sgn = |mask: u8, j: usize| if mask & (1u8 << j) != 0 { -1.0f32 } else { 1.0f32 };
    for i in 0..nb {
        let b = &data[i * 98..(i + 1) * 98];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..66];
        let ss = &b[66..98];
        let mut y = i * 256;
        for ib in 0..8 {
            let aux = u32::from_le_bytes([ss[4 * ib], ss[4 * ib + 1], ss[4 * ib + 2], ss[4 * ib + 3]]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize];
                for j in 0..4 {
                    out[y + j] = db * ((g1 >> (8 * j)) & 0xff) as f32 * sgn(signs, j);
                    out[y + 4 + j] = db * ((g2 >> (8 * j)) & 0xff) as f32 * sgn(signs, 4 + j);
                }
                y += 8;
            }
        }
    }
    Ok(())
}

/// IQ3_S: 110 B / 256 (d f16; qs[64]; qh[8] grid high bits; signs[32] direct sign
/// masks; scales[4] two 2-bit-ish scale factors per pair of 32-value blocks).
fn dequant_iq3_s(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    let nb = out.len() / 256;
    if data.len() < nb * 110 {
        return Err("IQ3_S row too short".into());
    }
    let sgn = |mask: u8, j: usize| if mask & (1u8 << j) != 0 { -1.0f32 } else { 1.0f32 };
    for i in 0..nb {
        let b = &data[i * 110..(i + 1) * 110];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let mut y = i * 256;
        for ib in 0..8 {
            let sc = b[106 + ib / 2];
            let db = if ib & 1 == 0 {
                d * (1.0 + 2.0 * (sc & 0xf) as f32)
            } else {
                d * (1.0 + 2.0 * (sc >> 4) as f32)
            };
            let qh = b[66 + ib] as u32;
            for l in 0..4 {
                let q0 = b[2 + 8 * ib + 2 * l] as u32;
                let q1 = b[2 + 8 * ib + 2 * l + 1] as u32;
                let i1 = (q0 | ((qh << (8 - 2 * l)) & 256)) as usize;
                let i2 = (q1 | ((qh << (7 - 2 * l)) & 256)) as usize;
                let signs = b[74 + 4 * ib + l];
                let g1 = IQ3S_GRID[i1];
                let g2 = IQ3S_GRID[i2];
                for j in 0..4 {
                    out[y + j] = db * ((g1 >> (8 * j)) & 0xff) as f32 * sgn(signs, j);
                    out[y + 4 + j] = db * ((g2 >> (8 * j)) & 0xff) as f32 * sgn(signs, 4 + j);
                }
                y += 8;
            }
        }
    }
    Ok(())
}

/// IQ4_XS: 136 B / 256 (d f16; scales_h u16; scales_l[4]; qs[128] = 128 bytes,
/// each byte two 4-bit indices into kvalues_iq4nl; per 32-value block: 16 low
/// nibbles at y[0..16], 16 high nibbles at y[16..32]).
fn dequant_iq4_xs(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    let nb = out.len() / 256;
    if data.len() < nb * 136 {
        return Err("IQ4_XS row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 136..(i + 1) * 136];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
        let mut y = i * 256;
        for ib in 0..8 {
            let ls = (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as u32
                | (((sh >> (2 * ib)) & 3) << 4)) as i32;
            let dl = d * (ls - 32) as f32;
            let qs = &b[8 + 16 * ib..8 + 16 * (ib + 1)];
            for j in 0..16 {
                out[y + j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
                out[y + 16 + j] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
            y += 32;
        }
    }
    Ok(())
}

/// IQ4_NL: 18 B / 32 (d f16; qs[16] = two 4-bit kvalues_iq4nl indices; low
/// nibbles are y[0..16], high nibbles y[16..32]).
fn dequant_iq4_nl(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    let nb = out.len() / 32;
    if data.len() < nb * 18 {
        return Err("IQ4_NL row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            out[i * 32 + j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
            out[i * 32 + 16 + j] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
        }
    }
    Ok(())
}

/// CPU reference path; the GPU kernels implement the same math in GLSL.
pub fn dequantize_row(ty: GgmlType, data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            if data.len() < n * 4 {
                return Err("F32 row too short".into());
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            if data.len() < n * 2 {
                return Err("F16 row too short".into());
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_to_f32(u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap()));
            }
        }
        GgmlType::BF16 => {
            if data.len() < n * 2 {
                return Err("BF16 row too short".into());
            }
            for (i, o) in out.iter_mut().enumerate() {
                let b = u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap());
                *o = f32::from_bits((b as u32) << 16);
            }
        }
        GgmlType::Q4_0 => return dequant_q4_0(data, out),
        GgmlType::Q4_1 => return dequant_q4_1(data, out),
        GgmlType::Q5_0 => return dequant_q5_0(data, out),
        GgmlType::Q5_1 => return dequant_q5_1(data, out),
        GgmlType::Q8_0 => return dequant_q8_0(data, out),
        GgmlType::Q2_K => return dequant_q2_k(data, out),
        GgmlType::Q3_K => return dequant_q3_k(data, out),
        GgmlType::IQ2_XXS => return dequant_iq2_xxs(data, out),
        GgmlType::IQ2_XS => return dequant_iq2_xs(data, out),
        GgmlType::IQ1_M => return dequant_iq1_m(data, out),
        GgmlType::Q4_K => return dequant_q4_k(data, out),
        GgmlType::Q5_K => return dequant_q5_k(data, out),
        GgmlType::Q6_K => return dequant_q6_k(data, out),
        GgmlType::IQ2_S => return dequant_iq2_s(data, out),
        GgmlType::IQ3_XXS => return dequant_iq3_xxs(data, out),
        GgmlType::IQ3_S => return dequant_iq3_s(data, out),
        GgmlType::IQ4_XS => return dequant_iq4_xs(data, out),
        GgmlType::IQ4_NL => return dequant_iq4_nl(data, out),
        GgmlType::PTQ1_0 => return dequant_ptq1_0(data, out),
        GgmlType::MXFP4 => return dequant_mxfp4(data, out),
        other => return Err(format!("dequantize_row: unsupported type {}", other.name())),
    }
    Ok(())
}

/// MXFP4 (OCP microscaling, E2M1): 32 elements per 17-byte block —
/// 16 bytes of packed 4-bit values (low nibble first) + 1 e8m0 exponent.
fn dequant_mxfp4(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let nb = out.len() / 32;
    if data.len() < nb * 17 || out.len() % 32 != 0 {
        return Err("MXFP4 row size mismatch".into());
    }
    for b in 0..nb {
        let blk = &data[b * 17..(b + 1) * 17];
        // GGUF MXFP4 block: e8m0 shared scale byte first, then 16 packed nibbles.
        let scale = if blk[0] == 0 { 0.0 } else { 2f32.powi(blk[0] as i32 - 127) };
        let o = &mut out[b * 32..(b + 1) * 32];
        // llama.cpp dequantize_row_mxfp4: low nibbles -> first 16 elements,
        // high nibbles -> next 16 (NOT interleaved).
        for j in 0..16 {
            let byte = blk[1 + j];
            let lo = byte & 0x0F;
            let hi = byte >> 4;
            o[j] = (if lo & 8 != 0 { -E2M1[(lo & 7) as usize] } else { E2M1[(lo & 7) as usize] }) * scale;
            o[j + 16] = (if hi & 8 != 0 { -E2M1[(hi & 7) as usize] } else { E2M1[(hi & 7) as usize] }) * scale;
        }
    }
    Ok(())
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | ((frac >> 13) as u16);
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x80_0000) >> (1 - e);
        return sign | (m >> 13) as u16;
    }
    sign | ((e as u16) << 10) | ((frac >> 13) as u16)
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// PTQ1_0 (ggml type 143): ternary {-1,0,+1} * d, 128 weights per 28-byte
/// block (`qs[24]`, `qh[2]`, `d` f16). Packing mirrors `quantize_row_ptq1_0_ref`
/// and `dequantize_row_ptq1_0` in ggml-quants.c: 5 trits/byte over 16 streams
/// (elements 0..79), then over 8 streams (80..119), then 4 trits/byte over 2
/// streams (120..127). The byte products truncate to u8 exactly like the C code.
pub fn dequant_ptq1_0(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    if n % 128 != 0 {
        return Err(format!("PTQ1_0 row length {n} is not a multiple of 128"));
    }
    let nb = n / 128;
    if data.len() < nb * 28 {
        return Err("PTQ1_0 row too short".into());
    }
    const POW3: [u16; 5] = [1, 3, 9, 27, 81];
    for i in 0..nb {
        let b = &data[i * 28..i * 28 + 28];
        let qs = &b[0..24];
        let qh = &b[24..26];
        let d = f16_to_f32(u16::from_le_bytes([b[26], b[27]]));
        let dst = &mut out[i * 128..i * 128 + 128];
        let mut y = 0usize;
        let emit = |byte: u8, p: u16| -> f32 {
            // u8 truncation of byte * 3^n, then ((q*3) >> 8) in 0..=2
            let q = (byte as u16 * p) as u8;
            let xi = ((q as u16 * 3) >> 8) as i32;
            (xi - 1) as f32 * d
        };
        // 16 streams: qs[0..16], 5 trits each (elements 0..79)
        for n in 0..5 {
            for m in 0..16 {
                dst[y] = emit(qs[m], POW3[n]);
                y += 1;
            }
        }
        // 8 streams: qs[16..24], 5 trits each (elements 80..119)
        for n in 0..5 {
            for m in 0..8 {
                dst[y] = emit(qs[16 + m], POW3[n]);
                y += 1;
            }
        }
        // 2 streams: qh[0..2], 4 trits each (elements 120..127)
        for n in 0..4 {
            for h in 0..2 {
                dst[y] = emit(qh[h], POW3[n]);
                y += 1;
            }
        }
    }
    Ok(())
}

fn dequant_q4_0(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 32;
    if data.len() < nb * 18 {
        return Err("Q4_0 row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 18..i * 18 + 18];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            let v = b[2 + j];
            out[i * 32 + j] = ((v & 0xF) as i32 - 8) as f32 * d;
            out[i * 32 + j + 16] = ((v >> 4) as i32 - 8) as f32 * d;
        }
    }
    Ok(())
}

fn dequant_q4_1(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 32;
    if data.len() < nb * 20 {
        return Err("Q4_1 row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 20..i * 20 + 20];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        for j in 0..16 {
            let v = b[4 + j];
            out[i * 32 + j] = (v & 0xF) as f32 * d + m;
            out[i * 32 + j + 16] = (v >> 4) as f32 * d + m;
        }
    }
    Ok(())
}

fn dequant_q5_0(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 32;
    if data.len() < nb * 22 {
        return Err("Q5_0 row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 22..i * 22 + 22];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        for j in 0..16 {
            let v = b[6 + j] as u32;
            let x0 = ((v & 0xF) | (((qh >> j) & 1) << 4)) as i32 - 16;
            let x1 = ((v >> 4) | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
            out[i * 32 + j] = x0 as f32 * d;
            out[i * 32 + j + 16] = x1 as f32 * d;
        }
    }
    Ok(())
}

fn dequant_q5_1(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 32;
    if data.len() < nb * 24 {
        return Err("Q5_1 row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 24..i * 24 + 24];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        for j in 0..16 {
            let v = b[8 + j] as u32;
            let x0 = (v & 0xF) | (((qh >> j) & 1) << 4);
            let x1 = (v >> 4) | (((qh >> (j + 16)) & 1) << 4);
            out[i * 32 + j] = x0 as f32 * d + m;
            out[i * 32 + j + 16] = x1 as f32 * d + m;
        }
    }
    Ok(())
}

fn dequant_q8_0(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 32;
    if data.len() < nb * 34 {
        return Err("Q8_0 row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 34..i * 34 + 34];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..32 {
            out[i * 32 + j] = (b[2 + j] as i8) as f32 * d;
        }
    }
    Ok(())
}

fn dequant_q2_k(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 256;
    if data.len() < nb * 84 {
        return Err("Q2_K row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 84..(i + 1) * 84];
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16_to_f32(u16::from_le_bytes([b[80], b[81]]));
        let min = f16_to_f32(u16::from_le_bytes([b[82], b[83]]));
        let mut is = 0usize;
        let mut y = i * 256;
        for n128 in 0..2 {
            let mut shift = 0u32;
            let qbase = n128 * 32;
            for _j in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    let q = (qs[qbase + l] >> shift) & 3;
                    out[y] = dl * q as f32 - ml;
                    y += 1;
                }
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    let q = (qs[qbase + l + 16] >> shift) & 3;
                    out[y] = dl * q as f32 - ml;
                    y += 1;
                }
                shift += 2;
            }
        }
    }
    Ok(())
}

/// IQ2_XXS (66 B / 256): d(f16) + qs[32] u16; each 32-value group uses four
/// 8-value grid bytes (low byte of each u16) with sign selectors and a 3-bit
/// scale in the top bits of the second u32 (`aux32[1]>>28`).
fn dequant_iq2_xxs(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    let nb = out.len() / 256;
    if data.len() < nb * 66 {
        return Err("IQ2_XXS row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 66..(i + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let mut y = i * 256;
        for ib in 0..8 {
            let off = 2 + 8 * ib;
            let lo = u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
            let hi = u32::from_le_bytes([b[off + 4], b[off + 5], b[off + 6], b[off + 7]]);
            let db = d * (0.5 + (hi >> 28) as f32) * 0.25;
            for l in 0..4 {
                let idx = ((lo >> (8 * l)) & 0xFF) as usize;
                let signs = KSIGNS_IQ2XS[((hi >> (7 * l)) & 127) as usize];
                let grid = IQ2XXS_GRID[idx];
                for j in 0..8 {
                    let g = ((grid >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * g * s;
                }
                y += 8;
            }
        }
    }
    Ok(())
}

/// IQ2_XS (74 B / 256): d(f16) + qs[32] u16 + scales[8] (two 4-bit scales per
/// 32-value group); grid index is qs&511, sign selector is qs>>9.
fn dequant_iq2_xs(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    let nb = out.len() / 256;
    if data.len() < nb * 74 {
        return Err("IQ2_XS row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 74..(i + 1) * 74];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let mut y = i * 256;
        for ib in 0..8 {
            let sc = b[66 + ib];
            let db0 = d * (0.5 + (sc & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            for l in 0..4 {
                let off = 2 + 8 * ib + 2 * l;
                let q = u16::from_le_bytes([b[off], b[off + 1]]);
                let idx = (q & 511) as usize;
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let grid = IQ2XS_GRID[idx];
                let db = if l < 2 { db0 } else { db1 };
                for j in 0..8 {
                    let g = ((grid >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * g * s;
                }
                y += 8;
            }
        }
    }
    Ok(())
}

/// IQ1_M (56 B / 256): qs[32] + qh[16] + scales[8]. The f16 super-scale is
/// assembled from the top nibbles of the four u16 scale words; each 32-value
/// group has two 3-bit factors and four 8-value int8 grid rows with ±0.125
/// delta determined by qh bits 3/7.
fn dequant_iq1_m(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    use iq_tables::*;
    const IQ1S_DELTA: f32 = 0.125;
    let nb = out.len() / 256;
    if data.len() < nb * 56 {
        return Err("IQ1_M row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 56..(i + 1) * 56];
        let sc = |k: usize| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]);
        let (s0, s1, s2, s3) = (sc(0), sc(1), sc(2), sc(3));
        let scale_u16 = (s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000);
        let d = f16_to_f32(scale_u16);
        let mut y = i * 256;
        for ib in 0..8 {
            let sh = 6 * (ib % 2);
            let dl1 = d * (2.0 * ((sc(ib / 2) >> sh) & 7) as f32 + 1.0);
            let dl2 = d * (2.0 * ((sc(ib / 2) >> (sh + 3)) & 7) as f32 + 1.0);
            let qs = &b[4 * ib..4 * ib + 4];
            let qh = &b[32 + 2 * ib..32 + 2 * ib + 2];
            let idx = [
                qs[0] as u16 | (((qh[0] as u16) << 8) & 0x700),
                qs[1] as u16 | (((qh[0] as u16) << 4) & 0x700),
                qs[2] as u16 | (((qh[1] as u16) << 8) & 0x700),
                qs[3] as u16 | (((qh[1] as u16) << 4) & 0x700),
            ];
            let delta = [
                if qh[0] & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh[0] & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh[1] & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh[1] & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            ];
            for l in 0..4 {
                let grid = IQ1S_GRID[idx[l] as usize];
                let dl = if l < 2 { dl1 } else { dl2 };
                for j in 0..8 {
                    let g = ((grid >> (8 * j)) & 0xFF) as u8 as i8 as f32;
                    out[y + j] = dl * (g + delta[l]);
                }
                y += 8;
            }
        }
    }
    Ok(())
}

fn dequant_q3_k(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 256;
    if data.len() < nb * 110 {
        return Err("Q3_K row too short".into());
    }
    let kmask1: u32 = 0x0303_0303;
    let kmask2: u32 = 0x0f0f_0f0f;
    for i in 0..nb {
        let b = &data[i * 110..(i + 1) * 110];
        let hm = &b[0..32];
        let q = &b[32..96];
        let sc12 = &b[96..108];
        let d_all = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));
        let mut aux = [0u32; 4];
        aux[0] = u32::from_le_bytes([sc12[0], sc12[1], sc12[2], sc12[3]]);
        aux[1] = u32::from_le_bytes([sc12[4], sc12[5], sc12[6], sc12[7]]);
        aux[2] = u32::from_le_bytes([sc12[8], sc12[9], sc12[10], sc12[11]]);
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        let scales = unsafe { std::slice::from_raw_parts(aux.as_ptr() as *const i8, 16) };
        let mut is = 0usize;
        let mut y = i * 256;
        let mut m: u8 = 1;
        for n128 in 0..2 {
            let mut shift = 0u32;
            let qbase = n128 * 32;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let x = ((q[qbase + l] >> shift) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 };
                    out[y] = dl * x as f32;
                    y += 1;
                }
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let x = ((q[qbase + l + 16] >> shift) & 3) as i32 - if hm[l + 16] & m != 0 { 0 } else { 4 };
                    out[y] = dl * x as f32;
                    y += 1;
                }
                shift += 2;
                m <<= 1;
            }
        }
    }
    Ok(())
}

fn dequant_q4_k(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 256;
    if data.len() < nb * 144 {
        return Err("Q4_K row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 144..(i + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let min = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let scales = &b[4..16];
        let qs = &b[16..144];
        let mut is = 0usize;
        let mut y = i * 256;
        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            let q = &qs[j * 32..j * 32 + 32];
            for l in 0..32 {
                out[y] = d1 * (q[l] & 0xF) as f32 - m1;
                y += 1;
            }
            for l in 0..32 {
                out[y] = d2 * (q[l] >> 4) as f32 - m2;
                y += 1;
            }
            is += 2;
        }
    }
    Ok(())
}

fn dequant_q5_k(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 256;
    if data.len() < nb * 176 {
        return Err("Q5_K row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 176..(i + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let min = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let scales = &b[4..16];
        let qh = &b[16..48];
        let ql = &b[48..176];
        let mut is = 0usize;
        let mut y = i * 256;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            // qh is 32 bytes: qh[l] holds all 8 high bits for position l across
            // the 4 j-groups (bit u1 = low half, u2 = high half of group j).
            let qlh = &qh[..32];
            let qlq = &ql[j * 32..j * 32 + 32];
            for l in 0..32 {
                let v = (qlq[l] & 0xF) as u32 + if qlh[l] & u1 != 0 { 16 } else { 0 };
                out[y] = d1 * v as f32 - m1;
                y += 1;
            }
            for l in 0..32 {
                let v = (qlq[l] >> 4) as u32 + if qlh[l] & u2 != 0 { 16 } else { 0 };
                out[y] = d2 * v as f32 - m2;
                y += 1;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(())
}

fn dequant_q6_k(data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let nb = n / 256;
    if data.len() < nb * 210 {
        return Err("Q6_K row too short".into());
    }
    for i in 0..nb {
        let b = &data[i * 210..(i + 1) * 210];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc = &b[192..208];
        let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
        for n128 in 0..2 {
            let scb = &sc[n128 * 8..n128 * 8 + 8];
            for l in 0..32 {
                let is = l / 16;
                let qhb = qh[n128 * 32 + l];
                let qlb0 = ql[n128 * 64 + l];
                let qlb1 = ql[n128 * 64 + l + 32];
                let q1 = ((qlb0 & 0xF) | (((qhb >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((qlb1 & 0xF) | (((qhb >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((qlb0 >> 4) | (((qhb >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((qlb1 >> 4) | (((qhb >> 6) & 3) << 4)) as i32 - 32;
                let base = i * 256 + n128 * 128 + l;
                out[base] = d * scb[is] as i8 as f32 * q1 as f32;
                out[base + 32] = d * scb[is + 2] as i8 as f32 * q2 as f32;
                out[base + 64] = d * scb[is + 4] as i8 as f32 * q3 as f32;
                out[base + 96] = d * scb[is + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_name_parsing() {
        assert_eq!(
            split_name_parts("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"),
            Some(("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS".to_string(), 2, 2))
        );
        assert_eq!(
            split_name_parts("model-00001-of-00003.gguf"),
            Some(("model".to_string(), 1, 3))
        );
        assert_eq!(split_name_parts("Qwen3-30B-A3B-Q4_K_M.gguf"), None);
        assert_eq!(split_name_parts("model-00000-of-00002.gguf"), None);
        assert_eq!(split_name_parts("model-00003-of-00002.gguf"), None);
        assert_eq!(split_name_parts("model-0001-of-0002.gguf"), None);
    }

    #[test]
    fn f16_roundtrip() {
        for &f in &[0.0f32, 1.0, -1.0, 0.5, 3.14159, 65504.0, 6.1e-5, -2.5] {
            let h = f32_to_f16(f);
            let g = f16_to_f32(h);
            assert!((g - f).abs() <= f.abs() * 1e-3 + 1e-6, "f16 {f} -> {g}");
        }
    }

    #[test]
    fn q4_k_dequant_len() {
        // one all-zero superblock should produce all zeros
        let data = vec![0u8; 144];
        let mut out = vec![1.0f32; 256];
        dequantize_row(GgmlType::Q4_K, &data, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q6_k_second_half_uses_its_own_scales() {
        // Q6_K: ql[128], qh[64], scales[16], d(f16). With ql=qh=0 every
        // quant is -32; scales[0..8]=1, scales[8..16]=2 and d=1.0 must give
        // -32 for values 0..127 and -64 for values 128..255 (the second 128
        // half uses scales[8..16]).
        let mut b = vec![0u8; 210];
        b[192..200].fill(1);
        b[200..208].fill(2);
        b[208] = 0x00;
        b[209] = 0x3c; // f16 1.0
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::Q6_K, &b, &mut out).unwrap();
        assert!(out[..128].iter().all(|&v| v == -32.0), "first half");
        assert!(out[128..].iter().all(|&v| v == -64.0), "second half");
    }

    /// Reference PTQ1_0 packer mirroring `quantize_row_ptq1_0_ref` in
    /// ggml-quants.c (used to build known blocks in tests). `trits` are
    /// -1/0/+1 and `d` is the group amax.
    fn pack_ptq1_0(trits: &[i8; 128], d: f32) -> Vec<u8> {
        let mut b = vec![0u8; 28];
        let d_h = f32_to_f16(d);
        b[26..28].copy_from_slice(&d_h.to_le_bytes());
        let q = |vals: &[i8]| -> u8 {
            let mut acc = 0u32;
            for &v in vals {
                acc = acc * 3 + (v as i32 + 1) as u32;
            }
            ((acc * 256 + 242) / 243) as u8
        };
        // stage 0 (c=32) cannot fit in qs, skipped; stage c=16: qs[0..16]
        for m in 0..16 {
            let vals: Vec<i8> = (0..5).map(|n| trits[m + n * 16]).collect();
            b[m] = q(&vals);
        }
        // stage c=8: qs[16..24] covers elements 80..119
        for m in 0..8 {
            let vals: Vec<i8> = (0..5).map(|n| trits[80 + m + n * 8]).collect();
            b[16 + m] = q(&vals);
        }
        // qh: 4 trits per byte, two streams over elements 120..127; the
        // first trit is shifted to the most significant position
        for h in 0..2 {
            let mut acc = 0u32;
            for m in 0..4 {
                acc = acc * 3 + (trits[120 + h + 2 * m] as i32 + 1) as u32;
            }
            acc *= 3;
            b[24 + h] = ((acc * 256 + 242) / 243) as u8;
        }
        b
    }

    #[test]
    fn ptq1_0_layout_and_all_zero_trits() {
        assert_eq!(GgmlType::MXFP4.block_layout(), Some((32, 17)));
        // One MXFP4 block: e8m0=127 -> scale 1.0; nibbles [0,1,2,3,4,5,6,7, 8..15].
        let mut blk = vec![0u8; 17];
        blk[0] = 127;
        for i in 0..16 { blk[1 + i] = (((2 * i + 1) & 15) as u8) << 4 | ((2 * i) & 15) as u8; }
        let mut out = vec![0f32; 32];
        dequantize_row(GgmlType::MXFP4, &blk, &mut out).unwrap();
        let e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for i in 0..16 {
            let lo = (2 * i) & 15;
            let hi = (2 * i + 1) & 15;
            assert_eq!(out[i], if lo >= 8 { -e2m1[lo & 7] } else { e2m1[lo] }, "mxfp4 low {i}");
            assert_eq!(out[i + 16], if hi >= 8 { -e2m1[hi & 7] } else { e2m1[hi] }, "mxfp4 high {i}");
        }
        assert_eq!(GgmlType::PTQ1_0.block_layout(), Some((128, 28)));
        // All-zero trits: qs bytes 128 (xi=1 packs to Q=121 or 40), qh 127.
        let trits = [0i8; 128];
        let blk = pack_ptq1_0(&trits, 1.0);
        assert_eq!(&blk[0..16], &[128u8; 16], "qs 16-stream bytes");
        assert_eq!(&blk[16..24], &[128u8; 8], "qs 8-stream bytes");
        assert_eq!(&blk[24..26], &[127u8; 2], "qh bytes");
        assert_eq!(&blk[26..28], &[0x00, 0x3c], "d=1.0 f16");
        let mut out = vec![9.0f32; 128];
        dequantize_row(GgmlType::PTQ1_0, &blk, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0), "{out:?}");
    }

    #[test]
    fn ptq1_0_roundtrip_ternary_all_positions() {
        // Deterministic ternary pattern that exercises every stream/offset:
        // trit(i) = ((i*7 + 1) % 3) - 1, d = 2.0 (exact in f16).
        let mut trits = [0i8; 128];
        for (i, t) in trits.iter_mut().enumerate() {
            *t = (((i * 7 + 1) % 3) as i8) - 1;
        }
        let d = 2.0f32;
        let blk = pack_ptq1_0(&trits, d);
        let mut out = vec![0f32; 128];
        dequantize_row(GgmlType::PTQ1_0, &blk, &mut out).unwrap();
        for i in 0..128 {
            assert_eq!(out[i], trits[i] as f32 * d, "index {i}");
        }
        // A lone +1 at element 0 packs qs[0] = 213, rest all-zero trits.
        let mut one = [0i8; 128];
        one[0] = 1;
        let blk1 = pack_ptq1_0(&one, 1.0);
        assert_eq!(blk1[0], 213);
        assert_eq!(&blk1[1..24], &[128u8; 23]);
        dequantize_row(GgmlType::PTQ1_0, &blk1, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
        assert!(out[1..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn ptq1_0_roundtrip_multiblock_and_errors() {
        // Two blocks with different scales; d=0.5 is exact in f16.
        let mut trits = [0i8; 128];
        for (i, t) in trits.iter_mut().enumerate() {
            *t = ((i % 3) as i8) - 1;
        }
        let mut data = pack_ptq1_0(&trits, 0.5);
        data.extend_from_slice(&pack_ptq1_0(&trits, 4.0));
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::PTQ1_0, &data, &mut out).unwrap();
        for i in 0..128 {
            assert_eq!(out[i], trits[i] as f32 * 0.5);
            assert_eq!(out[128 + i], trits[i] as f32 * 4.0);
        }
        let mut short = vec![0f32; 128];
        assert!(dequantize_row(GgmlType::PTQ1_0, &data[..27], &mut short).is_err());
        let mut bad = vec![0f32; 100];
        assert!(dequantize_row(GgmlType::PTQ1_0, &data, &mut bad).is_err());
    }
}

#[cfg(test)]
mod iq_golden_tests;
