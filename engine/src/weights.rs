use std::collections::HashMap;
use wasm_bindgen::JsValue;
use web_sys::{GpuBuffer, GpuBufferDescriptor, GpuDevice};

const STORAGE: u32 = 0x0080;
const COPY_DST: u32 = 0x0008;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    Kfw1,
    Kfw2,
    Kdt1,
    K3d1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorSlice {
    pub u32_offset: u32,
    pub num_elems: u32,
}

pub fn parse_kfw(bytes: &[u8]) -> Result<(WeightFormat, HashMap<u32, TensorSlice>, &[u8]), String> {
    if bytes.len() < 8 {
        return Err("Invalid KFW weight header (too short)".to_string());
    }
    let format = match &bytes[0..4] {
        b"KFW1" => WeightFormat::Kfw1,
        b"KFW2" => WeightFormat::Kfw2,
        b"KDT1" => WeightFormat::Kdt1,
        b"K3D1" => WeightFormat::K3d1,
        other => {
            return Err(format!("Invalid weight header magic: {other:?}"));
        }
    };

    let n_tensors = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let table_bytes = n_tensors
        .checked_mul(16)
        .ok_or_else(|| "KFW tensor count overflow".to_string())?;
    let table_end = 8usize
        .checked_add(table_bytes)
        .ok_or_else(|| "KFW table size overflow".to_string())?;
    if bytes.len() < table_end {
        return Err("Truncated KFW tensor table".to_string());
    }

    let data_blob = &bytes[table_end..];
    let mut tensors = HashMap::with_capacity(n_tensors);

    for i in 0..n_tensors {
        let base = 8 + i * 16;
        let name_hash = u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap());
        let byte_offset = u32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap());
        let num_elems = u32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap());

        if byte_offset % 4 != 0 {
            return Err(format!(
                "KFW tensor offset must be 4-byte aligned (index {i}, offset {byte_offset})"
            ));
        }

        let raw_bytes = (num_elems as usize)
            .checked_mul(2)
            .ok_or_else(|| format!("KFW tensor size overflow (index {i})"))?;
        let aligned_bytes = raw_bytes
            .checked_add(3)
            .map(|v| v & !3)
            .ok_or_else(|| format!("KFW tensor alignment overflow (index {i})"))?;
        let end = (byte_offset as usize)
            .checked_add(aligned_bytes)
            .ok_or_else(|| format!("KFW tensor end offset overflow (index {i})"))?;

        if end > data_blob.len() {
            return Err(format!(
                "KFW tensor out of bounds (index {i}, end {end} > data len {})",
                data_blob.len()
            ));
        }

        if tensors
            .insert(
                name_hash,
                TensorSlice {
                    u32_offset: byte_offset / 4,
                    num_elems,
                },
            )
            .is_some()
        {
            return Err(format!(
                "Duplicate KFW tensor name hash 0x{name_hash:08x} (index {i})"
            ));
        }
    }

    Ok((format, tensors, data_blob))
}

pub fn parse_kfw1(bytes: &[u8]) -> Result<(HashMap<u32, TensorSlice>, &[u8]), String> {
    let (fmt, tensors, blob) = parse_kfw(bytes)?;
    if fmt != WeightFormat::Kfw1 {
        return Err(format!("Expected KFW1 weight format, got {fmt:?}"));
    }
    Ok((tensors, blob))
}

pub struct WeightStore {
    pub format: WeightFormat,
    pub buffer: GpuBuffer,
    tensors: HashMap<u32, TensorSlice>,
}

impl WeightStore {
    pub fn from_kfw_bytes(device: &GpuDevice, bytes: &[u8]) -> Result<Self, JsValue> {
        let (format, tensors, data_blob) = parse_kfw(bytes).map_err(|e| JsValue::from_str(&e))?;

        let aligned_len = (data_blob.len() + 3) & !3;
        let buffer = device.create_buffer(&GpuBufferDescriptor::new_with_f64(
            aligned_len as f64,
            STORAGE | COPY_DST,
        ))?;

        if data_blob.len() % 4 == 0 {
            device
                .queue()
                .write_buffer_with_u32_and_u8_slice(&buffer, 0, data_blob)?;
        } else {
            let mut padded = Vec::with_capacity(aligned_len);
            padded.extend_from_slice(data_blob);
            padded.resize(aligned_len, 0);
            device
                .queue()
                .write_buffer_with_u32_and_u8_slice(&buffer, 0, &padded)?;
        }

        Ok(Self {
            format,
            buffer,
            tensors,
        })
    }

    pub fn get(&self, layer_name: &str) -> Result<TensorSlice, JsValue> {
        let hash = fnv1a_32(layer_name.as_bytes());
        self.tensors
            .get(&hash)
            .copied()
            .ok_or_else(|| JsValue::from_str(&format!("Missing tensor: {layer_name}")))
    }

    pub fn get_checked(&self, layer_name: &str, expected_elems: u32) -> Result<TensorSlice, JsValue> {
        let slice = self.get(layer_name)?;
        if slice.num_elems != expected_elems {
            return Err(JsValue::from_str(&format!(
                "Tensor size mismatch for {layer_name}: got {}, expected {expected_elems}",
                slice.num_elems
            )));
        }
        Ok(slice)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

pub const fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u32;
        hash = hash.wrapping_mul(0x0100_0193);
        i += 1;
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_kfw(entries: &[(&str, u32, u32)], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KFW1");
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (name, offset, num_elems) in entries {
            out.extend_from_slice(&fnv1a_32(name.as_bytes()).to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&num_elems.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn fnv1a_32_known_value() {
        assert_eq!(fnv1a_32(b"foobar"), 0xbf9c_f968);
        assert_eq!(fnv1a_32(b""), 0x811c_9dc5);
    }

    #[test]
    fn parse_kfw1_valid() {
        let data = vec![0u8; 16]; // 4 bytes (3 elems padded) + 12 bytes (6 elems)
        let bytes = build_kfw(&[("a", 0, 3), ("b", 4, 6)], &data);
        let (map, blob) = parse_kfw1(&bytes).expect("should parse valid KFW1");
        assert_eq!(blob.len(), 16);
        assert_eq!(
            map.get(&fnv1a_32(b"a")),
            Some(&TensorSlice {
                u32_offset: 0,
                num_elems: 3
            })
        );
        assert_eq!(
            map.get(&fnv1a_32(b"b")),
            Some(&TensorSlice {
                u32_offset: 1,
                num_elems: 6
            })
        );
    }

    #[test]
    fn parse_kfw1_rejects_bad_magic() {
        let mut bytes = build_kfw(&[], &[]);
        bytes[0] = b'X';
        assert!(parse_kfw1(&bytes).is_err());
        assert!(parse_kfw1(b"KFW").is_err());
    }

    #[test]
    fn parse_kfw1_rejects_truncated_table() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"KFW1");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 16]); // only 1 entry instead of 2
        assert!(parse_kfw1(&bytes).is_err());
    }

    #[test]
    fn parse_kfw1_rejects_misaligned_offset() {
        let bytes = build_kfw(&[("bad", 2, 2)], &[0u8; 8]);
        assert!(parse_kfw1(&bytes).is_err());
    }

    #[test]
    fn parse_kfw1_rejects_out_of_bounds_tensor() {
        let bytes = build_kfw(&[("oob", 4, 4)], &[0u8; 8]);
        assert!(parse_kfw1(&bytes).is_err());
    }

    #[test]
    fn parse_kfw_supports_kfw2_and_kdt1() {
        let mut kfw2 = build_kfw(&[("x", 0, 4)], &[0u8; 8]);
        kfw2[0..4].copy_from_slice(b"KFW2");
        let (fmt2, map2, _) = parse_kfw(&kfw2).expect("KFW2 should parse");
        assert_eq!(fmt2, WeightFormat::Kfw2);
        assert_eq!(map2.len(), 1);
        assert!(parse_kfw1(&kfw2).is_err());

        let mut kdt1 = build_kfw(&[("d", 0, 4)], &[0u8; 8]);
        kdt1[0..4].copy_from_slice(b"KDT1");
        let (fmtd, mapd, _) = parse_kfw(&kdt1).expect("KDT1 should parse");
        assert_eq!(fmtd, WeightFormat::Kdt1);
        assert_eq!(mapd.len(), 1);
    }
}
