//! Bit packing, zigzag, and VByte integer packing. Scalar `no_std`.

use alloc::vec::Vec;

pub fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

pub fn unzigzag_u32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ (-((v & 1) as i32))
}

pub fn write_u32_le(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn write_u16_le(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn read_u32_le(b: &[u8], i: &mut usize) -> Result<u32, &'static str> {
    let end = i.checked_add(4).ok_or("u32 eof")?;
    if end > b.len() {
        return Err("u32 eof");
    }
    let v = u32::from_le_bytes(b[*i..end].try_into().unwrap());
    *i = end;
    Ok(v)
}

pub fn read_u16_le(b: &[u8], i: &mut usize) -> Result<u16, &'static str> {
    let end = i.checked_add(2).ok_or("u16 eof")?;
    if end > b.len() {
        return Err("u16 eof");
    }
    let v = u16::from_le_bytes(b[*i..end].try_into().unwrap());
    *i = end;
    Ok(v)
}

pub fn vbyte_encode(vals: &[u32], out: &mut Vec<u8>) {
    for &v0 in vals {
        let mut v = v0;
        while v >= 128 {
            out.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
}

pub fn bitpack_encode(vals: &[u32], out: &mut Vec<u8>) -> u8 {
    let mut max = 0u32;
    for &v in vals {
        if v > max {
            max = v;
        }
    }
    let bits = if max == 0 {
        1
    } else {
        (32 - max.leading_zeros()) as u8
    };
    out.push(bits);
    let mut acc = 0u64;
    let mut n = 0u8;
    for &v in vals {
        acc |= (v as u64) << n;
        n += bits;
        while n >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    }
    if n > 0 {
        out.push(acc as u8);
    }
    bits
}
