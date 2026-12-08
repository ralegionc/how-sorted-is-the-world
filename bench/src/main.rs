//! Times Rust's adaptive stable sort (driftsort), unstable sort (ipnsort) and an LSD radix sort
//! on columns read from a binary file.
//! Input: u32 count, then per column: u8 kind (0 = i64, 1 = f64), u32 n, n little-endian 8-byte values.
//! Output (stdout, CSV): id,n,stable_ns,unstable_ns,radix_ns  (median ns per sort over 7 reps)
use std::io::{Read, Write};
use std::time::Instant;

fn key(kind: u8, bits: u64) -> u64 {
    // order-preserving map to u64
    if kind == 0 {
        bits ^ (1u64 << 63)
    } else if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1u64 << 63)
    }
}

fn radix_sort(v: &mut Vec<u64>, buf: &mut Vec<u64>) {
    let n = v.len();
    buf.resize(n, 0);
    for shift in (0..64).step_by(8) {
        let mut counts = [0usize; 256];
        for &x in v.iter() {
            counts[((x >> shift) & 0xff) as usize] += 1;
        }
        if counts.iter().any(|&c| c == n) {
            continue; // every value shares this byte
        }
        let mut sum = 0;
        for c in counts.iter_mut() {
            let t = *c;
            *c = sum;
            sum += t;
        }
        for &x in v.iter() {
            let b = ((x >> shift) & 0xff) as usize;
            buf[counts[b]] = x;
            counts[b] += 1;
        }
        std::mem::swap(v, buf);
    }
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn time_it<T: Clone, F: FnMut(&mut T)>(data: &T, n: usize, mut f: F) -> f64 {
    let m = std::cmp::max(1, (1usize << 16) / n.max(1));
    let mut reps = Vec::with_capacity(7);
    for _ in 0..7 {
        let mut copies: Vec<T> = (0..m).map(|_| data.clone()).collect();
        let t = Instant::now();
        for c in copies.iter_mut() {
            f(c);
        }
        reps.push(t.elapsed().as_nanos() as f64 / m as f64);
        std::hint::black_box(&copies);
    }
    median(reps)
}

fn main() {
    let path = std::env::args().nth(1).expect("input file");
    let mut bytes = Vec::new();
    std::fs::File::open(path).unwrap().read_to_end(&mut bytes).unwrap();
    let mut p = 0usize;
    let rd32 = |b: &[u8], p: &mut usize| { let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap()); *p += 4; v };
    let count = rd32(&bytes, &mut p);
    let out = std::io::stdout();
    let mut out = out.lock();
    writeln!(out, "id,n,stable_ns,unstable_ns,radix_ns").unwrap();
    for id in 0..count {
        let kind = bytes[p];
        p += 1;
        let n = rd32(&bytes, &mut p) as usize;
        let raw: Vec<u64> = (0..n).map(|i| u64::from_le_bytes(bytes[p + 8 * i..p + 8 * i + 8].try_into().unwrap())).collect();
        p += 8 * n;
        let (st, un) = if kind == 0 {
            let v: Vec<i64> = raw.iter().map(|&b| b as i64).collect();
            (time_it(&v, n, |c| c.sort()), time_it(&v, n, |c| c.sort_unstable()))
        } else {
            let v: Vec<f64> = raw.iter().map(|&b| f64::from_bits(b)).collect();
            (time_it(&v, n, |c| c.sort_by(|a, b| a.total_cmp(b))),
             time_it(&v, n, |c| c.sort_unstable_by(|a, b| a.total_cmp(b))))
        };
        let keys: Vec<u64> = raw.iter().map(|&b| key(kind, b)).collect();
        let mut buf = Vec::new();
        let mut check = keys.clone();
        radix_sort(&mut check, &mut buf);
        let mut want = keys.clone();
        want.sort_unstable();
        assert!(check == want, "radix sort wrong on column {}", id);
        let rx = time_it(&keys, n, |c| radix_sort(c, &mut buf));
        writeln!(out, "{},{},{:.1},{:.1},{:.1}", id, n, st, un, rx).unwrap();
    }
}
