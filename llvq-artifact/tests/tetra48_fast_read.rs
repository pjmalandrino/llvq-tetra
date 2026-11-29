//! The two readers of a record against each other: `read_record`, which
//! unpacks a Tetra record into one index and one gain a block, and
//! `read_record_tetra48`, which reads it straight into the served words.
//!
//! The second exists for the load's cost (finding LOAD-02 of the 2026-11-28
//! audit) and must be the first one in everything a caller can see: the same
//! bytes consumed, the same fields, the words `transcode_tetra48` builds from
//! the first one's codes, and the same error, variant and message, on every
//! hostile record. These tests feed both readers synthetic records of every
//! kind and every way of breaking one, in memory, in the fast loop.

use llvq_artifact::tetra48::{stride_u32, transcode_tetra48};
use llvq_artifact::{
    read_record, read_record_tetra48, write_matrix_int4, write_matrix_raw, CodeKind, Int4Matrix,
    RawMatrix, Record, ServedRecord, DEFAULT_VERSION, FIRST_KINDED_VERSION, INT4G128_BITS,
    INT4G128_GROUP, TETRA_SHELL_CAP,
};
use llvq_core::{SplitMix64, DIM};
use llvq_search::tetra::LABEL_BITS;

/// Bytes after the record, so a reader that consumed too few or too many is
/// seen by what it leaves.
const SENTINEL: [u8; 5] = [0xde, 0xad, 0xbe, 0xef, 0x42];

fn tetra(d_out: usize, d_in: usize, rotated: bool, seed: u64) -> RawMatrix {
    let mut rng = SplitMix64::new(seed);
    let n = d_out * (d_in / DIM);
    RawMatrix {
        name: format!("model.layers.3.mlp.up_proj.{d_out}x{d_in}.weight"),
        d_out,
        d_in,
        kind: CodeKind::Tetra,
        indices: (0..n).map(|_| rng.next() >> (64 - LABEL_BITS)).collect(),
        gains: (0..n).map(|_| (rng.next() & 1) as u32).collect(),
        row_scales: (0..d_out).map(|_| rng.next_f64() + 0.5).collect(),
        centroids: vec![0.71, 1.13],
        rotation_seed: rotated.then_some(seed ^ 0x55),
        shell_cap: TETRA_SHELL_CAP,
        tail: (0..d_out * (d_in % DIM)).map(|_| (rng.next_f64() - 0.5) as f32 as f64).collect(),
    }
}

/// A Ball record at cap 12 with four centroids, so its gain field is two bits.
fn ball(d_out: usize, d_in: usize) -> RawMatrix {
    let mut rng = SplitMix64::new(0xba11);
    let n = d_out * (d_in / DIM);
    RawMatrix {
        name: "model.layers.0.self_attn.q_proj.weight".into(),
        d_out,
        d_in,
        kind: CodeKind::Ball,
        // Small indices: every one of them is inside the cap-12 ball.
        indices: (0..n).map(|_| rng.next() % 100_000).collect(),
        gains: (0..n).map(|_| (rng.next() % 4) as u32).collect(),
        row_scales: vec![0.25; d_out],
        centroids: vec![0.5, 0.7, 0.9, 1.1],
        rotation_seed: Some(7),
        shell_cap: 12,
        tail: vec![0.125; d_out * (d_in % DIM)],
    }
}

fn int4(d_out: usize, d_in: usize) -> Int4Matrix {
    let mut rng = SplitMix64::new(0x1a74);
    let groups = d_out * d_in / INT4G128_GROUP;
    Int4Matrix {
        name: "model.layers.0.self_attn.v_proj.weight".into(),
        d_out,
        d_in,
        bits: INT4G128_BITS,
        group: INT4G128_GROUP,
        packed: (0..d_out * d_in / 2).map(|_| rng.next() as u8).collect(),
        scales: (0..groups).map(|i| 0x1400 + i as u16).collect(),
        biases: (0..groups).map(|i| 0x9400 + i as u16).collect(),
    }
}

fn record_bytes(version: u32, m: &RawMatrix) -> Vec<u8> {
    let mut out = Vec::new();
    write_matrix_raw(&mut out, version, m).expect("a valid record serializes");
    out
}

type Both = ((Result<Record, String>, usize), (Result<ServedRecord, String>, usize));

/// Both readers over `bytes`, followed by the sentinel when `sentinel` is set:
/// what each returned, and how many bytes each left.
fn both(bytes: &[u8], version: u32, pad: usize, sentinel: bool) -> Both {
    let mut buf = bytes.to_vec();
    if sentinel {
        buf.extend_from_slice(&SENTINEL);
    }
    let mut a = &buf[..];
    let old = read_record(&mut a, version).map_err(|e| format!("{e:?} / {e}"));
    let mut b = &buf[..];
    let new = read_record_tetra48(&mut b, version, pad).map_err(|e| format!("{e:?} / {e}"));
    ((old, a.len()), (new, b.len()))
}

/// The served words the old route gives: `transcode_tetra48` on the unpacked
/// codes, then the bytes as little-endian words and `pad` zero words, which is
/// what `fused::Transcoder` and its `pack_plane_bytes` hand the kernel.
fn old_words(m: &RawMatrix, pad: usize) -> (usize, Vec<u32>) {
    let nblocks = m.d_in / DIM;
    let tb = transcode_tetra48(&m.indices, &m.gains, m.d_out, nblocks).expect("transcodes");
    let mut bytes = tb.data;
    bytes.resize(bytes.len() + 4 * pad, 0);
    let words = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    (tb.stride_u32, words)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Both readers agree on a valid record: the same bytes consumed, and for a
/// Tetra record every side field and the words of the old route.
fn assert_same_valid(bytes: &[u8], version: u32, pad: usize, what: &str) {
    let ((old, left_old), (new, left_new)) = both(bytes, version, pad, true);
    assert_eq!(left_old, SENTINEL.len(), "{what}: the old reader consumed the record");
    assert_eq!(left_new, left_old, "{what}: the two readers consumed different byte counts");
    match (old.expect(what), new.expect(what)) {
        (Record::Lattice(a), ServedRecord::Lattice(b)) => {
            assert_eq!(a.kind, CodeKind::Ball, "{what}");
            assert_eq!((a.name, a.d_out, a.d_in, a.kind), (b.name, b.d_out, b.d_in, b.kind), "{what}");
            assert_eq!((a.indices, a.gains), (b.indices, b.gains), "{what}");
            assert_eq!((bits(&a.row_scales), bits(&a.centroids), bits(&a.tail)), (bits(&b.row_scales), bits(&b.centroids), bits(&b.tail)), "{what}");
            assert_eq!((a.rotation_seed, a.shell_cap), (b.rotation_seed, b.shell_cap), "{what}");
        }
        (Record::Lattice(a), ServedRecord::Tetra48(b)) => {
            assert_eq!(a.kind, CodeKind::Tetra, "{what}");
            assert_eq!(a.shell_cap, TETRA_SHELL_CAP, "{what}");
            let (stride, words) = old_words(&a, pad);
            assert_eq!((b.blocks.d_out, b.blocks.nblocks), (a.d_out, a.d_in / DIM), "{what}");
            assert_eq!(b.blocks.stride_u32, stride, "{what}: stride");
            assert_eq!(b.blocks.words, words, "{what}: words");
            assert_eq!((a.name, a.d_out, a.d_in), (b.name, b.d_out, b.d_in), "{what}");
            assert_eq!((bits(&a.row_scales), bits(&a.centroids), bits(&a.tail)), (bits(&b.row_scales), bits(&b.centroids), bits(&b.tail)), "{what}");
            assert_eq!(a.rotation_seed, b.rotation_seed, "{what}");
        }
        (Record::Int4(a), ServedRecord::Int4(b)) => {
            assert_eq!((a.name, a.d_out, a.d_in, a.bits, a.group), (b.name, b.d_out, b.d_in, b.bits, b.group), "{what}");
            assert_eq!((a.packed, a.scales, a.biases), (b.packed, b.scales, b.biases), "{what}");
        }
        _ => panic!("{what}: the two readers returned different kinds of record"),
    }
}

/// Both readers refuse, with the same variant and the same message.
fn assert_same_refusal(bytes: &[u8], version: u32, what: &str) -> String {
    let ((old, _), (new, _)) = both(bytes, version, 1, false);
    let old = old.err().unwrap_or_else(|| panic!("{what}: the old reader accepted it"));
    let new = new.err().unwrap_or_else(|| panic!("{what}: the new reader accepted it"));
    assert_eq!(new, old, "{what}");
    old
}

/// The shapes of the 4B's Tetra matrices, scaled down in rows, and the edges:
/// odd and even block counts, a tail, no tail, a row narrower than a block,
/// no rows.
const SHAPES: [(usize, usize); 9] =
    [(3, 2560), (2, 9728), (2, 4096), (1, 24), (2, 48), (3, 72), (2, 2 * DIM + 16), (2, 10), (0, 96)];

#[test]
fn every_record_kind_reads_the_same_through_both_readers() {
    for (k, &(d_out, d_in)) in SHAPES.iter().enumerate() {
        for rotated in [false, true] {
            let m = tetra(d_out, d_in, rotated, 0x7e7a + k as u64);
            for pad in [0usize, 1, 2] {
                let what = format!("tetra {d_out}x{d_in} rotated {rotated} pad {pad}");
                assert_same_valid(&record_bytes(FIRST_KINDED_VERSION, &m), FIRST_KINDED_VERSION, pad, &what);
            }
        }
        let b = ball(d_out, d_in);
        for v in [DEFAULT_VERSION, FIRST_KINDED_VERSION] {
            assert_same_valid(&record_bytes(v, &b), v, 1, &format!("ball {d_out}x{d_in} v{v}"));
        }
    }
    for &(d_out, d_in) in &[(2usize, 256usize), (3, 128), (0, 128)] {
        let mut bytes = Vec::new();
        write_matrix_int4(&mut bytes, FIRST_KINDED_VERSION, &int4(d_out, d_in)).expect("an int4 record");
        assert_same_valid(&bytes, FIRST_KINDED_VERSION, 1, &format!("int4 {d_out}x{d_in}"));
    }
}

/// The word of every block is where the old route puts it, checked on one
/// matrix with the gain bit set and clear and the index at its extremes.
#[test]
fn the_extreme_words_land_where_the_transcoder_puts_them() {
    let mut m = tetra(2, 3 * DIM, false, 1);
    m.indices = vec![0, (1 << LABEL_BITS) - 1, 1, 1 << (LABEL_BITS - 1), 0x5555_5555_5555 & ((1 << LABEL_BITS) - 1), 0];
    m.gains = vec![1, 0, 1, 1, 0, 0];
    assert_same_valid(&record_bytes(FIRST_KINDED_VERSION, &m), FIRST_KINDED_VERSION, 1, "extremes");
    assert_eq!(stride_u32(3), 6);
}

/// A Tetra record with a tail and a rotation, cut at every byte: both readers
/// refuse every prefix, with the same named field.
#[test]
fn every_truncation_is_the_same_refusal() {
    let m = tetra(2, 2 * DIM + 16, true, 0xc0de);
    let bytes = record_bytes(FIRST_KINDED_VERSION, &m);
    let mut fields = std::collections::BTreeSet::new();
    for cut in 0..bytes.len() {
        let short = &bytes[..cut];
        // No sentinel after the cut: it would be read as the record's own
        // bytes, and a cut near the end would become a valid record.
        let old = read_record(&mut &short[..], FIRST_KINDED_VERSION).err().map(|e| format!("{e:?}"));
        let new = read_record_tetra48(&mut &short[..], FIRST_KINDED_VERSION, 1).err().map(|e| format!("{e:?}"));
        assert!(old.is_some(), "cut at {cut}: the old reader accepted a prefix");
        assert_eq!(new, old, "cut at {cut}");
        fields.insert(old.unwrap_or_default());
    }
    // Every field of the record is named by some cut.
    for field in ["name length", "\"name\"", "d_out", "d_in", "shell cap", "record code kind", "centroid count",
        "rotation seed", "rotation flag", "centroids", "row scales", "tail", "code length", "code stream"] {
        assert!(fields.iter().any(|f| f.contains(field)), "no cut named {field}: {fields:?}");
    }
}

/// Byte offsets of a v5 record's fields, from its name length.
struct At {
    shell_cap: usize,
    kind: usize,
    n_cent: usize,
    rot_flag: usize,
    d_in: usize,
    code_len: usize,
}

fn at(m: &RawMatrix) -> At {
    let d_in = 4 + m.name.len() + 4;
    let shell_cap = d_in + 4;
    let kind = shell_cap + 4;
    let n_cent = kind + 4;
    let rot_flag = n_cent + 4 + 8;
    let code_len = rot_flag + 4 + 8 * m.centroids.len() + 8 * m.d_out + 4 * m.tail.len();
    At { shell_cap, kind, n_cent, rot_flag, d_in, code_len }
}

fn put_u32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Every refusal the old reader makes on a Tetra record, made the same by the
/// new one: the shell cap that is not Tetra's, a centroid count other than
/// two, an unknown kind tag, a rotation of width zero, too wide or with too
/// large an odd factor (bounded on 2026-11-28), a code length shorter than
/// the blocks and one no file could hold, a name that is not UTF-8 and a name
/// length past the file.
#[test]
fn every_refusal_of_a_tetra_record_is_the_same() {
    let m = tetra(2, 2 * DIM, false, 0xbad);
    let good = record_bytes(FIRST_KINDED_VERSION, &m);
    let a = at(&m);
    let v = FIRST_KINDED_VERSION;
    let mut seen = Vec::new();
    let mut case = |what: &str, edit: &dyn Fn(&mut Vec<u8>), expect: &str| {
        let mut b = good.clone();
        edit(&mut b);
        let e = assert_same_refusal(&b, v, what);
        assert!(e.contains(expect), "{what}: {e}");
        seen.push(what.to_string());
    };
    for cap in [0u32, 11, 13, u32::MAX] {
        case(&format!("shell cap {cap}"), &|b: &mut Vec<u8>| put_u32(b, a.shell_cap, cap), "on a Tetra record");
    }
    for n in [0u32, 1, 3, 4, u32::MAX] {
        case(&format!("{n} centroids"), &|b: &mut Vec<u8>| put_u32(b, a.n_cent, n), "a Tetra matrix has two");
    }
    case("kind tag 3", &|b: &mut Vec<u8>| put_u32(b, a.kind, 3), "UnknownCodeKind");
    // A rotated record of width zero: no block, no tail, so the rotation is
    // the only claim d_in makes, and it is refused before anything is read.
    case("rotation of d_in 0", &|b: &mut Vec<u8>| { put_u32(b, a.d_in, 0); put_u32(b, a.rot_flag, 1) }, "no zero-width form");
    case("rotation of d_in 2^21", &|b: &mut Vec<u8>| { put_u32(b, a.d_in, 1 << 21); put_u32(b, a.rot_flag, 1) }, "wider than");
    case("rotation of odd factor 257", &|b: &mut Vec<u8>| { put_u32(b, a.d_in, 257 * 8); put_u32(b, a.rot_flag, 1) }, "odd factor 257");
    case("code length one byte short", &|b: &mut Vec<u8>| {
        let n = u64::from_le_bytes(b[a.code_len..a.code_len + 8].try_into().unwrap()) - 1;
        b[a.code_len..a.code_len + 8].copy_from_slice(&n.to_le_bytes());
        b.pop();
    }, "code stream");
    case("code length of u64::MAX", &|b: &mut Vec<u8>| b[a.code_len..a.code_len + 8].copy_from_slice(&u64::MAX.to_le_bytes()), "code stream");
    case("d_out past the row scales", &|b: &mut Vec<u8>| put_u32(b, a.d_in - 4, u32::MAX), "row scales");
    case("name not UTF-8", &|b: &mut Vec<u8>| b[4] = 0xff, "BadName");
    case("name length past the file", &|b: &mut Vec<u8>| put_u32(b, 0, u32::MAX), "\"name\"");
    assert_eq!(seen.len(), 18);

    // A code length longer than the blocks is a valid record: both readers
    // take the extra bytes as part of it and agree on the words.
    let mut long = good[..a.code_len].to_vec();
    let codes = &good[a.code_len + 8..];
    long.extend_from_slice(&(codes.len() as u64 + 3).to_le_bytes());
    long.extend_from_slice(codes);
    long.extend_from_slice(&[1, 2, 3]);
    assert_same_valid(&long, v, 1, "three bytes past the blocks");
}

/// The same record read as the wrong version, and an int4 or Ball record cut
/// or corrupted: the readers share those bodies, and still agree.
#[test]
fn the_shared_bodies_refuse_the_same() {
    let t = record_bytes(FIRST_KINDED_VERSION, &tetra(2, 48, false, 3));
    assert_same_refusal(&t, DEFAULT_VERSION, "a v5 Tetra record read as v4");
    let b = record_bytes(FIRST_KINDED_VERSION, &ball(2, 48));
    for cut in [10, b.len() - 1] {
        assert_same_refusal(&b[..cut], FIRST_KINDED_VERSION, &format!("ball cut at {cut}"));
    }
    let mut i = Vec::new();
    write_matrix_int4(&mut i, FIRST_KINDED_VERSION, &int4(2, 256)).expect("an int4 record");
    for cut in [10, i.len() - 1] {
        assert_same_refusal(&i[..cut], FIRST_KINDED_VERSION, &format!("int4 cut at {cut}"));
    }
}
