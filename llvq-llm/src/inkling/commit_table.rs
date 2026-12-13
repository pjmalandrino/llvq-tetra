//! The commit of a rows pass in one launch (lead C of `proofs/preregistration-inkling-pass-2026-12-13.md`): the table
//! of ring copies the launch reads, built from what each visit of the pass left, on every build.
//!
//! A rows pass (`Inkling::forward_rows`) reads four convolution rings a visit without moving them: the key and value
//! rings of the attention (`ad_kv_commit`, `kernels/ink_attn_rows.cu`) and the post-attention and post-MLP rings of
//! the glue (`glue_ring_commit`, `kernels/ink_glue_rows.cu`). Its commit moves each ring past the `n` rows kept: one
//! launch a ring, four a visit, 192 a pass of 48 visits. Each launch is the same copy: logical row `j` of the new
//! ring is `S[n + j]`, where `S` is the ring in logical order (`k1` rows from `pos`), then the rows of the pass,
//! row `t` at `t * stride + off` of its source. `ink_ring_commit` (`kernels/ink_commit.cu`) runs that copy for every
//! ring of the table in one launch. Pure copies of distinct buffers: the rings hold the bits the 192 launches leave.
//!
//! [`plan`] is the orchestration: it turns each visit's rings and sources ([`Visit`]) into four descriptors, with the
//! stride and the offset each old launch carried (the products' row width and the key or value offset for the
//! attention, the hidden width and 0 for the glue), and refuses what the old launches refused. [`CommitTable`]
//! checks every descriptor and lays the table out as the kernel reads it ([`COMMIT_WORDS`] words each).
//!
//! The file needs `std` alone: `llvq-cuda/tests/ink_commit_matches_served.rs` compiles this same file by path, builds
//! a table with [`plan`] over a mock buffer set, and runs the kernel text once over it against the 192 served
//! launches on the host. The tests below replay the table in Rust against what `n` one-row steps leave.

/// Words a descriptor takes in the table: the ring's address (low, high), the source's address (low, high), then
/// `c`, `k1`, `pos`, `n`, `stride`, `off`. `COMMIT_WORDS` of `ink_commit.cu`.
pub const COMMIT_WORDS: usize = 10;
/// The most ring rows (`taps - 1`) a descriptor may hold: the kernel's register array, `COMMIT_K1_MAX` of
/// `ink_commit.cu`.
pub const COMMIT_K1_MAX: usize = 16;
/// Threads a block of `ink_ring_commit`: one a channel.
pub const COMMIT_TG: usize = 256;

/// The four rings a visit commits, in the order the served commit launched them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// The attention's key ring (`ad_kv_commit` at the key offset).
    Key,
    /// The attention's value ring (`ad_kv_commit` at the value offset).
    Value,
    /// The glue's post-attention ring (`glue_ring_commit` on the attention outputs).
    PostAttn,
    /// The glue's post-MLP ring (`glue_ring_commit` on the routed experts' outputs).
    PostMlp,
}

/// Every family, in launch order.
pub const FAMILIES: [Family; 4] = [Family::Key, Family::Value, Family::PostAttn, Family::PostMlp];

/// A ring as the commit reads and writes it: the address of its first float, `taps` (rows held `taps - 1`, each of
/// `c` floats) and the physical row of its oldest input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingAt {
    pub addr: u64,
    pub taps: usize,
    pub c: usize,
    pub pos: usize,
}

/// A source of a pass's rows: the address of its first float and the floats readable from there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SrcAt {
    pub addr: u64,
    pub floats: usize,
}

/// What one visit of a rows pass leaves for its commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    /// Rows of the pass.
    pub t: usize,
    /// The attention's key and value rings.
    pub key: RingAt,
    pub value: RingAt,
    /// The attention products (`StageInRows::p`): row `t` at `t * p_stride`, its key columns at `off_k`, its value
    /// columns at `off_v`.
    pub products: SrcAt,
    pub p_stride: usize,
    pub off_k: usize,
    pub off_v: usize,
    /// The glue's two rings, `h` channels each, and their inputs `[t, h]`: the attention outputs and the routed
    /// experts' outputs.
    pub post_attn: RingAt,
    pub post_mlp: RingAt,
    pub attn_out: SrcAt,
    pub moe: SrcAt,
    pub h: usize,
}

/// One copy of the table: `ring`'s logical row `j` becomes `S[n + j]`, row `t` of the pass read at
/// `src + 4 * (t * stride + off)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub family: Family,
    pub visit: usize,
    pub ring: u64,
    pub src: u64,
    pub c: usize,
    pub k1: usize,
    pub pos: usize,
    pub n: usize,
    pub stride: usize,
    pub off: usize,
    /// Floats readable from `src`, for the bounds check.
    pub src_floats: usize,
}

impl Entry {
    /// The bytes the copy writes: the whole ring.
    fn ring_bytes(&self) -> (u64, u64) {
        (self.ring, self.ring + 4 * (self.k1 * self.c) as u64)
    }

    /// The bytes the copy may read of its source: rows `0..n` (rows `n..` are never read: `S[n + j]` reaches row
    /// `n - 1` at most, `j < k1`).
    fn src_bytes(&self) -> (u64, u64) {
        let last = (self.n - 1) * self.stride + self.off + self.c;
        (self.src + 4 * self.off as u64, self.src + 4 * last as u64)
    }
}

fn overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The copies of one commit, checked, in the order the served commit launched them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommitTable {
    entries: Vec<Entry>,
}

impl CommitTable {
    /// Add one copy, refused by name when the kernel could not run it as the served launch does: a ring of no
    /// channel or of more rows than the kernel holds, a ring position past its rows, an address not on a float, a
    /// read past the source, or a ring that overlaps another ring or any source of the table (the copies run at
    /// once: one ring written while another copy reads it would break the served order).
    pub fn push(&mut self, e: Entry) -> Result<(), String> {
        let who = format!("commit table: visit {} {:?}", e.visit, e.family);
        if e.n == 0 {
            return Err(format!("{who}: a copy of 0 rows (the commit of 0 rows launches nothing)"));
        }
        if e.c == 0 || e.k1 == 0 || e.k1 > COMMIT_K1_MAX || e.pos >= e.k1 {
            return Err(format!("{who}: {} rows of {} channels from row {}, the kernel holds 1 to {COMMIT_K1_MAX} rows", e.k1, e.c, e.pos));
        }
        if !e.ring.is_multiple_of(4) || !e.src.is_multiple_of(4) {
            return Err(format!("{who}: addresses {:#x}, {:#x} not on a float", e.ring, e.src));
        }
        if e.stride < e.c && e.n > 1 {
            return Err(format!("{who}: rows of {} channels {} floats apart", e.c, e.stride));
        }
        let need = (e.n - 1) * e.stride + e.off + e.c;
        if need > e.src_floats {
            return Err(format!("{who}: {} rows read {need} floats of a source of {}", e.n, e.src_floats));
        }
        let r = e.ring_bytes();
        for o in &self.entries {
            if overlap(r, o.ring_bytes()) || overlap(r, o.src_bytes()) || overlap(o.ring_bytes(), e.src_bytes()) {
                return Err(format!("{who}: its ring or source overlaps visit {} {:?}", o.visit, o.family));
            }
        }
        if overlap(r, e.src_bytes()) {
            return Err(format!("{who}: its ring overlaps its own source"));
        }
        self.entries.push(e);
        Ok(())
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The table as the kernel reads it, [`COMMIT_WORDS`] words a copy. Refused when a value does not fit a word.
    pub fn words(&self) -> Result<Vec<u32>, String> {
        let w = |v: usize, what: &str| u32::try_from(v).map_err(|_| format!("commit table: {what} {v} does not fit a word"));
        let mut out = Vec::with_capacity(self.entries.len() * COMMIT_WORDS);
        for e in &self.entries {
            out.extend([
                e.ring as u32,
                (e.ring >> 32) as u32,
                e.src as u32,
                (e.src >> 32) as u32,
                w(e.c, "channels")?,
                w(e.k1, "rows")?,
                w(e.pos, "position")?,
                w(e.n, "count")?,
                w(e.stride, "stride")?,
                w(e.off, "offset")?,
            ]);
        }
        Ok(out)
    }

    /// Blocks of [`COMMIT_TG`] threads a copy: enough for the widest ring. The grid is `len() * blocks_per_entry()`
    /// blocks, block `b` working on copy `b / blocks_per_entry()`.
    pub fn blocks_per_entry(&self) -> usize {
        self.entries.iter().map(|e| e.c.div_ceil(COMMIT_TG)).max().unwrap_or(0)
    }
}

/// The table of a pass's commit: `visits` in schedule order, `n` rows kept. Each visit gives four copies, in the
/// served order: key, value (source the products, stride `p_stride`, offset `off_k` or `off_v`), post-attention,
/// post-MLP (source the attention outputs or the experts' outputs, stride `h`, offset 0). Refused as the served
/// commit refuses: `n` past a visit's rows, a glue ring whose channels are not the hidden width, a key or value ring
/// not `c` channels of the products' layout. `n == 0` gives an empty table: the served commit launched nothing.
pub fn plan(visits: &[Visit], n: usize) -> Result<CommitTable, String> {
    let mut table = CommitTable::default();
    for (i, v) in visits.iter().enumerate() {
        if n > v.t {
            return Err(format!("commit table: visit {i}: {n} of {} rows", v.t));
        }
        for r in [&v.post_attn, &v.post_mlp] {
            if r.c != v.h {
                return Err(format!("commit table: visit {i}: a glue ring of {} channels for {} hidden", r.c, v.h));
            }
        }
        if v.key.c != v.value.c || v.off_k + v.key.c > v.p_stride || v.off_v + v.value.c > v.p_stride {
            return Err(format!(
                "commit table: visit {i}: key and value rings of {} and {} channels at {} and {} of products {} wide",
                v.key.c, v.value.c, v.off_k, v.off_v, v.p_stride
            ));
        }
        if n == 0 {
            continue;
        }
        let rows = [
            (Family::Key, v.key, v.products, v.p_stride, v.off_k),
            (Family::Value, v.value, v.products, v.p_stride, v.off_v),
            (Family::PostAttn, v.post_attn, v.attn_out, v.h, 0),
            (Family::PostMlp, v.post_mlp, v.moe, v.h, 0),
        ];
        for (family, ring, src, stride, off) in rows {
            if ring.taps < 2 {
                return Err(format!("commit table: visit {i} {family:?}: a ring of {} taps", ring.taps));
            }
            table.push(Entry {
                family,
                visit: i,
                ring: ring.addr,
                src: src.addr,
                c: ring.c,
                k1: ring.taps - 1,
                pos: ring.pos,
                n,
                stride,
                off,
                src_floats: src.floats,
            })?;
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mock buffer set: one arena of floats, an address the byte offset of a float in it.
    struct Arena {
        mem: Vec<f32>,
    }

    impl Arena {
        fn alloc(&mut self, n: usize, seed: u32) -> u64 {
            let at = self.mem.len();
            // Distinct, exactly representable values, so a misplaced copy shows.
            self.mem.extend((0..n).map(|i| (seed as f32) * 4096.0 + i as f32));
            // A gap of one float between buffers: an overlap check that is off by one shows.
            self.mem.push(-1.0);
            4 * at as u64
        }
        fn at(&self, addr: u64, i: usize) -> f32 {
            self.mem[addr as usize / 4 + i]
        }
    }

    /// The kernel's copy over the table words, in Rust: what `ink_ring_commit` does to the arena.
    fn replay(words: &[u32], bpe: usize, mem: &mut [f32]) {
        let entries = words.len() / COMMIT_WORDS;
        for b in 0..entries * bpe {
            let e = &words[(b / bpe) * COMMIT_WORDS..][..COMMIT_WORDS];
            let ring = (e[0] as u64 | (e[1] as u64) << 32) as usize / 4;
            let src = (e[2] as u64 | (e[3] as u64) << 32) as usize / 4;
            let (c, k1, pos, n, stride, off) = (e[4] as usize, e[5] as usize, e[6] as usize, e[7] as usize, e[8] as usize, e[9] as usize);
            for th in 0..COMMIT_TG {
                let ch = (b % bpe) * COMMIT_TG + th;
                if ch >= c {
                    continue;
                }
                let v: Vec<f32> = (0..k1)
                    .map(|j| {
                        let s = n + j;
                        if s < k1 {
                            mem[ring + ((pos + s) % k1) * c + ch]
                        } else {
                            mem[src + (s - k1) * stride + off + ch]
                        }
                    })
                    .collect();
                for (j, x) in v.into_iter().enumerate() {
                    mem[ring + j * c + ch] = x;
                }
            }
        }
    }

    /// What `n` one-row steps leave in `ring`, from the visit's description alone: the oldest input at row 0, then
    /// the next ones. Logical history: the ring from `pos`, then rows `0..n` of the source at `stride` and `off`.
    fn after_steps(a: &Arena, ring: &RingAt, src: u64, stride: usize, off: usize, n: usize) -> Vec<f32> {
        let k1 = ring.taps - 1;
        let mut hist: Vec<Vec<f32>> = (0..k1).map(|s| (0..ring.c).map(|ch| a.at(ring.addr, ((ring.pos + s) % k1) * ring.c + ch)).collect()).collect();
        for t in 0..n {
            hist.push((0..ring.c).map(|ch| a.at(src, t * stride + off + ch)).collect());
        }
        hist[hist.len() - k1..].concat()
    }

    /// 48 visits as the model lays them out: taps 4 everywhere, rings at varied positions, products wider than
    /// the key and value columns.
    fn visits(a: &mut Arena, t: usize, h: usize, c: usize) -> Vec<Visit> {
        let p_stride = 4 * c + 40;
        (0..48)
            .map(|i| {
                let seed = 16 * i as u32;
                let ring = |a: &mut Arena, ch: usize, s: u32, pos: usize| RingAt { addr: a.alloc(3 * ch, seed + s), taps: 4, c: ch, pos };
                let key = ring(a, c, 1, i % 3);
                let value = ring(a, c, 2, (i + 1) % 3);
                let post_attn = ring(a, h, 3, (i + 2) % 3);
                let post_mlp = ring(a, h, 4, i % 3);
                let products = SrcAt { addr: a.alloc(t * p_stride, seed + 5), floats: t * p_stride };
                let attn_out = SrcAt { addr: a.alloc(t * h, seed + 6), floats: t * h };
                let moe = SrcAt { addr: a.alloc(t * h, seed + 7), floats: t * h };
                Visit { t, key, value, products, p_stride, off_k: 2 * c + 8, off_v: 3 * c + 8, post_attn, post_mlp, attn_out, moe, h }
            })
            .collect()
    }

    /// Every ring of every visit, what `n` one-row steps leave, computed from the visits.
    fn expected(a: &Arena, vs: &[Visit], n: usize) -> Vec<Vec<f32>> {
        vs.iter()
            .flat_map(|v| {
                [
                    after_steps(a, &v.key, v.products.addr, v.p_stride, v.off_k, n),
                    after_steps(a, &v.value, v.products.addr, v.p_stride, v.off_v, n),
                    after_steps(a, &v.post_attn, v.attn_out.addr, v.h, 0, n),
                    after_steps(a, &v.post_mlp, v.moe.addr, v.h, 0, n),
                ]
            })
            .collect()
    }

    fn rings_now(a: &Arena, vs: &[Visit]) -> Vec<Vec<f32>> {
        let one = |r: &RingAt| (0..(r.taps - 1) * r.c).map(|i| a.at(r.addr, i)).collect::<Vec<_>>();
        vs.iter().flat_map(|v| [one(&v.key), one(&v.value), one(&v.post_attn), one(&v.post_mlp)]).collect()
    }

    fn run(table: &CommitTable, a: &mut Arena) {
        let words = table.words().unwrap();
        let bpe = table.blocks_per_entry();
        replay(&words, bpe, &mut a.mem);
    }

    /// The table [`plan`] builds over 48 mock visits, replayed, leaves every ring as `n` one-row steps do, for
    /// every count kept, at 1 to 16 rows; a commit of 0 rows is an empty table.
    #[test]
    fn the_planned_table_leaves_what_n_one_row_steps_leave() {
        for (t, c, h) in [(2, 64, 300), (8, 128, 520), (16, 64, 260)] {
            for n in 0..=t {
                let mut a = Arena { mem: vec![] };
                let vs = visits(&mut a, t, h, c);
                let want = expected(&a, &vs, n);
                let table = plan(&vs, n).unwrap();
                if n == 0 {
                    assert!(table.is_empty());
                    continue;
                }
                assert_eq!(table.len(), 4 * 48);
                assert_eq!(table.blocks_per_entry(), h.div_ceil(COMMIT_TG));
                run(&table, &mut a);
                assert_eq!(rings_now(&a, &vs), want, "t {t}, n {n}");
            }
        }
    }

    /// The test above would see each orchestration mistake: a swapped visit, a family missing, a count one off, a
    /// key read at the value offset. Each mutated table leaves other rings than `n` one-row steps.
    #[test]
    fn a_mutated_table_is_seen() {
        // One row kept: with taps 4 the new ring holds two old rows, so the ring's position is read.
        let (t, c, h, n) = (8, 64, 300, 1);
        let build = |a: &mut Arena| visits(a, t, h, c);
        type Mutate = Box<dyn Fn(&mut CommitTable)>;
        let mutants: Vec<(&str, Mutate)> = vec![
            ("swapped visit", Box::new(|tb: &mut CommitTable| {
                let (x, y) = (tb.entries[4].src, tb.entries[8].src);
                tb.entries[4].src = y;
                tb.entries[8].src = x;
            })),
            ("missing family", Box::new(|tb: &mut CommitTable| tb.entries.retain(|e| e.family != Family::PostMlp))),
            ("count one off", Box::new(|tb: &mut CommitTable| tb.entries[17].n += 1)),
            ("key at the value offset", Box::new(|tb: &mut CommitTable| tb.entries[0].off = tb.entries[1].off)),
            ("ring position lost", Box::new(|tb: &mut CommitTable| tb.entries[5].pos = (tb.entries[5].pos + 1) % 3)),
        ];
        for (name, m) in mutants {
            let mut a = Arena { mem: vec![] };
            let vs = build(&mut a);
            let want = expected(&a, &vs, n);
            let mut table = plan(&vs, n).unwrap();
            m(&mut table);
            run(&table, &mut a);
            assert_ne!(rings_now(&a, &vs), want, "{name}: not seen");
        }
    }

    /// What the served commit refused is refused, by name; a ring written by two copies, or over a source, too.
    #[test]
    fn the_plan_refuses_what_the_served_commit_refused() {
        let mut a = Arena { mem: vec![] };
        let vs = visits(&mut a, 4, 300, 64);
        assert!(plan(&vs, 5).unwrap_err().contains("5 of 4 rows"));
        let mut bad = vs.clone();
        bad[3].post_mlp.c = 64;
        assert!(plan(&bad, 2).unwrap_err().contains("glue ring of 64 channels"));
        let mut bad = vs.clone();
        bad[7].off_v = bad[7].p_stride;
        assert!(plan(&bad, 2).unwrap_err().contains("visit 7"));
        let mut bad = vs.clone();
        bad[9].value.addr = bad[2].key.addr;
        assert!(plan(&bad, 2).unwrap_err().contains("overlaps visit 2 Key"));
        let mut bad = vs.clone();
        bad[1].post_attn.addr = bad[1].products.addr;
        assert!(plan(&bad, 2).unwrap_err().contains("overlaps"));
        let mut bad = vs.clone();
        bad[0].moe.floats -= 1;
        assert!(plan(&bad, 4).unwrap_err().contains("read"));
        let mut bad = vs.clone();
        bad[0].key.taps = COMMIT_K1_MAX + 2;
        assert!(plan(&bad, 1).is_err());
        let mut bad = vs;
        bad[0].key.addr += 2;
        assert!(plan(&bad, 1).unwrap_err().contains("not on a float"));
    }

    /// The table's words: addresses split low then high, then the six counts.
    #[test]
    fn the_words_are_laid_out_as_the_kernel_reads_them() {
        let e = Entry { family: Family::Key, visit: 0, ring: 0x1_2345_6780, src: 0x9_0000_0010, c: 7, k1: 3, pos: 2, n: 5, stride: 40, off: 8, src_floats: 1000 };
        let mut t = CommitTable::default();
        t.push(e).unwrap();
        assert_eq!(t.words().unwrap(), vec![0x2345_6780, 1, 0x10, 9, 7, 3, 2, 5, 40, 8]);
        assert_eq!(t.blocks_per_entry(), 1);
    }
}
