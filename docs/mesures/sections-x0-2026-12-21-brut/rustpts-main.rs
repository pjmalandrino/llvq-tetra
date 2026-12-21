use llvq_search::tetra::Tetra;
fn main() {
    let t = Tetra::new();
    let mut s: u64 = 0x9E3779B97F4A7C15;
    for _ in 0..20000 {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        let word = s & ((1u64 << 47) - 1);
        let y = t.decode(word);
        println!("{}", y.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
    }
}
