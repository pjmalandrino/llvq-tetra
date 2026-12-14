//! The pull of a model made of many files (Inkling 2 Mini), against a fake
//! Hub on 127.0.0.1. The library pins an index; the index pins every file.
//! A whole set is registered and its local file reads; one wrong digest in
//! the index, a path that leaves the model's directory, and an entry whose
//! pins are not filled each leave no manifest; a second pull fetches nothing
//! again; `rm` removes the files.

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use llvq_runtime::inkling::{speculative_for, DrafterFiles};
use llvq_runtime::library::{Backend, Configs, Entry, Kind, ModelName};
use llvq_runtime::store::{untar, FileIndex, IndexFile, Store};
use sha2::Digest;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use futures_util::StreamExt;

const REVISION: &str = "89abcdef0123456789abcdef0123456789abcdef";

fn digest(b: &[u8]) -> String {
    sha2::Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn bytes(seed: u32, n: usize) -> Vec<u8> {
    (0..n as u32).map(|i| (i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 13) as u8).collect()
}

/// One tar entry header, ustar, written by hand: the reader is checked
/// against the format, not against itself.
fn tar_header(name: &str, size: usize, kind: u8) -> [u8; 512] {
    let mut h = [0u8; 512];
    h[..name.len()].copy_from_slice(name.as_bytes());
    h[100..107].copy_from_slice(b"0000644");
    h[108..115].copy_from_slice(b"0000000");
    h[116..123].copy_from_slice(b"0000000");
    h[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
    h[136..147].copy_from_slice(b"00000000000");
    h[156] = kind;
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    h[148..156].copy_from_slice(b"        ");
    let sum: u32 = h.iter().map(|&b| b as u32).sum();
    h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
    h
}

fn tar(entries: &[(&str, Option<&[u8]>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, body) in entries {
        match body {
            None => out.extend_from_slice(&tar_header(name, 0, b'5')),
            Some(b) => {
                out.extend_from_slice(&tar_header(name, b.len(), b'0'));
                out.extend_from_slice(b);
                out.resize(out.len().div_ceil(512) * 512, 0);
            }
        }
    }
    out.extend_from_slice(&[0u8; 1024]);
    out
}

/// The repository: two layers as archives, the rest as plain files.
fn repo_files() -> Vec<(String, Vec<u8>, Option<String>)> {
    repo_of(2, 3_000, 2_500_000)
}

/// `layers` archives whose first code file holds `codes` bytes, beside a
/// checkpoint of `checkpoint` bytes.
fn repo_of(layers: u32, codes: usize, checkpoint: usize) -> Vec<(String, Vec<u8>, Option<String>)> {
    let mut v = vec![
        ("config.json".to_string(), br#"{"fake": true}"#.to_vec(), None),
        ("model.safetensors".to_string(), bytes(1, checkpoint), None),
        ("tokenizer.json".to_string(), b"{}".to_vec(), None),
        ("tables/embed.q4g64.llvqraw".to_string(), bytes(2, 70_000), None),
        ("tables/unembed.q4g64.llvqraw".to_string(), bytes(3, 70_001), None),
    ];
    for l in 0..layers {
        let (e0, e1) = (bytes(10 + l, codes), bytes(20 + l, 513));
        let t = tar(&[
            (&format!("L{l:02}/"), None),
            (&format!("L{l:02}/VERIFIED"), Some(b"2026-11-21".as_slice())),
            (&format!("L{l:02}/codes/e000.llvqrec"), Some(&e0)),
            (&format!("L{l:02}/codes/e001.llvqrec"), Some(&e1)),
        ]);
        v.push((format!("layers/L{l:02}.tar"), t, Some("layers".to_string())));
    }
    v
}

fn index_of(files: &[(String, Vec<u8>, Option<String>)]) -> FileIndex {
    let local = serde_json::json!({
        "config": "config.json", "checkpoint": "model.safetensors", "layers": "layers",
        "tokenizer": "tokenizer.json", "tables": "tables", "context": 4096
    });
    FileIndex {
        schema: 1,
        family: "inkling2".into(),
        files: files
            .iter()
            .map(|(p, b, u)| IndexFile { path: p.clone(), size: b.len() as u64, sha256: digest(b), unpack: u.clone() })
            .collect(),
        local: local.as_object().unwrap().clone(),
    }
}

struct Hub {
    files: HashMap<String, Vec<u8>>,
    gets: AtomicUsize,
    /// Bodies sent at this many bytes a second per connection, as a CDN
    /// does; 0 sends them at once.
    rate: usize,
    /// Bodies being sent now, and the most at any time.
    sending: AtomicUsize,
    most: AtomicUsize,
}

/// Leaves [`Hub::sending`] when a body ends or its client goes.
struct Sending(Arc<Hub>);

impl Drop for Sending {
    fn drop(&mut self) {
        self.0.sending.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Serves `files` at `/<org>/<repo>/resolve/<rev>/<path>`, honouring
/// `Range: bytes=N-`, at `rate` bytes a second per connection (0: at once),
/// and counts the requests.
fn hub_at(files: HashMap<String, Vec<u8>>, rate: usize) -> (String, Arc<Hub>) {
    async fn file(
        State(h): State<Arc<Hub>>,
        Path((_, _, rev, path)): Path<(String, String, String, String)>,
        hd: HeaderMap,
    ) -> axum::response::Response {
        h.gets.fetch_add(1, Ordering::SeqCst);
        let Some(body) = h.files.get(&path).filter(|_| rev == REVISION) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let (status, body) = match hd.get("range").and_then(|v| v.to_str().ok()).and_then(|r| r.strip_prefix("bytes=")) {
            Some(r) => (StatusCode::PARTIAL_CONTENT, body[r.trim_end_matches('-').parse::<usize>().unwrap()..].to_vec()),
            None => (StatusCode::OK, body.clone()),
        };
        if h.rate == 0 {
            return (status, body).into_response();
        }
        let now = h.sending.fetch_add(1, Ordering::SeqCst) + 1;
        h.most.fetch_max(now, Ordering::SeqCst);
        // 10 ms slices of the body at `rate`.
        let slice = (h.rate / 100).max(1);
        let guard = Sending(h.clone());
        let chunks: Vec<Vec<u8>> = body.chunks(slice).map(<[u8]>::to_vec).collect();
        let stream = futures_util::stream::iter(chunks).then(move |c| {
            let _held = &guard;
            async move {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                Ok::<_, std::convert::Infallible>(c)
            }
        });
        (status, axum::body::Body::from_stream(stream)).into_response()
    }
    let state = Arc::new(Hub { files, gets: AtomicUsize::new(0), rate, sending: AtomicUsize::new(0), most: AtomicUsize::new(0) });
    let s2 = state.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async move {
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            tx.send(l.local_addr().unwrap()).unwrap();
            let app = axum::Router::new().route("/{org}/{repo}/resolve/{rev}/{*path}", axum::routing::get(file)).with_state(s2);
            axum::serve(l, app).await.unwrap();
        });
    });
    (format!("http://{}", rx.recv().unwrap()), state)
}

/// The hub for `index` over the repository's files, and the entry pinning it.
fn setup(index: &FileIndex) -> (String, Arc<Hub>, Entry) {
    setup_at(repo_files(), index, 0)
}

/// [`setup`] over `repo`, served at `rate` bytes a second per connection.
fn setup_at(repo: Vec<(String, Vec<u8>, Option<String>)>, index: &FileIndex, rate: usize) -> (String, Arc<Hub>, Entry) {
    let text = serde_json::to_vec_pretty(index).unwrap();
    let mut files: HashMap<String, Vec<u8>> = repo.into_iter().map(|(p, b, _)| (p, b)).collect();
    files.insert("llvq-files.json".into(), text.clone());
    let (endpoint, h) = hub_at(files, rate);
    let e = Entry {
        name: "inkling2".into(),
        tag: "mini".into(),
        aliases: vec![],
        names: vec![],
        kind: Kind::Files,
        repo: "org/inkling".into(),
        revision: REVISION.into(),
        file: "llvq-files.json".into(),
        size: text.len() as u64,
        sha256: digest(&text),
        download_size: None,
        parameter_size: "26.1B".into(),
        bits_per_param: "2.473".into(),
        configs: Configs { cuda: None, metal: None, cpu: None, cuda_batch: None, cuda_eager: None },
        coming_soon: false,
    };
    (endpoint, h, e)
}

fn store(tag: &str) -> Store {
    let dir = std::env::temp_dir().join(format!("llvq-pullfiles-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    Store::at(dir)
}

#[test]
fn a_file_set_is_pulled_unpacked_and_registered_and_rm_removes_it() {
    let (endpoint, h, e) = setup(&index_of(&repo_files()));
    let s = store("whole");
    let name = ModelName::parse("inkling2:mini").unwrap();
    let m = s.pull(&name, &e, &endpoint, &mut |_| {}).unwrap();
    assert_eq!(m.family, "inkling2");
    assert_eq!(m.sha256, e.sha256);
    let total: u64 = repo_files().iter().map(|(_, b, _)| b.len() as u64).sum();
    assert_eq!(m.size, total);
    let dir = s.model_dir(&e.sha256);
    assert_eq!(std::path::Path::new(&m.file), dir.join("inkling.json"));
    // Every plain file at its digest; every archive unpacked, then gone.
    for (p, b, u) in repo_files() {
        match u {
            None => assert_eq!(std::fs::read(dir.join(&p)).unwrap(), b, "{p}"),
            Some(_) => assert!(!dir.join(&p).exists(), "{p} is kept after unpacking"),
        }
    }
    for l in 0..2u32 {
        let codes = dir.join(format!("layers/L{l:02}/codes"));
        assert_eq!(std::fs::read(codes.join("e000.llvqrec")).unwrap(), bytes(10 + l, 3_000));
        assert_eq!(std::fs::read(codes.join("e001.llvqrec")).unwrap(), bytes(20 + l, 513));
        assert!(dir.join(format!("layers/L{l:02}/VERIFIED")).exists());
    }
    // The engine's local file reads, under the registered name.
    let local = llvq_runtime::inkling::LocalModel::read(std::path::Path::new(&m.file)).unwrap();
    assert_eq!(local.name, "inkling2:mini");
    assert_eq!(local.checkpoint, dir.join("model.safetensors"));
    assert_eq!(local.context, Some(4096));
    assert_eq!(s.get(&name).unwrap(), Some(m));

    // A second pull checks what is there and fetches nothing but the index's
    // check, which reads the blob on disk.
    let before = h.gets.load(Ordering::SeqCst);
    s.pull(&name, &e, &endpoint, &mut |_| {}).unwrap();
    assert_eq!(h.gets.load(Ordering::SeqCst), before, "a whole set is fetched again");

    assert!(s.remove(&name).unwrap());
    assert!(!dir.exists(), "rm leaves the model's files");
    assert!(!s.blob_path(&e.sha256).exists());
    let _ = std::fs::remove_dir_all(s.root());
}

#[test]
fn one_wrong_digest_in_the_index_registers_nothing() {
    let mut idx = index_of(&repo_files());
    let f = idx.files.iter_mut().find(|f| f.path == "model.safetensors").unwrap();
    f.sha256.replace_range(0..1, if f.sha256.starts_with('0') { "1" } else { "0" });
    let (endpoint, _, e) = setup(&idx);
    let s = store("baddigest");
    let name = ModelName::parse("inkling2:mini").unwrap();
    let err = s.pull(&name, &e, &endpoint, &mut |_| {}).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("model.safetensors") && msg.contains("nothing was registered"), "{msg}");
    assert_eq!(s.get(&name).unwrap(), None);
    let dir = s.model_dir(&e.sha256);
    assert!(!dir.join("model.safetensors").exists());
    assert!(!dir.join("model.safetensors-partial").exists());
    assert!(!dir.join("inkling.json").exists());
    let _ = std::fs::remove_dir_all(s.root());
}

#[test]
fn an_index_or_an_archive_that_leaves_the_model_directory_is_refused() {
    for bad in ["../escape", "/abs", "a/../../b", "a//b", "./x", "inkling.json"] {
        let mut idx = index_of(&repo_files());
        idx.files[0].path = bad.into();
        let (endpoint, _, e) = setup(&idx);
        let s = store("badpath");
        let n = ModelName::parse("inkling2:mini").unwrap();
        let err = format!("{:#}", s.pull(&n, &e, &endpoint, &mut |_| {}).unwrap_err());
        assert!(err.contains("not a plain relative path"), "{bad}: {err}");
        assert_eq!(s.get(&n).unwrap(), None);
        let _ = std::fs::remove_dir_all(s.root());
    }
    for part in ["checkpoint", "attention", "native", "int4", "mtp", "mtp_config", "dflash2", "dflash2_config"] {
        for bad in ["../../etc/passwd", "/abs/drafter.safetensors"] {
            let mut idx = index_of(&repo_files());
            idx.local.insert(part.into(), serde_json::json!(bad));
            assert!(idx.check(&setup(&index_of(&repo_files())).2).unwrap_err().contains(part), "{part} {bad}");
        }
    }
    // A set that codes its attention names the directory its records unpack into.
    let mut idx = index_of(&repo_files());
    idx.local.insert("attention".into(), serde_json::json!("attention"));
    assert_eq!(idx.check(&setup(&index_of(&repo_files())).2), Ok(()));
    // A larger size names the directories of its native and int4 layers.
    let mut idx = index_of(&repo_files());
    idx.local.insert("native".into(), serde_json::json!("native"));
    idx.local.insert("int4".into(), serde_json::json!("int4"));
    assert_eq!(idx.check(&setup(&index_of(&repo_files())).2), Ok(()));

    // The archive reader: a name that climbs out, a link, a cut archive.
    let to = std::env::temp_dir().join(format!("llvq-untar-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&to);
    let climb = tar(&[("../x", Some(b"no".as_slice()))]);
    assert!(untar(&mut climb.as_slice(), &to).unwrap_err().to_string().contains("not a plain relative path"));
    let mut link = tar(&[("a", Some(b"x".as_slice()))]);
    link[..512].copy_from_slice(&tar_header("a", 0, b'2'));
    assert!(untar(&mut link.as_slice(), &to).unwrap_err().to_string().contains("entry type"));
    let whole = tar(&[("d/f", Some(&bytes(5, 4000)))]);
    assert!(untar(&mut &whole[..1500], &to).is_err(), "a cut archive unpacks");
    assert_eq!(untar(&mut whole.as_slice(), &to).unwrap(), 1);
    assert_eq!(std::fs::read(to.join("d/f")).unwrap(), bytes(5, 4000));
    let _ = std::fs::remove_dir_all(&to);
}

/// A set that lists the block drafter (`files_index.py --drafter head`) is pulled into a local file that names it:
/// its two files at their digests, `drafter_files()` the head, and the speculative loop on by default on CUDA under
/// the fused stack.
#[test]
fn a_set_with_the_drafter_names_it_in_the_pulled_local_file() {
    let mut repo = repo_files();
    repo.push(("mtp-config.json".to_string(), br#"{"mtp_config": {}}"#.to_vec(), None));
    repo.push(("mtp.safetensors".to_string(), bytes(7, 90_000), None));
    let mut idx = index_of(&repo);
    for (k, v) in [("mtp", "mtp.safetensors"), ("mtp_config", "mtp-config.json"), ("drafter", "head")] {
        idx.local.insert(k.into(), serde_json::json!(v));
    }
    let (endpoint, _, e) = setup_at(repo.clone(), &idx, 0);
    let s = store("drafter");
    let name = ModelName::parse("inkling2:mini").unwrap();
    let m = s.pull(&name, &e, &endpoint, &mut |_| {}).unwrap();
    let dir = s.model_dir(&e.sha256);
    assert_eq!(std::fs::read(dir.join("mtp.safetensors")).unwrap(), bytes(7, 90_000));
    let local = llvq_runtime::inkling::LocalModel::read(std::path::Path::new(&m.file)).unwrap();
    assert_eq!(
        local.drafter_files(),
        Some(DrafterFiles::Head(dir.join("mtp.safetensors"), dir.join("mtp-config.json")))
    );
    assert_eq!(speculative_for(None, Backend::Cuda, true, local.drafter_files().is_some()), Ok((true, None)));
    // The same set without the drafter: the plain loop, named in the log.
    let plain = index_of(&repo_files());
    let (endpoint, _, e) = setup(&plain);
    let s2 = store("nodrafter");
    let m = s2.pull(&name, &e, &endpoint, &mut |_| {}).unwrap();
    let local = llvq_runtime::inkling::LocalModel::read(std::path::Path::new(&m.file)).unwrap();
    assert_eq!(local.drafter_files(), None);
    let (on, line) = speculative_for(None, Backend::Cuda, true, false).unwrap();
    assert!(!on && line.is_some_and(|l| l.contains("\"mtp\"")));
    let _ = std::fs::remove_dir_all(s.root());
    let _ = std::fs::remove_dir_all(s2.root());
}

/// The root index of release 0.1.6 (`tests/fixtures/inkling2-mini-llvq-files-v0.1.6.json`), published at the root
/// of the Hub repository at revision a51a4a90 and pinned by the library: the index of 2026-12-06 (sha256 1e9314db, 8,145,313,108 bytes) with the
/// drafter's two files added, its config `ops/inkling/mtp-config-2026-12-11.json` byte for byte. Pulled, its local
/// file names the head, and the speculative loop is on by default on CUDA under the fused stack.
#[test]
fn the_v0_1_6_root_index_names_the_drafter() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read(root.join("tests/fixtures/inkling2-mini-llvq-files-v0.1.6.json")).unwrap();
    let idx: FileIndex = serde_json::from_slice(&text).unwrap();
    let e = llvq_runtime::library::find(&ModelName::parse("inkling2:mini").unwrap()).unwrap();
    assert_eq!(idx.check(e), Ok(()));
    // The library pins this very file: the index `llvq pull inkling2:mini` fetches since 0.1.6.
    assert_eq!((e.size, e.sha256.clone()), (text.len() as u64, digest(&text)), "the pin is the fixture");
    assert_eq!(e.revision, "a51a4a901fa2c9327517c65d5bb89a1206439ab3");
    assert_eq!(e.download_size, Some(idx.files.iter().map(|f| f.size).sum::<u64>()));
    let drafter = ["mtp-config.json", "mtp.safetensors"];
    let before: u64 = idx.files.iter().filter(|f| !drafter.contains(&f.path.as_str())).map(|f| f.size).sum();
    assert_eq!(before, 8_145_313_108, "every file of the 2026-12-06 index, unchanged");
    let mtp = idx.files.iter().find(|f| f.path == "mtp.safetensors").unwrap();
    assert_eq!((mtp.size, mtp.sha256.as_str()), (635_801_416, "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"));
    let cfg = std::fs::read(root.join("../ops/inkling/mtp-config-2026-12-11.json")).unwrap();
    let c = idx.files.iter().find(|f| f.path == "mtp-config.json").unwrap();
    assert_eq!((c.size, c.sha256.clone()), (cfg.len() as u64, digest(&cfg)));
    // The local file a pull writes from it (store.rs: `local`, then `name` and `family`).
    let dir = std::env::temp_dir().join(format!("llvq-v016-index-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut local = idx.local.clone();
    local.insert("name".into(), serde_json::json!("inkling2:mini"));
    local.insert("family".into(), serde_json::json!("inkling2"));
    let file = dir.join("inkling.json");
    std::fs::write(&file, serde_json::to_vec_pretty(&local).unwrap()).unwrap();
    let l = llvq_runtime::inkling::LocalModel::read(&file).unwrap();
    assert_eq!(l.drafter_files(), Some(DrafterFiles::Head(dir.join("mtp.safetensors"), dir.join("mtp-config.json"))));
    assert_eq!(speculative_for(None, Backend::Cuda, l.fused().unwrap(), true), Ok((true, None)));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Files larger than the piece `untar` copies in (1 MiB), of sizes on and
/// around it, an empty one and directories, unpacked byte for byte: from a
/// file through the store's buffered reader, and from a reader that hands
/// out a few bytes at a time. An archive cut inside a large file is refused
/// (PERF-RT-02).
#[test]
fn large_files_unpack_byte_for_byte() {
    struct Dribble<'a>(&'a [u8], usize);
    impl std::io::Read for Dribble<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.1 = self.1 % 4093 + 1;
            let k = buf.len().min(self.1).min(self.0.len());
            buf[..k].copy_from_slice(&self.0[..k]);
            self.0 = &self.0[k..];
            Ok(k)
        }
    }
    let mib = 1 << 20;
    let files: Vec<(String, Vec<u8>)> = [(mib, 1), (mib - 1, 2), (mib + 1, 3), (3 * mib + 517, 4), (0, 5), (511, 6)]
        .iter()
        .map(|&(n, seed)| (format!("d{}/f{seed}", seed % 2), bytes(seed, n)))
        .collect();
    let mut entries: Vec<(&str, Option<&[u8]>)> = vec![("d0/", None), ("d1/", None)];
    entries.extend(files.iter().map(|(n, b)| (n.as_str(), Some(b.as_slice()))));
    let archive = tar(&entries);
    let base = std::env::temp_dir().join(format!("llvq-untar-large-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let path = base.join("a.tar");
    std::fs::write(&path, &archive).unwrap();
    for (i, how) in ["file", "dribble"].iter().enumerate() {
        let to = base.join(format!("to{i}"));
        let n = match i {
            0 => untar(&mut std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(&path).unwrap()), &to).unwrap(),
            _ => untar(&mut Dribble(&archive, 0), &to).unwrap(),
        };
        assert_eq!(n, files.len(), "{how}");
        for (name, b) in &files {
            assert!(std::fs::read(to.join(name)).unwrap() == *b, "{how}: {name} differs");
        }
    }
    // Cut 1000 bytes into the 3 MiB file's body.
    let header = (0..archive.len()).step_by(512).find(|&p| archive[p..].starts_with(b"d0/f4\0")).unwrap();
    let at = header + 512 + 1000;
    let err = untar(&mut &archive[..at], &base.join("cut")).unwrap_err();
    assert!(format!("{err:#}").contains("the archive is cut"), "{err:#}");
    let _ = std::fs::remove_dir_all(&base);
}

/// An archive made by the system's `tar`, as the layer archives of the card
/// jobs are, unpacks like the hand-made one. Skipped where no `tar` runs.
#[test]
fn an_archive_of_the_system_tar_unpacks() {
    let base = std::env::temp_dir().join(format!("llvq-systar-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let src = base.join("src");
    std::fs::create_dir_all(src.join("L03/codes")).unwrap();
    std::fs::write(src.join("L03/VERIFIED"), "ok").unwrap();
    std::fs::write(src.join("L03/codes/e127.llvqrec"), bytes(7, 9_999)).unwrap();
    let out = base.join("L03.tar");
    let st = std::process::Command::new("tar")
        .env("COPYFILE_DISABLE", "1")
        .args(["--format", "ustar", "-cf"])
        .arg(&out)
        .arg("-C")
        .arg(&src)
        .arg("L03")
        .status();
    if !st.is_ok_and(|s| s.success()) {
        eprintln!("no system tar: skipped");
        return;
    }
    let to = base.join("to");
    let n = untar(&mut std::io::BufReader::new(std::fs::File::open(&out).unwrap()), &to).unwrap();
    assert_eq!(n, 2);
    assert_eq!(std::fs::read(to.join("L03/codes/e127.llvqrec")).unwrap(), bytes(7, 9_999));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn an_unpublished_entry_is_refused_by_name_and_never_fetched() {
    let (endpoint, h, mut e) = setup(&index_of(&repo_files()));
    e.repo = String::new();
    e.revision = String::new();
    e.sha256 = String::new();
    e.size = 0;
    let s = store("unpublished");
    let n = ModelName::parse("inkling2:mini").unwrap();
    let err = format!("{:#}", s.pull(&n, &e, &endpoint, &mut |_| {}).unwrap_err());
    assert!(err.contains("inkling2:mini") && err.contains("not published"), "{err}");
    assert_eq!(h.gets.load(Ordering::SeqCst), 0);
    assert!(!s.root().exists() || s.get(&n).unwrap().is_none());
    // The library's own entry, as compiled in, is refused the same way while
    // its pins are empty.
    let lib = llvq_runtime::library::find(&n).unwrap();
    if lib.repo.is_empty() {
        assert!(s.pull(&n, lib, &endpoint, &mut |_| {}).is_err());
        assert_eq!(h.gets.load(Ordering::SeqCst), 0);
    }
}

/// An entry marked coming soon is refused by name before any request, its
/// pins whole: the fake entry marked, and the library's own larger sizes.
#[test]
fn a_coming_soon_entry_is_refused_by_name_and_never_fetched() {
    let (endpoint, h, mut e) = setup(&index_of(&repo_files()));
    e.coming_soon = true;
    let s = store("coming-soon");
    let n = ModelName::parse("inkling2:mini").unwrap();
    let err = format!("{:#}", s.pull(&n, &e, &endpoint, &mut |_| {}).unwrap_err());
    assert!(err.contains("inkling2:mini is coming soon"), "{err}");
    for name in ["inkling2:mini-m", "inkling2:mini-l", "inkling2:mini-xl", "inkling2:mini-xxl"] {
        let n = ModelName::parse(name).unwrap();
        let lib = llvq_runtime::library::find(&n).unwrap();
        let err = format!("{:#}", s.pull(&n, lib, &endpoint, &mut |_| {}).unwrap_err());
        assert!(err.contains(&format!("{name} is coming soon")), "{err}");
    }
    assert_eq!(h.gets.load(Ordering::SeqCst), 0);
    assert!(!s.root().exists() || s.get(&n).unwrap().is_none());
}

/// The files of a set go `Store::jobs` at a time, each checked as alone:
/// one job never holds two connections, the default holds several, and both
/// register the same files. The set has Inkling 2 Mini's shape, 24 layer
/// archives of one size beside a checkpoint; the two times print with
/// `--nocapture`.
#[test]
fn the_files_of_a_set_download_in_parallel() {
    let name = ModelName::parse("inkling2:mini").unwrap();
    let repo = || repo_of(24, 200_000, 300_000);
    let mut held = Vec::new();
    for jobs in [1, llvq_runtime::store::PULL_JOBS] {
        // 8 MB/s per connection: the 5.4 MB of the set take about 0.7 s alone.
        let (endpoint, h, e) = setup_at(repo(), &index_of(&repo()), 8_000_000);
        let s = store(&format!("jobs{jobs}")).jobs(jobs);
        let t0 = std::time::Instant::now();
        let mut last = 0;
        let m = s
            .pull(&name, &e, &endpoint, &mut |ev| {
                if let llvq_runtime::store::PullEvent::Progress { completed, total, .. } = ev {
                    assert!(completed <= total, "{completed} of {total}");
                    last = completed;
                }
            })
            .unwrap();
        let most = h.most.load(Ordering::SeqCst);
        eprintln!("jobs {jobs}: {:.3} s, {most} connections at most", t0.elapsed().as_secs_f64());
        assert_eq!(last, m.size, "the progress does not end at the total");
        match jobs {
            1 => assert_eq!(most, 1, "one job held two connections"),
            _ => assert!(most > 1, "{jobs} jobs never held two connections"),
        }
        let dir = s.model_dir(&e.sha256);
        let read = |p: &str| std::fs::read(dir.join(p)).unwrap();
        held.push([read("model.safetensors"), read("layers/L00/codes/e000.llvqrec"), read("layers/L23/codes/e001.llvqrec")]);
        let _ = std::fs::remove_dir_all(s.root());
    }
    assert!(held[0] == held[1], "the two pulls registered different files");
}
