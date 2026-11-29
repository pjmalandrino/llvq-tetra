//! A request's messages as ids, and the text streamed back.
//!
//! An HTTP chat is stateless: every request carries the whole history. The
//! engine keeps the cache of the last conversation, so the cost of a turn is
//! its new tokens only if the history renders to the ids the cache holds.
//! Rendering an assistant message from its text does not give those ids: the
//! cache holds the ids the model wrote, with the empty reasoning block of the
//! opening, and a byte-level BPE does not always encode a decoded text back to
//! the same ids. So the engine remembers the segments of the last
//! conversation ([`Segment`]) and [`render`] reuses a segment's ids when the
//! message at that place is the same role and the same text. The first message
//! that differs, and every one after it, is rendered by `chatfmt`.

use llvq_llm::chatfmt::{turn, Marks};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "system" | "developer" => Ok(Role::System),
            "user" => Ok(Role::User),
            "assistant" => Ok(Role::Assistant),
            // The routes never get here with a tool result: a history that holds
            // one takes the tool path (`tools::ToolRole`) before any plain parse.
            "tool" => Err("role \"tool\": a tool result is read on the tool path (llvq_runtime::tools), not as a plain chat message".to_string()),
            o => Err(format!("role {o:?}: the roles are system, user and assistant")),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Msg {
    pub role: Role,
    pub content: String,
}

/// A run of ids in the cache, and the message it renders when there is one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub msg: Option<Msg>,
    /// The text piece it renders, in a conversation with tools
    /// ([`render_pieces`]); `None` everywhere else.
    pub key: Option<String>,
    pub ids: Vec<u32>,
}

/// The ids of `msgs`, one segment a message, reusing `memo` while it agrees.
pub fn render(
    tok: &llvq_llm::tokenizers::Tokenizer,
    marks: &Marks,
    memo: &[Segment],
    msgs: &[Msg],
) -> anyhow::Result<Vec<Segment>> {
    let mut out = Vec::with_capacity(msgs.len());
    let mut agree = true;
    for (i, m) in msgs.iter().enumerate() {
        agree = agree && memo.get(i).is_some_and(|s| s.msg.as_ref() == Some(m));
        let ids = match agree {
            true => memo[i].ids.clone(),
            false => turn(tok, marks, m.role.label(), &m.content)?,
        };
        out.push(Segment { msg: Some(m.clone()), key: None, ids });
    }
    Ok(out)
}

/// The ids of a conversation with tools, one segment a text piece of
/// [`crate::tools::ToolFormat::render`], reusing `memo` while its pieces are
/// the same text. Each piece is encoded alone: its markers are added tokens,
/// which the tokenizer splits out wherever they stand.
pub fn render_pieces(tok: &llvq_llm::tokenizers::Tokenizer, memo: &[Segment], pieces: &[String]) -> anyhow::Result<Vec<Segment>> {
    let mut out = Vec::with_capacity(pieces.len());
    let mut agree = true;
    for (i, p) in pieces.iter().enumerate() {
        agree = agree && memo.get(i).is_some_and(|s| s.key.as_ref() == Some(p));
        let ids = match agree {
            true => memo[i].ids.clone(),
            false => tok.encode(p.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec(),
        };
        out.push(Segment { msg: None, key: Some(p.clone()), ids });
    }
    Ok(out)
}

/// What a growing text may stream now, against the stop strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scan {
    /// No stop string yet: the first `n` bytes are safe to send. The rest
    /// could be the start of a stop string, or a character still arriving.
    Safe(usize),
    /// A stop string starts at this byte: the answer ends there.
    Stop(usize),
}

/// Scan `text` for the first stop string, and otherwise hold back any
/// trailing U+FFFD (a character split across tokens, see `repl::printable`)
/// and, before it, the longest tail that could still grow into a stop
/// string: the split character may be the one that completes it.
pub fn scan(text: &str, stops: &[String]) -> Scan {
    scan_from(text, 0, stops)
}

/// [`scan`] of a text that grew from one already scanned, at a cost that
/// does not grow with the text: no occurrence of a stop string may lie
/// wholly inside `text[..settled]` (true when those bytes were the whole text
/// at a scan that found none). A stop string that appears now ends past
/// `settled`, so it starts at most its length minus one byte before it, and
/// the search starts there. The hold-back looks at the last bytes only, the
/// split characters and the longest proper prefix of a stop string. With
/// `settled` 0 this is the scan of the whole text.
pub fn scan_from(text: &str, settled: usize, stops: &[String]) -> Scan {
    let settled = settled.min(text.len());
    let bytes = text.as_bytes();
    let mut first: Option<usize> = None;
    for s in stops.iter().filter(|s| !s.is_empty()) {
        let at = match text.len() - settled <= NEW_BYTES_BY_END {
            // A few new bytes, a token's: every end among them, the first
            // first. A match of a whole UTF-8 string starts on a character.
            true => {
                let (b, tail) = (s.as_bytes(), s.as_bytes()[s.len() - 1]);
                (settled.max(s.len() - 1) + 1..=text.len()).find(|&e| bytes[e - 1] == tail && bytes[..e].ends_with(b)).map(|e| e - s.len())
            }
            false => {
                let mut from = settled.saturating_sub(s.len() - 1);
                while !text.is_char_boundary(from) {
                    from -= 1;
                }
                text[from..].find(s.as_str()).map(|i| from + i)
            }
        };
        if let Some(at) = at {
            first = Some(first.map_or(at, |f| f.min(at)));
        }
    }
    if let Some(at) = first {
        return Scan::Stop(at);
    }
    let shown = llvq_llm::repl::printable(text);
    let Some(&last) = shown.as_bytes().last() else {
        return Scan::Safe(0);
    };
    let mut safe = shown.len();
    for s in stops.iter().filter(|s| !s.is_empty()) {
        // The longest proper prefix, ending on a character, that the text
        // ends with: its last byte is the text's, which most lengths fail,
        // so the candidates are found by that byte, from the longest.
        let b = s.as_bytes();
        let mut upto = b.len() - 1;
        while let Some(p) = b[..upto].iter().rposition(|&c| c == last) {
            let k = p + 1;
            if s.is_char_boundary(k) && shown.ends_with(&s[..k]) {
                safe = safe.min(shown.len() - k);
                break;
            }
            upto = p;
        }
    }
    Scan::Safe(safe)
}

/// Up to this many new bytes, [`scan_from`] tries each as the end of a stop
/// string; past it, one substring search over the window costs less.
const NEW_BYTES_BY_END: usize = 32;

/// The length of the common prefix of two byte strings.
fn common_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// One stream of text decoded from ids that arrive a few at a time: the
/// answer, or its reasoning.
///
/// [`TextStream::full`] is the text of every id, as `tokenizers` decodes the
/// whole list, but it decodes only the ids since the last whole character:
/// decoding the whole answer at every token cost about 85 ns a token already
/// said, 0.68 ms a token at 7,936 (*measured*, `docs/runtime-audit-2026-11.md`).
///
/// [`TextStream::advance`] is what the engine calls at each step: it sends
/// what [`TextStream::take`] sends of [`scan`] over [`TextStream::full`],
/// byte for byte, without copying or scanning the part of the text that
/// cannot have changed. Building and scanning the whole answer at every
/// token cost 4.3 µs a token at 7,936 with three stop strings (*measured*,
/// the `overhead` example, PERF-RT-01).
#[derive(Default)]
pub struct TextStream {
    pub ids: Vec<u32>,
    /// What was sent so far: it only grows.
    sent: String,
    /// The text of `ids[..read]`, which ends on a whole character.
    done: String,
    /// The ids the next decode starts from, `ids[from..read]`, and their
    /// text decoded alone. A window that starts a few ids back gives a
    /// decoder the context it would have had in the whole list (the space
    /// a word-level decoder puts between two words, for one).
    from: usize,
    read: usize,
    head: String,
    /// The text of every id at the last decode, what `full` returns.
    text: String,
    /// Whether `text` starts with `done`: true after a decode of the window,
    /// false after the fallback to the whole list.
    text_has_done: bool,
    /// `sent[..agree]` is `text[..agree]`.
    agree: usize,
    /// No stop string of `scanned` lies wholly inside `text[..clean]`.
    clean: usize,
    scanned: Option<Vec<String>>,
}

impl TextStream {
    /// What was sent so far.
    pub fn sent(&self) -> &str {
        &self.sent
    }

    /// Decode the ids into `text`, and return how many of its first bytes are
    /// the same as before; the watermarks that speak of `text` are cut there.
    ///
    /// Exact for a byte-level decoder (Qwen3's): the text of a list of byte
    /// strings is the text of its first part followed by the text of the
    /// rest whenever the first part ends on a whole character, and `done`
    /// grows only then, when the new text does not end with U+FFFD. A
    /// decoder whose window text does not start with its context text falls
    /// back to the whole list.
    fn decode(&mut self, tok: &llvq_llm::tokenizers::Tokenizer) -> anyhow::Result<usize> {
        let decode = |ids: &[u32]| tok.decode(ids, false).map_err(|e| anyhow::anyhow!("{e}"));
        let window = decode(&self.ids[self.from..])?;
        let same = match window.strip_prefix(self.head.as_str()) {
            None => {
                let whole = decode(&self.ids)?;
                let same = common_len(self.text.as_bytes(), whole.as_bytes());
                self.text = whole;
                self.text_has_done = false;
                same
            }
            // The text before was `done` and more: only the tail changes.
            Some(tail) if self.text_has_done => {
                self.text.truncate(self.done.len());
                self.text.push_str(tail);
                self.done.len()
            }
            // The text before came from the whole list: it is rebuilt, at a
            // cost the fallback has paid already.
            Some(tail) => {
                let mut text = String::with_capacity(self.done.len() + tail.len());
                text.push_str(&self.done);
                text.push_str(tail);
                let same = common_len(self.text.as_bytes(), text.as_bytes());
                self.text = text;
                self.text_has_done = true;
                same
            }
        };
        if self.text_has_done {
            let tail = &self.text[self.done.len()..];
            if !tail.is_empty() && !tail.ends_with('\u{FFFD}') {
                self.done.push_str(tail);
                self.from = self.read;
                self.read = self.ids.len();
                self.head = decode(&self.ids[self.from..self.read])?;
            }
        }
        self.agree = self.agree.min(same);
        self.clean = self.clean.min(same);
        Ok(same)
    }

    /// The text of every id so far, as `tokenizers` decodes the whole list.
    pub fn full(&mut self, tok: &llvq_llm::tokenizers::Tokenizer) -> anyhow::Result<String> {
        self.decode(tok)?;
        Ok(self.text.clone())
    }

    /// One step of the engine: decode the new ids, scan for `stops` and send
    /// what is safe, with where a stop string starts when one does. The
    /// same bytes as [`scan`] of [`TextStream::full`] then
    /// [`TextStream::take`] up to its answer. With no stop string, the text
    /// up to its trailing U+FFFD: the reasoning's step.
    pub fn advance(&mut self, tok: &llvq_llm::tokenizers::Tokenizer, stops: &[String]) -> anyhow::Result<(String, Option<usize>)> {
        self.decode(tok)?;
        if self.scanned.as_deref() != Some(stops) {
            self.scanned = Some(stops.to_vec());
            self.clean = 0;
        }
        let (upto, stop) = match scan_from(&self.text, self.clean, stops) {
            Scan::Safe(n) => {
                self.clean = self.text.len();
                (n, None)
            }
            Scan::Stop(n) => (n, Some(n)),
        };
        Ok((self.send_upto(upto), stop))
    }

    /// Decode the new ids and send the rest of the text: the held tail, at
    /// the answer's end. The same bytes as [`TextStream::take`] of the whole
    /// of [`TextStream::full`].
    pub fn flush(&mut self, tok: &llvq_llm::tokenizers::Tokenizer) -> anyhow::Result<String> {
        self.decode(tok)?;
        Ok(self.send_upto(self.text.len()))
    }

    /// [`TextStream::take`] of `text`, comparing only the bytes of `sent`
    /// not known to be the text's.
    fn send_upto(&mut self, upto: usize) -> String {
        let text = &self.text;
        let mut upto = upto.min(text.len());
        while !text.is_char_boundary(upto) {
            upto -= 1;
        }
        if upto <= self.sent.len() {
            return String::new();
        }
        let k = self.agree;
        let rest = &self.sent.as_bytes()[k..];
        let matched = common_len(rest, &text.as_bytes()[k..]);
        self.agree = k + matched;
        if matched < rest.len() {
            return String::new();
        }
        let fresh = text[self.sent.len()..upto].to_string();
        self.sent.push_str(&fresh);
        self.agree = self.sent.len();
        fresh
    }

    /// The part of `full[..upto]` not yet sent, and mark it sent. Nothing
    /// when the decoded text no longer starts with what was sent: the stream
    /// never rewinds, it waits.
    pub fn take(&mut self, full: &str, upto: usize) -> String {
        let mut upto = upto.min(full.len());
        while !full.is_char_boundary(upto) {
            upto -= 1;
        }
        if upto <= self.sent.len() || !full.starts_with(self.sent.as_str()) {
            return String::new();
        }
        let fresh = full[self.sent.len()..upto].to_string();
        self.sent.push_str(&fresh);
        fresh
    }
}

/// The text path as it was before PERF-RT-01, kept as the reference the
/// incremental one is held to, byte for byte: the whole text decoded, then
/// scanned and compared from its first byte at every step.
#[cfg(test)]
pub(crate) mod reference {
    /// The scan as it shipped.
    pub fn scan(text: &str, stops: &[String]) -> super::Scan {
        if let Some(at) = stops.iter().filter(|s| !s.is_empty()).filter_map(|s| text.find(s.as_str())).min() {
            return super::Scan::Stop(at);
        }
        let shown = llvq_llm::repl::printable(text);
        let mut safe = shown.len();
        for s in stops.iter().filter(|s| !s.is_empty()) {
            for (k, _) in s.char_indices().skip(1) {
                if shown.ends_with(&s[..k]) {
                    safe = safe.min(shown.len() - k);
                }
            }
        }
        super::Scan::Safe(safe)
    }

    /// `TextStream` as it shipped: `full` builds the whole text, `take`
    /// compares what was sent from its first byte.
    #[derive(Default)]
    pub struct OldStream {
        pub ids: Vec<u32>,
        pub sent: String,
        done: String,
        from: usize,
        read: usize,
        head: String,
    }

    impl OldStream {
        pub fn full(&mut self, tok: &llvq_llm::tokenizers::Tokenizer) -> String {
            let decode = |ids: &[u32]| tok.decode(ids, false).unwrap();
            let window = decode(&self.ids[self.from..]);
            let Some(tail) = window.strip_prefix(self.head.as_str()) else {
                return decode(&self.ids);
            };
            let mut full = String::with_capacity(self.done.len() + tail.len());
            full.push_str(&self.done);
            full.push_str(tail);
            if !tail.is_empty() && !tail.ends_with('\u{FFFD}') {
                self.done.push_str(tail);
                self.from = self.read;
                self.read = self.ids.len();
                self.head = decode(&self.ids[self.from..self.read]);
            }
            full
        }

        pub fn take(&mut self, full: &str, upto: usize) -> String {
            let mut upto = upto.min(full.len());
            while !full.is_char_boundary(upto) {
                upto -= 1;
            }
            if upto <= self.sent.len() || !full.starts_with(self.sent.as_str()) {
                return String::new();
            }
            let fresh = full[self.sent.len()..upto].to_string();
            self.sent.push_str(&fresh);
            fresh
        }

        /// The engine's step on the answer as it shipped.
        pub fn step(&mut self, tok: &llvq_llm::tokenizers::Tokenizer, stops: &[String]) -> (String, Option<usize>) {
            let full = self.full(tok);
            let (upto, stop) = match scan(&full, stops) {
                super::Scan::Safe(n) => (n, None),
                super::Scan::Stop(n) => (n, Some(n)),
            };
            (self.take(&full, upto), stop)
        }

        /// The engine's tail as it shipped.
        pub fn flush(&mut self, tok: &llvq_llm::tokenizers::Tokenizer) -> String {
            let full = self.full(tok);
            self.take(&full, full.len())
        }
    }

    /// GPT-2's byte-level alphabet: one token a byte, so that a character
    /// of two to four bytes is split across ids, as Qwen3's BPE splits rare
    /// characters, and an invalid byte decodes to U+FFFD. With `rewrite`,
    /// the decoded text then has every "ab" replaced by "Z": a decoder whose
    /// text of a longer list does not start with the text of a shorter one,
    /// which sends the stream to its fallback and takes back sent bytes.
    pub fn byte_tokenizer(rewrite: bool) -> llvq_llm::tokenizers::Tokenizer {
        let chars: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut vocab = serde_json::Map::new();
        let mut extra = 0;
        for b in 0..=255u32 {
            let c = match chars.contains(&b) {
                true => b,
                false => {
                    extra += 1;
                    255 + extra
                }
            };
            vocab.insert(char::from_u32(c).unwrap().to_string(), b.into());
        }
        let byte_level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        let decoder = match rewrite {
            false => byte_level,
            true => serde_json::json!({"type": "Sequence", "decoders": [
                byte_level, {"type": "Fuse"}, {"type": "Replace", "pattern": {"String": "ab"}, "content": "Z"}]}),
        };
        let j = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null,
            "decoder": decoder,
            "model": {"type": "BPE", "vocab": vocab, "merges": [], "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
                      "byte_fallback": false, "ignore_merges": false}
        });
        llvq_llm::tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&j).unwrap()).unwrap()
    }

    /// A small deterministic generator, so a failure names its seed.
    pub struct Rng(pub u64);

    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        pub fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Pieces of text that make stop strings meet: letters that overlap
    /// ("ab", "aba"), whole and split characters of two to four bytes, the
    /// replacement character written out, a lone continuation byte, and the
    /// bytes of the think markers.
    const PIECES: [&[u8]; 14] = [
        b"a",
        b"b",
        b"ab",
        b"E",
        b"N",
        b"D",
        b" ",
        b"\n",
        "\u{e9}".as_bytes(),
        "\u{20ac}".as_bytes(),
        "\u{1F600}".as_bytes(),
        "\u{FFFD}".as_bytes(),
        &[0x80],
        b"z",
    ];

    /// One to `most` random pieces, as one id a byte.
    pub fn ids(rng: &mut Rng, most: usize) -> Vec<u32> {
        let n = 1 + rng.below(most);
        (0..n).flat_map(|_| PIECES[rng.below(PIECES.len())].iter().map(|&b| u32::from(b))).collect()
    }

    /// A random stop list: some empty, some cut from a text the pieces
    /// make, prefixes of one another, overlapping, inside characters, and
    /// the longest a request may send.
    pub fn stops(rng: &mut Rng) -> Vec<String> {
        let fixed = [
            "ab", "aba", "abab", "ba", "a", "END", "EN", "\n\n", "\u{e9}", "\u{e9}a", "b\u{20ac}", "\u{1F600}\u{1F600}", "\u{FFFD}", "a\u{FFFD}",
            "z", "Z", "Zb",
        ];
        let n = rng.below(5);
        let mut out = Vec::new();
        for _ in 0..n {
            out.push(match rng.below(4) {
                0 => fixed[rng.below(fixed.len())].to_string(),
                1 => String::new(),
                2 => "z".repeat(1 + rng.below(255)),
                _ => {
                    let bytes: Vec<u8> = ids(rng, 6).into_iter().map(|b| b as u8).collect();
                    String::from_utf8_lossy(&bytes).into_owned()
                }
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::reference::{self, OldStream, Rng};
    use super::*;

    /// The stream as the engine runs it now against the stream as it
    /// shipped, on the same ids in steps of one to four ids: the same bytes
    /// sent at every step, the same stop at the same byte, the same tail.
    /// Both decoders: the byte-level one, and one that rewrites what it
    /// decoded, which goes through the fallback and holds sent bytes that the
    /// text no longer starts with.
    #[test]
    fn the_stream_sends_what_the_whole_text_path_sends() {
        for rewrite in [false, true] {
            let tok = reference::byte_tokenizer(rewrite);
            let mut fallbacks = 0;
            let mut stopped = 0;
            for seed in 0..1500u64 {
                let mut rng = Rng(seed * 7919 + u64::from(rewrite));
                let ids = reference::ids(&mut rng, 120);
                let stops = reference::stops(&mut rng);
                let (mut new, mut old) = (TextStream::default(), OldStream::default());
                let mut at = 0;
                let mut stop = None;
                while at < ids.len() && stop.is_none() {
                    let n = (1 + rng.below(4)).min(ids.len() - at);
                    new.ids.extend_from_slice(&ids[at..at + n]);
                    old.ids.extend_from_slice(&ids[at..at + n]);
                    at += n;
                    let got = new.advance(&tok, &stops).unwrap();
                    let want = old.step(&tok, &stops);
                    assert_eq!(got, want, "seed {seed}, rewrite {rewrite}, stops {stops:?}, ids {:?}", &ids[..at]);
                    assert_eq!(new.sent(), old.sent, "seed {seed}");
                    fallbacks += usize::from(!new.text_has_done);
                    stop = got.1;
                }
                stopped += usize::from(stop.is_some());
                if stop.is_none() {
                    assert_eq!(new.flush(&tok).unwrap(), old.flush(&tok), "the tail, seed {seed}, rewrite {rewrite}");
                }
                assert_eq!(new.sent(), old.sent, "seed {seed}");
            }
            assert!(stopped > 300, "only {stopped} streams met a stop string: the test does not test the stop");
            match rewrite {
                false => assert_eq!(fallbacks, 0, "the byte-level decoder fell back to the whole list"),
                true => assert!(fallbacks > 1000, "only {fallbacks} fallbacks: the rewriting decoder does not test them"),
            }
        }
    }

    /// The reasoning's step (no stop string) and the stream's other calls
    /// mixed in: `full`, and `take` of a text of the caller's, as the tests
    /// of the server call them, between two steps; and a stop list that
    /// changes between steps, which no caller does, but which must not find
    /// the text already scanned for the old one.
    #[test]
    fn the_stream_stays_exact_when_full_and_take_are_called_between_steps() {
        let tok = reference::byte_tokenizer(false);
        for seed in 0..1000u64 {
            let mut rng = Rng(seed ^ 0xA5A5);
            let ids = reference::ids(&mut rng, 80);
            let lists = [Vec::new(), reference::stops(&mut rng), reference::stops(&mut rng)];
            let mut stops = &lists[(seed % 2) as usize];
            let (mut new, mut old) = (TextStream::default(), OldStream::default());
            for (i, &id) in ids.iter().enumerate() {
                new.ids.push(id);
                old.ids.push(id);
                if rng.below(4) == 0 {
                    let (a, b) = (new.full(&tok).unwrap(), old.full(&tok));
                    assert_eq!(a, b, "seed {seed}");
                    let upto = rng.below(a.len() + 1);
                    assert_eq!(new.take(&a, upto), old.take(&b, upto), "seed {seed}");
                }
                if seed % 4 == 3 && rng.below(6) == 0 {
                    stops = &lists[rng.below(3)];
                }
                let got = new.advance(&tok, stops).unwrap();
                assert_eq!(got, old.step(&tok, stops), "seed {seed} at id {i}");
                if got.1.is_some() {
                    break;
                }
            }
            assert_eq!(new.sent(), old.sent, "seed {seed}");
        }
    }

    /// `scan_from` of a text grown piece by piece against the whole scan as it
    /// shipped, with the longest stop lists a request may send among others.
    #[test]
    fn scan_from_agrees_with_the_whole_scan() {
        let mut rng = Rng(0x5CA9);
        let most: Vec<String> = (0..16).map(|i| format!("{}{i:02}", "z".repeat(254))).collect();
        let near: Vec<String> = (0..16).map(|i| "z".repeat(240 + i)).collect();
        for case in 0..3000 {
            let stops = match case % 5 {
                0 => most.clone(),
                1 => near.clone(),
                _ => reference::stops(&mut rng),
            };
            let mut text = String::new();
            let mut clean = 0;
            for _ in 0..1 + rng.below(30) {
                let bytes: Vec<u8> = reference::ids(&mut rng, 40).into_iter().map(|b| b as u8).collect();
                text.push_str(&String::from_utf8_lossy(&bytes));
                if rng.below(3) == 0 {
                    text.push_str(&"z".repeat(rng.below(300)));
                }
                let want = reference::scan(&text, &stops);
                assert_eq!(scan_from(&text, clean, &stops), want, "case {case}, stops {stops:?}, text {text:?}");
                assert_eq!(scan(&text, &stops), want, "case {case}");
                match want {
                    Scan::Safe(_) => clean = text.len(),
                    Scan::Stop(_) => break,
                }
            }
        }
    }

    #[test]
    fn a_stop_string_cuts_at_its_first_occurrence() {
        let stops = vec!["END".to_string(), "\n\n".to_string()];
        assert_eq!(scan("hello END there", &stops), Scan::Stop(6));
        assert_eq!(scan("a\n\nb END", &stops), Scan::Stop(1));
        assert_eq!(scan("plain", &stops), Scan::Safe(5));
    }

    #[test]
    fn a_tail_that_could_become_a_stop_string_is_held() {
        let stops = vec!["END".to_string()];
        assert_eq!(scan("hello E", &stops), Scan::Safe(6));
        assert_eq!(scan("hello EN", &stops), Scan::Safe(6));
        assert_eq!(scan("hello ENx", &stops), Scan::Safe(9));
        // The replacement character of a split character is held too.
        assert_eq!(scan("ab\u{FFFD}", &[]), Scan::Safe(2));
        // Empty stop strings stop nothing.
        assert_eq!(scan("abc", &[String::new()]), Scan::Safe(3));
    }

    #[test]
    fn a_multibyte_stop_string_is_held_on_character_boundaries() {
        let stops = vec!["é!".to_string()];
        assert_eq!(scan("caf\u{e9}", &stops), Scan::Safe(3));
        assert_eq!(scan("caf\u{e9}!", &stops), Scan::Stop(3));
    }

    /// The first character of a stop string, then the next one split across
    /// two tokens: the text ends with that character and a U+FFFD, and the
    /// character is held until the split one arrives. It was sent, and the
    /// stop found one token later could no longer take it back.
    #[test]
    fn a_stop_prefix_before_a_split_character_is_held() {
        let stops = vec!["x\u{e9}".to_string()];
        let tok = byte_tokenizer();
        // "ab x", then the first of the two bytes of "\u{e9}" (0xC3 0xA9).
        let mut ids: Vec<u32> = "ab x".bytes().map(u32::from).collect();
        ids.push(0xC3);
        let text = tok.decode(&ids, false).unwrap();
        assert_eq!(text, "ab x\u{FFFD}", "the test tokenizer decodes a split character to U+FFFD");
        assert_eq!(scan(&text, &stops), Scan::Safe(3));
        ids.push(0xA9);
        assert_eq!(scan(&tok.decode(&ids, false).unwrap(), &stops), Scan::Stop(3));
        // A split character after text that starts no stop string holds
        // itself only.
        assert_eq!(scan("ab y\u{FFFD}", &stops), Scan::Safe(4));
    }

    #[test]
    fn the_stream_sends_each_byte_once_and_never_rewinds() {
        let mut s = TextStream::default();
        assert_eq!(s.take("Hel", 3), "Hel");
        assert_eq!(s.take("Hello", 5), "lo");
        assert_eq!(s.take("Hello", 5), "");
        // A decode that changed what was sent waits instead of rewinding.
        assert_eq!(s.take("Help!", 5), "");
        assert_eq!(s.take("Hello!", 6), "!");
        assert_eq!(s.sent, "Hello!");
        // Never inside a character.
        let mut s = TextStream::default();
        assert_eq!(s.take("a\u{e9}", 2), "a");
        assert_eq!(s.take("a\u{e9}", 3), "\u{e9}");
    }

    fn byte_tokenizer() -> llvq_llm::tokenizers::Tokenizer {
        reference::byte_tokenizer(false)
    }

    #[test]
    fn the_stream_decodes_as_the_whole_list_at_every_id() {
        let tok = byte_tokenizer();
        assert_eq!(tok.decode(&[0xC3, 0xA9], false).unwrap(), "\u{e9}", "the test tokenizer is byte-level");
        let mut texts: Vec<Vec<u32>> = vec![
            "caf\u{e9} \u{1F600} \u{4E2D}\u{6587} plain".bytes().map(u32::from).collect(),
            // A lone continuation byte, a truncated character, then text.
            vec![0x61, 0x80, 0x62, 0xE2, 0x82, 0x63, 0xF0, 0x9F, 0x98, 0x80],
            // The replacement character itself, written by the model.
            "a\u{FFFD}b\u{FFFD}".bytes().map(u32::from).collect(),
        ];
        let mut state = 0x5EEDu64;
        for _ in 0..40 {
            let n = 1 + (state % 60) as usize;
            texts.push(
                (0..n)
                    .map(|_| {
                        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                        // Mostly ASCII, with lead and continuation bytes.
                        match state >> 61 {
                            0 => 0xC0 | ((state >> 32) as u32 % 0x30),
                            1 => 0x80 | ((state >> 32) as u32 % 0x40),
                            _ => 0x20 + ((state >> 32) as u32 % 0x5F),
                        }
                    })
                    .collect(),
            );
        }
        for ids in texts {
            for step in [1usize, 3] {
                let mut s = TextStream::default();
                for part in ids.chunks(step) {
                    s.ids.extend_from_slice(part);
                    assert_eq!(s.full(&tok).unwrap(), tok.decode(&s.ids, false).unwrap(), "ids {:?}", s.ids);
                    // And it stays incremental: the fallback to the whole list
                    // would give the same text at a cost that grows with it.
                    assert!(s.ids.len() - s.from <= 16, "a window of {} ids at {:?}", s.ids.len() - s.from, s.ids);
                }
            }
        }
    }

    #[test]
    fn roles_refuse_tools_by_name() {
        assert_eq!(Role::parse("user"), Ok(Role::User));
        assert!(Role::parse("tool").unwrap_err().contains("tool"));
        assert!(Role::parse("bot").is_err());
    }
}
