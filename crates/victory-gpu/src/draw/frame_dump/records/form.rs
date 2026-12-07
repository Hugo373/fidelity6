//! The material records' pure parts (`super`): the switches' values, the
//! record's layout as offsets, what a texture a record names comes to, a
//! cheap hash, and the lines of `records-<tag>.jsonl`. Nothing here touches
//! the host, so all of it is tested.

use std::fmt::Write as _;

use crate::descriptor::host::slot_audit::Kind;

/// Bytes of one material record (its offset, BASE, is the per-draw
/// constant word `s1+56+0x1c`, into the raw buffer view `s0+160`).
pub(crate) const RECORD: usize = 3840;
/// Layers a record describes (k = 0 to 7), and the bytes from one layer's
/// entry of an array to the next.
pub(crate) const LAYERS: u32 = 8;
pub(crate) const STEP: u32 = 16;
/// Record words that name textures by heap index: +0 (the selector, the
/// texture that picks k), +4, +8, +12.
pub(crate) const HEAD: [u32; 4] = [0, 4, 8, 12];
/// Per layer k: words that name textures, at these offsets + 16k.
pub(crate) const LAYER_TEXTURES: [u32; 6] = [1936, 1940, 2064, 2068, 2072, 2076];
/// Per layer k: two colour vectors (three floats each), at these offsets +
/// 16k.
pub(crate) const LAYER_COLOURS: [u32; 2] = [528, 656];
/// The flags word that, against a word of `s1+8`, says whether k comes from
/// the selector or from a mesh attribute.
pub(crate) const FLAGS: u32 = 3600;
/// The sampler words, first and last.
pub(crate) const SAMPLERS: (u32, u32) = (2192, 2304);
/// A level a detiling left as zeros in the staging buffer (not the
/// title's): never a hash ([`quick`] sets the lowest bit).
pub(crate) const ZEROED: u64 = 0;

/// What a word that names a texture is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// Word +0: the selector.
    Selector,
    /// Words +4, +8, +12.
    Head,
    /// A word of layer k.
    Layer(u8),
    /// A word of decal entry n (0: entry J, 1: entry J + 1), at its byte in
    /// the entry: not a record word ([`decode_decals`]).
    Decal(u8),
}

impl Role {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Role::Selector => "selector",
            Role::Head => "record word",
            Role::Layer(_) => "layer",
            Role::Decal(_) => "decal",
        }
    }

    pub(crate) fn layer(self) -> Option<u8> {
        match self {
            Role::Layer(k) => Some(k),
            _ => None,
        }
    }

    pub(crate) fn decal(self) -> Option<u8> {
        match self {
            Role::Decal(n) => Some(n),
            _ => None,
        }
    }
}

/// The words that name textures, with their role: the four head words,
/// then the six words of each layer, layer by layer (offsets into the
/// record); then the decal words, +0/+4/+8 of entry J and of entry J + 1
/// (offsets into the entry, read through the decal chain: [`chain`]).
pub(crate) fn texture_words() -> Vec<(u32, Role)> {
    let mut out: Vec<(u32, Role)> =
        HEAD.iter().map(|&at| (at, if at == 0 { Role::Selector } else { Role::Head })).collect();
    for k in 0..LAYERS {
        out.extend(LAYER_TEXTURES.iter().map(|&at| (at + STEP * k, Role::Layer(k as u8))));
    }
    for n in 0..DECALS as u8 {
        out.extend(DECAL_TEXTURES.iter().map(|&at| (at, Role::Decal(n))));
    }
    out
}

// ---------------------------------------------------------------------
// The decal chain .
//
// The clothing pixel shader (`94d281151ca58b4f`) blends two decal layers
// over the albedo. Their textures are named by a chain of table reads, not
// by the record. Every offset below is in bytes into a buffer view: the
// translated shader reads these views as raw buffers (`RawBufferLoad`),
// whose index is a byte offset, and a load past the view's end reads 0.
// A table entry `sR+D` is dword D of the table of root parameter R: its
// heap slot is (the table's user-data value + 4D) / 32.

/// Bytes of one decal entry (table entry `s0+192`), and the entries a draw
/// reads: J and J + 1.
pub(crate) const DECAL_BYTES: usize = 100;
pub(crate) const DECALS: usize = 2;
/// An entry's words that name textures (+0 texture A, +4 texture B, +8
/// texture C), its flags word and its layer byte (255: every layer).
pub(crate) const DECAL_TEXTURES: [u32; 3] = [0, 4, 8];
pub(crate) const DECAL_FLAGS: u32 = 80;
pub(crate) const DECAL_LAYER: u32 = 96;
/// Flags: word +0 holds a packed colour, not texture A; word +4 holds
/// packed values, not texture B.
pub(crate) const DECAL_COLOUR: u32 = 0x10_0000;
pub(crate) const DECAL_PACKED: u32 = 0x20_0000;
/// The bits of a texture word the shader keeps: it computes the
/// descriptor's byte address as 32 times the word in 32 bits, and the
/// translator divides it by 32 again.
pub(crate) const INDEX_BITS: u32 = 0x07ff_ffff;
/// The bytes the chain reads `inst` (in `s1+8`) and `x` (in `s1+0`) at.
pub(crate) const INST_AT: u32 = 20;
pub(crate) const X_AT: u32 = 72;

/// A table the chain reads, in the order it reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Table {
    /// `s1+8`: `inst` at byte 20.
    Inst,
    /// `s0+712`: 48 bytes per instance; `e` in the low 16 bits at byte 4.
    Instances,
    /// `s1+0`: `x` at byte 72.
    X,
    /// `s0+656`: J (signed) at `(e << 8) + (x << 2)`.
    Map,
    /// `s0+192`: the decal entries, 100 bytes each.
    Entries,
}

/// The chain's tables, in [`Table`]'s order.
pub(crate) const TABLES: [Table; 5] = [Table::Inst, Table::Instances, Table::X, Table::Map, Table::Entries];

impl Table {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Table::Inst => "s1+8",
            Table::Instances => "s0+712",
            Table::X => "s1+0",
            Table::Map => "s0+656",
            Table::Entries => "s0+192",
        }
    }

    /// Its root parameter and dwords into the table.
    pub(crate) fn entry(self) -> (u8, u32) {
        match self {
            Table::Inst => (1, 8),
            Table::Instances => (0, 712),
            Table::X => (1, 0),
            Table::Map => (0, 656),
            Table::Entries => (0, 192),
        }
    }

    pub(crate) fn not_read(self) -> &'static str {
        match self {
            Table::Inst => "s1+8 not read",
            Table::Instances => "s0+712 not read",
            Table::X => "s1+0 not read",
            Table::Map => "s0+656 not read",
            Table::Entries => "s0+192 not read",
        }
    }
}

/// The byte of `s0+712` that holds instance `inst`'s word with `e`.
/// Pure, for testing.
pub(crate) fn e_at(inst: u32) -> u32 {
    inst.wrapping_mul(48) | 4
}

/// The byte of `s0+656` that holds J for `e` (16 bits) and `x`. Pure, for
/// testing.
pub(crate) fn j_at(e: u32, x: u32) -> u32 {
    (e << 8).wrapping_add(x << 2)
}

/// The byte of `s0+192` where entry J + `n` begins (32-bit arithmetic, as
/// the shader's). Pure, for testing.
pub(crate) fn entry_at(j: i32, n: u32) -> u32 {
    (j as u32).wrapping_add(n).wrapping_mul(DECAL_BYTES as u32)
}

/// Of `n` bytes at byte `at` of a view of `len` bytes, those the shader's
/// raw loads reach: the whole dwords inside the view (a load past the end
/// reads 0). Pure, for testing.
pub(crate) fn in_view(len: u64, at: u32, n: usize) -> usize {
    (len.saturating_sub(u64::from(at)).min(n as u64) as usize) & !3
}

/// The chain as one side read it (title memory, the host copies, the card).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Chain {
    pub(crate) inst: u32,
    /// The whole word of `s0+712` (`e` is its low 16 bits).
    pub(crate) e_word: u32,
    pub(crate) x: u32,
    /// -1 (any negative): no decal.
    pub(crate) j: i32,
    /// Entries J and J + 1; none when J < 0 (the shader reads none).
    pub(crate) entries: Option<[u8; DECALS * DECAL_BYTES]>,
}

impl Chain {
    pub(crate) fn e(&self) -> u32 {
        self.e_word & 0xffff
    }

    /// Entry J + `n`'s bytes.
    pub(crate) fn entry(&self, n: usize) -> Option<&[u8]> {
        self.entries.as_ref().and_then(|e| e.get(n * DECAL_BYTES..(n + 1) * DECAL_BYTES))
    }

    /// The four values read, as one tuple (`e` as its whole word).
    #[cfg(test)]
    pub(crate) fn values(&self) -> (u32, u32, u32, i32) {
        (self.inst, self.e_word, self.x, self.j)
    }
}

/// The chain read through `read(table, byte, out)`, which fills `out` from
/// the table's view at that byte (zeros past the view's end, as the
/// shader's loads) and says whether it could; the table it could not read,
/// if one. Pure, for testing.
pub(crate) fn chain(mut read: impl FnMut(Table, u32, &mut [u8]) -> bool) -> Result<Chain, Table> {
    let mut dword = |t: Table, at: u32| {
        let mut b = [0u8; 4];
        read(t, at, &mut b).then(|| u32::from_le_bytes(b)).ok_or(t)
    };
    let inst = dword(Table::Inst, INST_AT)?;
    let e_word = dword(Table::Instances, e_at(inst))?;
    let x = dword(Table::X, X_AT)?;
    let j = dword(Table::Map, j_at(e_word & 0xffff, x))? as i32;
    let mut c = Chain { inst, e_word, x, j, entries: None };
    if j >= 0 {
        let mut b = [0u8; DECALS * DECAL_BYTES];
        for (n, part) in b.chunks_exact_mut(DECAL_BYTES).enumerate() {
            if !read(Table::Entries, entry_at(j, n as u32), part) {
                return Err(Table::Entries);
            }
        }
        c.entries = Some(b);
    }
    Ok(c)
}

/// What a decal word is to the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    /// A texture's heap index.
    Texture,
    /// Word +0 with flags 0x100000: a packed colour.
    Colour,
    /// Word +4 with flags 0x200000: packed values.
    Packed,
    /// The entry is off: its words +0 and +8 are both 0.
    Off,
    /// J < 0: no entry is read.
    NoEntry,
}

impl Use {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Use::Texture => "texture",
            Use::Colour => "colour (flags 0x100000)",
            Use::Packed => "packed (flags 0x200000)",
            Use::Off => "entry off (+0 and +8 are 0)",
            Use::NoEntry => "no entry (J < 0)",
        }
    }
}

/// A decal word of a chain: its entry and byte, the word, what the shader
/// makes of it, and the heap index it takes (0: it takes none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecalWord {
    pub(crate) n: u8,
    pub(crate) at: u32,
    pub(crate) word: u32,
    pub(crate) used: Use,
    pub(crate) index: u32,
}

impl DecalWord {
    pub(crate) fn named(&self) -> Named {
        Named { at: self.at, role: Role::Decal(self.n), index: self.index }
    }
}

/// The six decal words of chain `c` (+0/+4/+8 of entry J, then of entry
/// J + 1). Pure, for testing.
pub(crate) fn decal_words(c: &Chain) -> [DecalWord; DECALS * 3] {
    std::array::from_fn(|i| {
        let (n, at) = ((i / 3) as u8, DECAL_TEXTURES[i % 3]);
        let Some(entry) = c.entry(usize::from(n)) else {
            return DecalWord { n, at, word: 0, used: Use::NoEntry, index: 0 };
        };
        let w = |at: u32| word(entry, at).unwrap_or(0);
        let (word, flags) = (w(at), w(DECAL_FLAGS));
        let used = if w(0) | w(8) == 0 {
            Use::Off
        } else if at == 0 && flags & DECAL_COLOUR != 0 {
            Use::Colour
        } else if at == 4 && flags & DECAL_PACKED != 0 {
            Use::Packed
        } else {
            Use::Texture
        };
        DecalWord { n, at, word, used, index: if used == Use::Texture { word & INDEX_BITS } else { 0 } }
    })
}

/// The decal words of chain `c` as texture words ([`Role::Decal`]; index 0
/// where the shader takes none).
pub(crate) fn decode_decals(c: &Chain) -> Vec<Named> {
    decal_words(c).iter().map(DecalWord::named).collect()
}

/// A decal entry's flags word and layer byte.
pub(crate) fn decal_flags(entry: &[u8]) -> (u32, u32) {
    (word(entry, DECAL_FLAGS).unwrap_or(0), word(entry, DECAL_LAYER).unwrap_or(0) & 0xff)
}

/// The little-endian word at byte `at` of `bytes`.
pub(crate) fn word(bytes: &[u8], at: u32) -> Option<u32> {
    let at = at as usize;
    bytes.get(at..at + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
}

/// A record word that names a texture, decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Named {
    pub(crate) at: u32,
    pub(crate) role: Role,
    /// The title heap index it holds.
    pub(crate) index: u32,
}

/// The record's texture words of record `bytes` ([`texture_words`], not
/// the decal words); those past its end left out.
pub(crate) fn decode(bytes: &[u8]) -> Vec<Named> {
    texture_words()
        .into_iter()
        .filter(|(_, role)| role.decal().is_none())
        .filter_map(|(at, role)| Some(Named { at, role, index: word(bytes, at)? }))
        .collect()
}

/// Per layer, its two colour vectors ([`LAYER_COLOURS`]).
pub(crate) fn colours(bytes: &[u8]) -> Vec<[[f32; 3]; 2]> {
    let f = |at: u32| word(bytes, at).map_or(f32::NAN, f32::from_bits);
    (0..LAYERS)
        .map(|k| LAYER_COLOURS.map(|base| [0, 4, 8].map(|i| f(base + STEP * k + i))))
        .collect()
}

/// The sampler words ([`SAMPLERS`], both ends in).
pub(crate) fn samplers(bytes: &[u8]) -> Vec<u32> {
    (SAMPLERS.0..=SAMPLERS.1).step_by(4).filter_map(|at| word(bytes, at)).collect()
}

/// The offsets of the words that differ between `a` and `b` (the first
/// `most` of them), and how many differ.
pub(crate) fn differing(a: &[u8], b: &[u8], most: usize) -> (Vec<u32>, usize) {
    let mut at = Vec::new();
    let mut n = 0;
    for (i, (x, y)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        if x != y {
            n += 1;
            if at.len() < most {
                at.push(i as u32 * 4);
            }
        }
    }
    (at, n)
}

/// A cheap 64-bit hash (four lanes of multiply and rotate, then a final
/// mix; not a cryptographic one), never 0 ([`ZEROED`]).
pub(crate) fn quick(bytes: &[u8]) -> u64 {
    const K: [u64; 4] = [0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9, 0x85eb_ca77_c2b2_ae63];
    let mut h = [K[0] ^ bytes.len() as u64, K[1], K[2], K[3]];
    let mut lanes = |c: &[u8]| {
        for (i, lane) in h.iter_mut().enumerate() {
            let mut w = [0u8; 8];
            w.copy_from_slice(&c[i * 8..i * 8 + 8]);
            *lane = (*lane ^ u64::from_le_bytes(w)).wrapping_mul(K[(i + 1) % 4]).rotate_left(29);
        }
    };
    let mut chunks = bytes.chunks_exact(32);
    for c in &mut chunks {
        lanes(c);
    }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let mut tail = [0u8; 32];
        tail[..rest.len()].copy_from_slice(rest);
        lanes(&tail);
    }
    let mut x = h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(31) ^ h[3].rotate_left(47);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x | 1
}

/// `VICTORY_FRAME_DUMP` with `VICTORY_FRAME_DUMP_VS`: windows of presented
/// frames, `from-to` (both in) or one frame, comma-separated (at most 64;
/// words that are neither, and a `from` past its `to`, left out).
pub(crate) fn parse_windows(v: Option<&str>) -> Vec<(u64, u64)> {
    let Some(v) = v else { return Vec::new() };
    v.split(',')
        .filter_map(|w| {
            let w = w.trim();
            let (from, to) = match w.split_once('-') {
                Some((a, b)) => (a.trim().parse::<u64>().ok()?, b.trim().parse::<u64>().ok()?),
                None => {
                    let f = w.parse::<u64>().ok()?;
                    (f, f)
                }
            };
            (from <= to).then_some((from, to))
        })
        .take(64)
        .collect()
}

/// Whether presented frame `frame` lies in one of `windows`.
pub(crate) fn in_windows(windows: &[(u64, u64)], frame: u64) -> bool {
    windows.iter().any(|&(from, to)| from <= frame && frame <= to)
}

/// `VICTORY_FRAME_DUMP_VS`: shader hashes, comma-separated, as lowercase
/// prefixes of 4 to 16 hex digits (a longer one cut to 16; others left out;
/// at most 16).
pub(crate) fn parse_shaders(v: Option<&str>) -> Vec<String> {
    let Some(v) = v else { return Vec::new() };
    v.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() >= 4 && s.chars().all(|c| c.is_ascii_hexdigit()))
        .map(|s| s.chars().take(16).collect())
        .take(16)
        .collect()
}

/// The first level, the level count (`u32::MAX`: all the rest) and the
/// `ResourceMinLODClamp` of a title texture view's words (D3D12's shader
/// view description: its dimension in word 1, the dimension's fields from
/// word 4); none for a buffer or multisampled view.
pub(crate) fn view_range(words: &[u32]) -> Option<(u32, u32, f32)> {
    let w = |i: usize| words.get(i).copied();
    let clamp_at = match w(1)? {
        // 1D, 3D, cube: first level, levels, clamp.
        2 | 8 | 9 => 6,
        // 2D: first level, levels, plane, clamp.
        4 => 7,
        // 1D array, cube array: first level, levels, two words, clamp.
        3 | 10 => 8,
        // 2D array: first level, levels, first slice, slices, plane, clamp.
        5 => 9,
        _ => return None,
    };
    Some((w(4)?, w(5)?, f32::from_bits(w(clamp_at)?)))
}

/// What one level of a texture comes to: its title memory now against what
/// its host copy's last upload took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Same,
    Differ,
    /// The upload left it as zeros (not the title's), whatever the title
    /// holds.
    Zeroed,
    /// No upload seen since the switch was on, or memory not read.
    Unknown,
}

impl Verdict {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Verdict::Same => "same",
            Verdict::Differ => "differ",
            Verdict::Zeroed => "zeroed",
            Verdict::Unknown => "unknown",
        }
    }
}

/// A level's verdict from the hash of its title memory now and the hash
/// its last upload took ([`ZEROED`]: left as zeros).
pub(crate) fn verdict(title: Option<u64>, host: Option<u64>) -> Verdict {
    match (title, host) {
        (_, Some(ZEROED)) => Verdict::Zeroed,
        (Some(t), Some(h)) if t == h => Verdict::Same,
        (Some(_), Some(_)) => Verdict::Differ,
        _ => Verdict::Unknown,
    }
}

/// What a texture a record names comes to, first that holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    /// Index 0: the record names no texture there (a placeholder word the
    /// shaders do not read in this branch), whatever slot 0 holds.
    None,
    /// The index names no texture view (no view, a buffer's, past the heap).
    NoTexture,
    /// The slot's host view is not this texture's (slot audit kinds torn,
    /// no-view, no-pool-slot, map, unmade, stale-key, format, dims,
    /// other-resource).
    Unmade,
    /// The host view starts at a coarser level than the title's view (kind
    /// mip-clamp, the clamps, or levels on demand).
    Clamped,
    /// The title's view reaches levels the title does not hold.
    LevelsNotHeld,
    /// A level the view reaches differs from what its upload took, or the
    /// upload left it as zeros.
    HashMismatch,
    /// Made, nothing faulty, and no upload seen to compare with.
    Uncompared,
    Made,
}

impl State {
    pub(crate) const ALL: [State; 8] = [
        State::Made,
        State::Uncompared,
        State::Unmade,
        State::Clamped,
        State::LevelsNotHeld,
        State::HashMismatch,
        State::NoTexture,
        State::None,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            State::None => "none",
            State::NoTexture => "no-texture",
            State::Unmade => "unmade",
            State::Clamped => "clamped",
            State::LevelsNotHeld => "levels-not-held",
            State::HashMismatch => "hash-mismatch",
            State::Uncompared => "made-uncompared",
            State::Made => "made",
        }
    }
}

/// What [`state`] reads of a texture.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Facts {
    pub(crate) texture: bool,
    pub(crate) kind: Kind,
    /// The rule tells its levels; the levels the title's view reaches, and
    /// those the title holds.
    pub(crate) told: bool,
    pub(crate) shown: u32,
    pub(crate) held: u32,
    /// The first level the title's view shows (its first level, or the
    /// floor of its clamp), and where the clamps and levels on demand start
    /// the host view.
    pub(crate) view_first: u32,
    pub(crate) first_clamp: Option<u32>,
    pub(crate) first_on_demand: Option<u32>,
    /// Per level (0 the largest): its verdict.
    pub(crate) verdicts: Vec<Verdict>,
}

/// Whether a slot audit kind says the slot's host view is not the
/// texture's ([`State::Unmade`]).
pub(crate) fn unmade_kind(kind: Kind) -> bool {
    use Kind as K;
    matches!(kind, K::Torn | K::NoView | K::NoPoolSlot | K::Map | K::Unmade | K::StaleKey | K::Format | K::Dims | K::OtherResource)
}

/// The state of a texture with `f`.
pub(crate) fn state(f: &Facts) -> State {
    use Kind as K;
    if !f.texture {
        return State::NoTexture;
    }
    if unmade_kind(f.kind) {
        return State::Unmade;
    }
    let later = |first: Option<u32>| first.is_some_and(|l| l > f.view_first);
    if f.kind == K::MipClamp || later(f.first_clamp) || later(f.first_on_demand) {
        return State::Clamped;
    }
    if f.told && f.shown & !f.held != 0 {
        return State::LevelsNotHeld;
    }
    // The levels the view reaches (all of them when the rule cannot tell).
    let looked: Vec<Verdict> = f
        .verdicts
        .iter()
        .enumerate()
        .filter(|&(l, _)| !f.told || (l < 32 && f.shown & (1 << l) != 0))
        .map(|(_, &v)| v)
        .collect();
    if looked.iter().any(|&v| v == Verdict::Differ || v == Verdict::Zeroed) {
        return State::HashMismatch;
    }
    if looked.iter().all(|&v| v == Verdict::Unknown) {
        return State::Uncompared;
    }
    State::Made
}

/// Counts by state, in [`State::ALL`]'s order: index 0 words (`none`) in
/// their own count, never with the unmade ones.
pub(crate) fn tally(states: impl IntoIterator<Item = State>) -> [u64; 8] {
    let mut out = [0u64; 8];
    for s in states {
        if let Some(i) = State::ALL.iter().position(|&a| a == s) {
            out[i] += 1;
        }
    }
    out
}

/// `VICTORY_DUMP_RECORD`: whether the records are read (`1`, `card` or
/// `gpu`), whether the card reads of `card` are made too (`card`, `gpu`),
/// and whether the GPU probes of `gpu` are made too.
pub(crate) fn parse_record(v: Option<&str>) -> (bool, bool, bool) {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1") => (true, false, false),
        Some("card") => (true, true, false),
        Some("gpu") => (true, true, true),
        _ => (false, false, false),
    }
}

/// `VICTORY_DUMP_RECORD_BASE`: BASE values, comma-separated (at most 64;
/// words that are not numbers left out). Empty: the default choice
/// ([`base_chosen`]).
pub(crate) fn parse_bases(v: Option<&str>) -> Vec<u32> {
    v.map(|v| v.split(',').filter_map(|b| b.trim().parse::<u32>().ok()).take(64).collect()).unwrap_or_default()
}

/// Whether the draws of record `base` (flags word `flags`) get the card
/// reads: a BASE in `bases`, or with none named every record whose flags
/// have bit 0 set (the shirt's 7680 has 0x21; 15360, 0x20, has not).
pub(crate) fn base_chosen(bases: &[u32], base: u32, flags: Option<u32>) -> bool {
    if bases.is_empty() { flags.is_some_and(|f| f & 1 != 0) } else { bases.contains(&base) }
}

/// Where a slot stands in the queue of textures picked by index, as a line
/// says it: from its entry (none: not queued, which after an upload means
/// done) and the frame now (`crate::frame::current`'s).
pub(crate) fn queue_text(entry: Option<crate::descriptor::host::slot_audit::QueueEntry>, now: u64) -> String {
    let Some(e) = entry else {
        return "not queued".into();
    };
    if e.held {
        return "queued: held back for room on the card".into();
    }
    if e.checked_at != 0 {
        return format!("queued: uploaded whole at frame {}, looked at again", e.checked_at);
    }
    if e.mapped != 0 {
        return format!("queued: uploaded in part ({} bytes mapped), waiting for more of its memory", e.mapped);
    }
    if e.looks > 0 {
        return format!("queued: waiting for its memory ({} looks found nothing)", e.looks);
    }
    if e.due > now {
        return format!("queued: due in {} frames (written at frame {})", e.due - now, e.written);
    }
    format!("queued: due since {} frames (written at frame {}), not uploaded yet", now - e.due, e.written)
}

/// A JSON object, written field by field.
pub(crate) struct Obj(String);

impl Obj {
    pub(crate) fn new() -> Obj {
        Obj(String::from("{"))
    }

    fn key(&mut self, k: &str) {
        if self.0.len() > 1 {
            self.0.push(',');
        }
        self.0.push('"');
        self.0.push_str(k);
        self.0.push_str("\":");
    }

    /// A value written as it is (a number, `true`, an array or object made
    /// already).
    pub(crate) fn raw(mut self, k: &str, v: impl std::fmt::Display) -> Obj {
        self.key(k);
        let _ = write!(self.0, "{v}");
        self
    }

    pub(crate) fn str(mut self, k: &str, v: &str) -> Obj {
        self.key(k);
        quote_into(&mut self.0, v);
        self
    }

    /// A hash: 16 hex digits, quoted.
    pub(crate) fn hash(self, k: &str, v: u64) -> Obj {
        self.raw(k, format_args!("\"{v:016x}\""))
    }

    pub(crate) fn opt_hash(self, k: &str, v: Option<u64>) -> Obj {
        match v {
            Some(v) => self.hash(k, v),
            None => self.raw(k, "null"),
        }
    }

    /// An address: `0x` and hex digits, quoted.
    pub(crate) fn addr(self, k: &str, v: u64) -> Obj {
        self.raw(k, format_args!("\"{v:#x}\""))
    }

    pub(crate) fn opt<T: std::fmt::Display>(self, k: &str, v: Option<T>) -> Obj {
        match v {
            Some(v) => self.raw(k, v),
            None => self.raw(k, "null"),
        }
    }

    pub(crate) fn done(mut self) -> String {
        self.0.push('}');
        self.0
    }
}

fn quote_into(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A JSON string.
pub(crate) fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    quote_into(&mut out, s);
    out
}

/// A JSON array of items written already.
pub(crate) fn array(items: impl IntoIterator<Item = String>) -> String {
    let items: Vec<String> = items.into_iter().collect();
    format!("[{}]", items.join(","))
}

/// A float as JSON (null when it is not finite).
pub(crate) fn float(v: f32) -> String {
    if v.is_finite() { format!("{v}") } else { "null".into() }
}

/// Bytes as hex digits.
pub(crate) fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// A host copy's state, as the lines say it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostCopy {
    pub(crate) id: u64,
    pub(crate) carded: bool,
    pub(crate) in_place: bool,
    /// Ranges shaders may be writing (not copied back yet): anywhere in
    /// the copy, and over the bytes asked about.
    pub(crate) pending: bool,
    pub(crate) pending_over: bool,
}

fn copy_json(c: &HostCopy) -> String {
    Obj::new()
        .raw("copy", c.id)
        .raw("carded", c.carded)
        .raw("in_place", c.in_place)
        .raw("pending", c.pending)
        .raw("pending_over", c.pending_over)
        .done()
}

/// A table entry of a draw, as a draw line says it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Entry {
    pub(crate) label: &'static str,
    /// `constant`, `buffer`, `texture`, `other`, `no view`, or `unused`
    /// (no stage reads it).
    pub(crate) kind: &'static str,
    pub(crate) addr: u64,
    pub(crate) len: u64,
    pub(crate) copy: Option<HostCopy>,
    pub(crate) words: Vec<u32>,
}

fn entry_json(e: &Entry) -> String {
    let mut o = Obj::new().str("kind", e.kind);
    if e.addr != 0 || e.len != 0 {
        o = o.addr("addr", e.addr).raw("len", e.len);
    }
    if let Some(c) = &e.copy {
        o = o.raw("host", copy_json(c));
    }
    if !e.words.is_empty() {
        o = o.raw("words", array(e.words.iter().map(u32::to_string)));
    }
    o.done()
}

/// A level of a texture, as a line says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Level {
    pub(crate) title: Option<u64>,
    pub(crate) host: Option<u64>,
}

/// What a texture slot a record names comes to, as the lines say it.
#[derive(Clone, Debug)]
pub(crate) struct Tex {
    /// `texture`, `no view`, `not a texture view`, `past the heap`, `none`
    /// (index 0).
    pub(crate) names: &'static str,
    pub(crate) state: State,
    pub(crate) kind: Option<&'static str>,
    pub(crate) addr: u64,
    pub(crate) format: u32,
    pub(crate) w: u64,
    pub(crate) h: u32,
    pub(crate) mips: u32,
    /// The title's view: first level, levels, clamp.
    pub(crate) view: Option<(u32, u32, f32)>,
    /// The levels the view reaches; held, mapped, its own, and where the
    /// next texture starts (none: the rule cannot tell).
    pub(crate) shown: u32,
    pub(crate) held: Option<(u32, u32, u32, u64)>,
    pub(crate) first_clamp: Option<u32>,
    pub(crate) first_on_demand: Option<u32>,
    /// The levels its views reached so far, as the mip switches keep them
    /// (0 with none on).
    pub(crate) reached: u32,
    /// Per level (one for the whole texture when the rule cannot tell).
    pub(crate) levels: Vec<Level>,
    /// Its last upload seen: the presented frame of its detiling, and the
    /// levels it took as the title's (the others zeros).
    pub(crate) detiled: Option<(u64, u32)>,
    pub(crate) staging_newer: Option<bool>,
    pub(crate) queue: String,
    pub(crate) format_name: String,
}

impl Tex {
    /// A slot that names no texture (`names` says why).
    pub(crate) fn none(names: &'static str) -> Tex {
        Tex {
            names,
            state: State::NoTexture,
            kind: None,
            addr: 0,
            format: 0,
            w: 0,
            h: 0,
            mips: 0,
            view: None,
            shown: 0,
            held: None,
            first_clamp: None,
            first_on_demand: None,
            reached: 0,
            levels: Vec::new(),
            detiled: None,
            staging_newer: None,
            queue: String::new(),
            format_name: String::new(),
        }
    }

    /// A word that holds index 0: no texture named (`none`), whatever slot
    /// 0 of the heap holds; not looked at.
    pub(crate) fn index_zero() -> Tex {
        Tex { state: State::None, ..Tex::none("none") }
    }

    /// The levels whose verdict is not `same`, as runs.
    fn levels_text(&self, of: Verdict) -> String {
        let bits = self
            .levels
            .iter()
            .enumerate()
            .filter(|(l, v)| *l < 32 && verdict(v.title, v.host) == of)
            .fold(0u32, |m, (l, _)| m | 1 << l);
        crate::miplevels::levels_text(bits, self.levels.len() as u32)
    }

    /// Its signature: what makes a record's line due again when it changes.
    pub(crate) fn sig(&self) -> u64 {
        let mut text = format!(
            "{}|{}|{:?}|{:x}|{}|{}x{}x{}|{:?}|{:x}|{:?}|{:?}|{:?}|{:?}|{}",
            self.names,
            self.state.name(),
            self.kind,
            self.addr,
            self.format,
            self.w,
            self.h,
            self.mips,
            self.view.map(|v| (v.0, v.1, v.2.to_bits())),
            self.shown,
            self.held,
            self.first_clamp,
            self.first_on_demand,
            self.detiled,
            self.queue.split(' ').take(2).collect::<Vec<_>>().join(" ")
        );
        for l in &self.levels {
            let _ = write!(text, "|{:?}{:?}", l.title, l.host);
        }
        quick(text.as_bytes())
    }

    /// The fields of a full line (a record line's textures).
    fn fields(&self, mut o: Obj) -> Obj {
        o = o.str("names", self.names).str("state", self.state.name());
        if self.names != "texture" {
            return o;
        }
        let levels = self.levels.len() as u32;
        let runs = |bits: u32| quoted(&crate::miplevels::levels_text(bits, levels.max(self.mips)));
        o = o
            .opt("kind", self.kind.map(quoted))
            .addr("addr", self.addr)
            .raw("format", self.format)
            .str("format_name", &self.format_name)
            .raw("w", self.w)
            .raw("h", self.h)
            .raw("mips", self.mips);
        o = match self.view {
            Some((most, count, clamp)) => o.raw(
                "view",
                Obj::new()
                    .raw("first", most)
                    .raw("levels", if count == u32::MAX { "\"all\"".to_string() } else { count.to_string() })
                    .raw("min_lod", float(clamp))
                    .done(),
            ),
            None => o.raw("view", "null"),
        };
        o = o.raw("shown", runs(self.shown));
        o = match self.held {
            Some((held, mapped, own, next)) => o
                .raw("held", runs(held))
                .raw("mapped", runs(mapped))
                .raw("own", runs(own))
                .raw("next_texture", if next == u64::MAX { quoted("none") } else { quoted(&format!("+{next:#x}")) }),
            None => o.str("held", "all (the rule cannot tell its levels)"),
        };
        o = o
            .opt("first_clamp", self.first_clamp)
            .opt("first_on_demand", self.first_on_demand)
            .raw("views_reached", runs(self.reached))
            .raw(
                "levels",
                array(self.levels.iter().enumerate().map(|(l, v)| {
                    Obj::new()
                        .raw("l", l)
                        .opt_hash("title", v.title)
                        .opt_hash("host", v.host.filter(|&h| h != ZEROED))
                        .str("v", verdict(v.title, v.host).name())
                        .done()
                })),
            );
        o = match self.detiled {
            Some((frame, staged)) => o.raw("detiled_frame", frame).raw("detiled_levels", runs(staged)),
            None => o.raw("detiled_frame", "null"),
        };
        o.opt("staging_newer", self.staging_newer).str("queue", &self.queue)
    }

    /// The short form a draw line carries for the selector.
    fn brief(&self, mut o: Obj) -> Obj {
        o = o.str("state", self.state.name()).str("names", self.names);
        if self.names != "texture" {
            return o;
        }
        let levels = (self.levels.len() as u32).max(self.mips);
        o = o
            .opt("kind", self.kind.map(quoted))
            .addr("addr", self.addr)
            .raw("format", self.format)
            .raw("w", self.w)
            .raw("h", self.h)
            .raw("mips", self.mips)
            .str("shown", &crate::miplevels::levels_text(self.shown, levels));
        o = match self.held {
            Some((held, ..)) => o.str("held", &crate::miplevels::levels_text(held, levels)),
            None => o.str("held", "all"),
        };
        o.opt("first_clamp", self.first_clamp)
            .opt("first_on_demand", self.first_on_demand)
            .str("differ", &self.levels_text(Verdict::Differ))
            .str("unknown", &self.levels_text(Verdict::Unknown))
            .opt("detiled_frame", self.detiled.map(|d| d.0))
    }
}

/// A draw's decal chain from title memory and from the host copies, at its
/// submission (or why a side was not read).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Chains {
    pub(crate) title: Result<Chain, &'static str>,
    pub(crate) host: Result<Chain, &'static str>,
}

/// A side of the chain as the lines say it: `inst`, the word of `s0+712`
/// and its `e`, `x`, J, and with `full` the entries' 200 bytes in hex (null
/// for J < 0); or why it was not read.
pub(crate) fn chain_json(c: &Result<Chain, &'static str>, full: bool) -> String {
    let c = match c {
        Err(why) => return Obj::new().str("note", why).done(),
        Ok(c) => c,
    };
    let o = Obj::new()
        .raw("inst", c.inst)
        .raw("e_word", format_args!("\"{:#x}\"", c.e_word))
        .raw("e", c.e())
        .raw("x", c.x)
        .raw("j", c.j);
    if !full {
        return o.done();
    }
    match &c.entries {
        Some(b) => o.raw("entry_at", entry_at(c.j, 0)).str("entries", &hex_bytes(b)),
        None => o.raw("entries", "null"),
    }
    .done()
}

/// Both sides of a draw's chain, and whether they agree (null when a side
/// was not read).
pub(crate) fn chains_json(c: &Chains, full: bool) -> String {
    let same = match (&c.title, &c.host) {
        (Ok(t), Ok(h)) => (t == h).to_string(),
        _ => "null".into(),
    };
    Obj::new().raw("title", chain_json(&c.title, full)).raw("host", chain_json(&c.host, full)).raw("same", same).done()
}

/// A record's part of a draw line.
#[derive(Clone, Debug, Default)]
pub(crate) struct Rec {
    pub(crate) key: String,
    pub(crate) phase: u32,
    pub(crate) title: Option<u64>,
    pub(crate) host: Option<u64>,
    /// Bytes of the record inside the view (the shaders read zeros past it).
    pub(crate) in_view: u32,
    pub(crate) flags: Option<u32>,
    pub(crate) copy: HostCopy,
    /// Why the record was not read, if it was not.
    pub(crate) not_read: Option<&'static str>,
    /// The draw's decal chain (none: its shaders read no decal table).
    pub(crate) decal: Option<Chains>,
}

/// One draw of the vertex shaders asked for, in a window.
#[derive(Clone, Debug, Default)]
pub(crate) struct Draw {
    pub(crate) frame: u64,
    pub(crate) seq: u64,
    pub(crate) kind: &'static str,
    pub(crate) drawn: bool,
    /// `yes`, `reset` (its list was reset before its submission) or `late`
    /// (not submitted within the presents waited).
    pub(crate) submitted: &'static str,
    pub(crate) vs: String,
    pub(crate) ps: String,
    pub(crate) list: usize,
    pub(crate) counts: [u32; 3],
    pub(crate) base: Option<u32>,
    pub(crate) entries: Vec<Entry>,
    pub(crate) rec: Option<Rec>,
    /// The selector: its heap index and what it comes to.
    pub(crate) selector: Option<(u32, Tex)>,
}

/// A draw's line.
pub(crate) fn draw_line(d: &Draw) -> String {
    let mut entries = Obj::new();
    for e in &d.entries {
        entries = entries.raw(e.label, entry_json(e));
    }
    let mut o = Obj::new()
        .str("t", "draw")
        .raw("frame", d.frame)
        .raw("seq", d.seq)
        .str("kind", d.kind)
        .raw("drawn", d.drawn)
        .str("submitted", d.submitted)
        .str("vs", &d.vs)
        .str("ps", &d.ps)
        .addr("list", d.list as u64)
        .raw("counts", array(d.counts.iter().map(u32::to_string)))
        .opt("base", d.base)
        .raw("entries", entries.done());
    if let Some(r) = &d.rec {
        let mut rec = Obj::new().str("key", &r.key);
        rec = match r.not_read {
            Some(why) => rec.str("not_read", why),
            None => rec
                .raw("phase", r.phase)
                .opt_hash("title", r.title)
                .opt_hash("host", r.host)
                .opt("same", r.title.zip(r.host).map(|(t, h)| t == h))
                .raw("in_view", r.in_view)
                .opt("flags", r.flags.map(|f| quoted(&format!("{f:#x}"))))
                .raw("host_copy", copy_json(&r.copy)),
        };
        if let Some(c) = &r.decal {
            rec = rec.raw("decal", chains_json(c, false));
        }
        o = o.raw("rec", rec.done());
    }
    if let Some((index, t)) = &d.selector {
        o = o.raw("sel", t.brief(Obj::new().raw("index", index)).done());
    }
    o.done()
}

/// A texture word of a record line: where, its role and index, and what
/// it names.
#[derive(Clone, Debug)]
pub(crate) struct Word {
    pub(crate) named: Named,
    /// The title's word, when it differs from the one decoded.
    pub(crate) title_index: Option<u32>,
    pub(crate) tex: std::sync::Arc<Tex>,
    /// A decal word: the word and what the shader makes of it.
    pub(crate) decal: Option<DecalWord>,
}

/// A record's line: written for each phase of a record (the first time it
/// is seen, and each time its bytes, its card copy or its textures change).
#[derive(Clone, Debug, Default)]
pub(crate) struct RecordLine {
    pub(crate) key: String,
    pub(crate) phase: u32,
    pub(crate) frame: u64,
    pub(crate) why: &'static str,
    pub(crate) ps: String,
    pub(crate) view: (u64, u64),
    pub(crate) copy: HostCopy,
    pub(crate) base: u32,
    pub(crate) addr: u64,
    pub(crate) in_view: u32,
    pub(crate) title: Option<u64>,
    pub(crate) host: Option<u64>,
    pub(crate) card: Option<u64>,
    pub(crate) card_note: String,
    /// Words of the host copy (then of the card copy) that differ from the
    /// title's (from the host's): their offsets (the first 32) and how many.
    pub(crate) host_differs: (Vec<u32>, usize),
    pub(crate) card_differs: (Vec<u32>, usize),
    /// The bytes of each version not written in an earlier line, by hash.
    pub(crate) bytes: Vec<(u64, Vec<u8>)>,
    pub(crate) flags: Option<u32>,
    pub(crate) s1_8: Vec<u32>,
    pub(crate) colours: Vec<[[f32; 3]; 2]>,
    pub(crate) samplers: Vec<u32>,
    pub(crate) words: Vec<Word>,
    /// The draw's decal chain (none: its shaders read no decal table).
    pub(crate) decal: Option<Chains>,
}

/// A record's line.
pub(crate) fn record_line(r: &RecordLine) -> String {
    let differs = |d: &(Vec<u32>, usize)| {
        Obj::new().raw("count", d.1).raw("at", array(d.0.iter().map(u32::to_string))).done()
    };
    let mut bytes = Obj::new();
    for (hash, b) in &r.bytes {
        bytes = bytes.str(&format!("{hash:016x}"), &hex_bytes(b));
    }
    let colours = array(r.colours.iter().enumerate().map(|(k, c)| {
        let v = |c: &[f32; 3]| array(c.iter().map(|&x| float(x)));
        Obj::new().raw("k", k).raw("a", v(&c[0])).raw("b", v(&c[1])).done()
    }));
    let words = array(r.words.iter().map(|w| {
        let mut o = Obj::new().raw("at", w.named.at).str("role", w.named.role.name()).opt("k", w.named.role.layer());
        if let Some(n) = w.named.role.decal() {
            o = o.raw("decal", n);
        }
        o = o.raw("index", w.named.index).opt("title_index", w.title_index);
        if let Some(d) = &w.decal {
            o = o.raw("word", format_args!("\"{:#x}\"", d.word)).str("use", d.used.name());
        }
        w.tex.fields(o).done()
    }));
    Obj::new()
        .str("t", "record")
        .str("key", &r.key)
        .raw("phase", r.phase)
        .raw("frame", r.frame)
        .str("why", r.why)
        .str("ps", &r.ps)
        .raw("view", Obj::new().addr("addr", r.view.0).raw("len", r.view.1).raw("host", copy_json(&r.copy)).done())
        .raw("base", r.base)
        .addr("addr", r.addr)
        .raw("in_view", r.in_view)
        .opt_hash("title", r.title)
        .opt_hash("host", r.host)
        .opt_hash("card", r.card)
        .str("card_note", &r.card_note)
        .raw("host_differs", differs(&r.host_differs))
        .raw("card_differs", differs(&r.card_differs))
        .raw("bytes", bytes.done())
        .opt("flags", r.flags.map(|f| quoted(&format!("{f:#x}"))))
        .raw("s1_8", array(r.s1_8.iter().map(u32::to_string)))
        .raw("colours", colours)
        .raw("samplers", array(r.samplers.iter().map(u32::to_string)))
        .raw("textures", words)
        .opt("decal", r.decal.as_ref().map(|c| chains_json(c, true)))
        .done()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Whether `s` is one line of balanced JSON: braces and brackets
    /// outside strings pair up, strings close, nothing after the object.
    pub(crate) fn one_json_line(s: &str) -> bool {
        let (mut depth, mut in_str, mut escaped) = (0i32, false, false);
        for (i, c) in s.char_indices() {
            if in_str {
                match (escaped, c) {
                    (true, _) => escaped = false,
                    (false, '\\') => escaped = true,
                    (false, '"') => in_str = false,
                    (false, '\n') => return false,
                    _ => {}
                }
                continue;
            }
            match c {
                '"' => in_str = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    depth -= 1;
                    if depth < 0 || (depth == 0 && i + 1 != s.len()) {
                        return false;
                    }
                }
                '\n' => return false,
                _ => {}
            }
        }
        depth == 0 && !in_str && s.starts_with('{') && s.ends_with('}')
    }

    fn record_bytes() -> Vec<u8> {
        let mut b = vec![0u8; RECORD];
        let mut put = |at: u32, v: u32| b[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
        put(0, 70_001);
        put(4, 70_002);
        put(8, 70_003);
        put(12, 70_004);
        for k in 0..LAYERS {
            for (i, &at) in LAYER_TEXTURES.iter().enumerate() {
                put(at + STEP * k, 1000 * (k + 1) + i as u32);
            }
            put(528 + STEP * k, 0.25f32.to_bits());
            put(656 + STEP * k + 8, (k as f32).to_bits());
        }
        put(FLAGS, 0x8000_0003);
        put(SAMPLERS.1, 77);
        b
    }

    /// The texture words: the selector at +0, three head words, then six
    /// words per layer at 1936/1940/2064/2068/2072/2076 + 16k for k = 0..7;
    /// all inside the record, none twice, every k in 0..=7 six times.
    #[test]
    fn the_record_names_its_textures_at_these_offsets() {
        let all = texture_words();
        assert_eq!(all.len(), 4 + 6 * 8 + 2 * 3);
        // The decal words come last: +0/+4/+8 of entry J, then of J + 1.
        let (words, decals) = all.split_at(4 + 6 * 8);
        assert_eq!(decals, [(0, Role::Decal(0)), (4, Role::Decal(0)), (8, Role::Decal(0)), (0, Role::Decal(1)), (4, Role::Decal(1)), (8, Role::Decal(1))]);
        assert!(decals.iter().all(|&(at, _)| at as usize + 4 <= DECAL_BYTES));
        assert!(words.iter().all(|w| w.1.decal().is_none()));
        assert_eq!(words[0], (0, Role::Selector));
        assert_eq!(words[1..4], [(4, Role::Head), (8, Role::Head), (12, Role::Head)]);
        assert_eq!(words[4], (1936, Role::Layer(0)));
        assert_eq!(words[9], (2076, Role::Layer(0)));
        assert_eq!(words[10], (1952, Role::Layer(1)));
        assert_eq!(*words.last().unwrap(), (2076 + 16 * 7, Role::Layer(7)));
        let mut offsets: Vec<u32> = words.iter().map(|w| w.0).collect();
        offsets.sort_unstable();
        offsets.dedup();
        assert_eq!(offsets.len(), words.len(), "no word twice");
        assert!(offsets.iter().all(|&at| at as usize + 4 <= RECORD && at % 4 == 0));
        for k in 0..8u8 {
            assert_eq!(words.iter().filter(|w| w.1.layer() == Some(k)).count(), 6, "layer {k}");
        }
        assert!(words.iter().all(|w| w.1.layer().is_none_or(|k| k < 8)));
        assert_eq!(words.iter().filter(|w| w.1 == Role::Selector).count(), 1);
        assert!((FLAGS as usize) + 4 <= RECORD && (SAMPLERS.1 as usize) + 4 <= RECORD);
        assert!(LAYER_COLOURS.iter().all(|&c| (c + STEP * 7 + 12) as usize <= RECORD));
    }

    /// Decoding reads each word little-endian at its offset; a short record
    /// keeps the words inside it; the colours and samplers come from their
    /// arrays.
    #[test]
    fn decoding_reads_the_words_and_layers() {
        let b = record_bytes();
        let d = decode(&b);
        assert_eq!(d.len(), 52);
        assert_eq!(d[0], Named { at: 0, role: Role::Selector, index: 70_001 });
        assert_eq!(d[3].index, 70_004);
        assert_eq!(d[4], Named { at: 1936, role: Role::Layer(0), index: 1000 });
        assert_eq!(d[9], Named { at: 2076, role: Role::Layer(0), index: 1005 });
        assert_eq!(d[51], Named { at: 2076 + 112, role: Role::Layer(7), index: 8005 });
        assert_eq!(word(&b, FLAGS), Some(0x8000_0003));
        assert_eq!(decode(&b[..2000]).len(), 4 + 8, "words past a short record are left out");
        let c = colours(&b);
        assert_eq!(c.len(), 8);
        assert_eq!(c[3][0], [0.25, 0.0, 0.0]);
        assert_eq!(c[5][1], [0.0, 0.0, 5.0]);
        let s = samplers(&b);
        assert_eq!(s.len(), 29);
        assert_eq!(s[28], 77);
        let mut other = b.clone();
        other[1940..1944].copy_from_slice(&9u32.to_le_bytes());
        other[3600] ^= 1;
        assert_eq!(differing(&b, &other, 32), (vec![1940, 3600], 2));
        assert_eq!(differing(&b, &other, 1), (vec![1940], 2));
    }

    /// The selector's state, first that holds: no texture, unmade, clamped,
    /// levels not held, a level that differs from its upload, nothing to
    /// compare with, made.
    #[test]
    fn the_selector_state_takes_the_first_fault() {
        let made = Facts {
            texture: true,
            kind: Kind::Ok,
            told: true,
            shown: 0x1ff,
            held: 0x1ff,
            view_first: 0,
            first_clamp: None,
            first_on_demand: None,
            verdicts: vec![Verdict::Same; 9],
        };
        assert_eq!(state(&made), State::Made);
        let with = |f: fn(&mut Facts)| {
            let mut x = made.clone();
            f(&mut x);
            state(&x)
        };
        assert_eq!(with(|f| f.texture = false), State::NoTexture);
        assert_eq!(with(|f| f.kind = Kind::Unmade), State::Unmade);
        assert_eq!(with(|f| f.kind = Kind::OtherResource), State::Unmade);
        assert_eq!(with(|f| f.kind = Kind::MipClamp), State::Clamped);
        assert_eq!(with(|f| f.first_clamp = Some(2)), State::Clamped);
        assert_eq!(with(|f| f.first_on_demand = Some(1)), State::Clamped);
        // A clamp at or before the view's own first level moves nothing.
        assert_eq!(
            with(|f| {
                f.view_first = 2;
                f.shown = 0x1fc;
                f.first_clamp = Some(2);
            }),
            State::Made
        );
        assert_eq!(with(|f| f.held = 0x1fc), State::LevelsNotHeld);
        assert_eq!(with(|f| f.verdicts[3] = Verdict::Differ), State::HashMismatch);
        assert_eq!(with(|f| f.verdicts[0] = Verdict::Zeroed), State::HashMismatch);
        // A level the view does not reach does not count.
        assert_eq!(
            with(|f| {
                f.shown = 0x1fe;
                f.verdicts[0] = Verdict::Differ;
            }),
            State::Made
        );
        assert_eq!(with(|f| f.verdicts = vec![Verdict::Unknown; 9]), State::Uncompared);
        // The rule cannot tell: its one whole-texture verdict counts.
        assert_eq!(
            with(|f| {
                f.told = false;
                f.held = 0;
                f.verdicts = vec![Verdict::Differ];
            }),
            State::HashMismatch
        );
        // Swizzle and sRGB faults leave the texture made.
        assert_eq!(with(|f| f.kind = Kind::Swizzle), State::Made);
        let mut names: Vec<&str> = State::ALL.iter().map(|s| s.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), State::ALL.len());
    }

    #[test]
    fn a_level_verdict_compares_title_and_upload() {
        assert_eq!(verdict(Some(5), Some(5)), Verdict::Same);
        assert_eq!(verdict(Some(5), Some(7)), Verdict::Differ);
        assert_eq!(verdict(Some(5), Some(ZEROED)), Verdict::Zeroed);
        assert_eq!(verdict(None, Some(ZEROED)), Verdict::Zeroed);
        assert_eq!(verdict(Some(5), None), Verdict::Unknown);
        assert_eq!(verdict(None, Some(5)), Verdict::Unknown);
    }

    /// The cheap hash: the same bytes the same value, never 0, and one byte
    /// or the length apart another.
    #[test]
    fn the_cheap_hash_tells_bytes_apart() {
        let a: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        assert_eq!(quick(&a), quick(&a.clone()));
        let mut b = a.clone();
        b[999] ^= 1;
        assert_ne!(quick(&a), quick(&b));
        b[999] ^= 1;
        b[0] ^= 0x80;
        assert_ne!(quick(&a), quick(&b));
        assert_ne!(quick(&[0u8; 64]), quick(&[0u8; 65]), "the length counts");
        assert_ne!(quick(&[]), ZEROED);
        assert!((0..64u8).all(|n| quick(&vec![n; usize::from(n)]) & 1 == 1));
    }

    /// The switches: windows of frames or single frames; shaders as hex
    /// prefixes.
    #[test]
    fn the_switches_parse() {
        assert_eq!(parse_windows(Some("2250-2500, 2600 ,x,3000-2999, 7 - 9")), [(2250, 2500), (2600, 2600), (7, 9)]);
        assert!(parse_windows(None).is_empty());
        assert!(in_windows(&[(2250, 2500)], 2250) && in_windows(&[(2250, 2500)], 2500));
        assert!(!in_windows(&[(2250, 2500)], 2249) && !in_windows(&[(2250, 2500)], 2501));
        assert_eq!(parse_shaders(Some("EF5409053E14AA82, xyz, ab, 94d281151ca58b4f00")), ["ef5409053e14aa82", "94d281151ca58b4f"]);
        assert!(parse_shaders(Some("")).is_empty());
    }

    /// A view's range: 2D and 2D array views have their clamp in their own
    /// words; a buffer has none.
    #[test]
    fn a_title_views_levels_are_read_from_its_words() {
        let mut v = [0u32; 10];
        v[1] = 4;
        (v[4], v[5], v[7]) = (2, u32::MAX, 3.0f32.to_bits());
        assert_eq!(view_range(&v), Some((2, u32::MAX, 3.0)));
        v[1] = 5;
        v[9] = 1.5f32.to_bits();
        assert_eq!(view_range(&v), Some((2, u32::MAX, 1.5)));
        v[1] = 1;
        assert_eq!(view_range(&v), None);
        assert_eq!(view_range(&v[..3]), None);
    }

    #[test]
    fn the_queue_is_said_by_its_entry() {
        use crate::descriptor::host::slot_audit::QueueEntry;
        assert_eq!(queue_text(None, 10), "not queued");
        let e = QueueEntry { due: 12, written: 9, ..QueueEntry::default() };
        assert!(queue_text(Some(e), 10).starts_with("queued: due in 2 frames"));
        assert!(queue_text(Some(e), 15).contains("not uploaded yet"));
        assert!(queue_text(Some(QueueEntry { looks: 3, ..e }), 15).contains("waiting for its memory"));
        assert!(queue_text(Some(QueueEntry { mapped: 4096, ..e }), 15).contains("in part"));
        assert!(queue_text(Some(QueueEntry { checked_at: 900, ..e }), 15).contains("uploaded whole at frame 900"));
        assert!(queue_text(Some(QueueEntry { held: true, ..e }), 15).contains("held back"));
    }

    fn selector_tex() -> Tex {
        Tex {
            names: "texture",
            state: State::LevelsNotHeld,
            kind: Some("ok"),
            addr: 0xb_708d_c000,
            format: 61,
            w: 256,
            h: 256,
            mips: 9,
            view: Some((0, u32::MAX, 0.0)),
            shown: 0x1ff,
            held: Some((0x1fc, 0x1fc, 0x1ff, u64::MAX)),
            first_clamp: None,
            first_on_demand: None,
            reached: 0x1ff,
            levels: (0..9).map(|l| Level { title: Some(100 + l), host: Some(if l == 0 { ZEROED } else { 100 + l }) }).collect(),
            detiled: Some((2290, 0x1fe)),
            staging_newer: None,
            queue: "not queued".into(),
            format_name: "R8_UNORM \"x\"".into(),
        }
    }

    /// A draw line and a record line are one line of JSON each, with the
    /// fields the reading needs; a quote in a value is escaped.
    #[test]
    fn the_lines_are_one_json_object_each() {
        let tex = selector_tex();
        let draw = Draw {
            frame: 2301,
            seq: 7,
            kind: "indexed",
            drawn: true,
            submitted: "yes",
            vs: "ef5409053e14aa82".into(),
            ps: "94d281151ca58b4f".into(),
            list: 0x1234,
            counts: [3072, 1, 0],
            base: Some(38_400),
            entries: vec![
                Entry { label: "s0+160", kind: "buffer", addr: 0x1000, len: 1 << 20, copy: Some(HostCopy { id: 4, ..HostCopy::default() }), words: vec![] },
                Entry { label: "s1+56", kind: "constant", addr: 0x2000, len: 256, copy: None, words: vec![1, 2, 38_400] },
                Entry { label: "s1+8", kind: "unused", ..Entry::default() },
            ],
            rec: Some(Rec {
                key: "0x1000+38400".into(),
                phase: 2,
                title: Some(1),
                host: Some(2),
                in_view: 3840,
                flags: Some(3),
                copy: HostCopy::default(),
                not_read: None,
                decal: Some(Chains {
                    title: Ok(Chain { inst: 7, e_word: 0x0002_0005, x: 3, j: -1, entries: None }),
                    host: Err("s0+656 not read"),
                }),
            }),
            selector: Some((70_001, tex.clone())),
        };
        let line = draw_line(&draw);
        assert!(one_json_line(&line), "{line}");
        for field in [
            "\"t\":\"draw\"",
            "\"frame\":2301",
            "\"base\":38400",
            "\"s0+160\":{",
            "\"same\":false",
            "\"phase\":2",
            "\"sel\":{\"index\":70001,\"state\":\"levels-not-held\"",
            "\"held\":\"2-8\"",
            "\"unknown\":\"none\"",
            "\"kind\":\"unused\"",
            "\"decal\":{\"title\":{\"inst\":7,\"e_word\":\"0x20005\",\"e\":5,\"x\":3,\"j\":-1},\"host\":{\"note\":\"s0+656 not read\"},\"same\":null}",
        ] {
            assert!(line.contains(field), "{field} in {line}");
        }
        let bytes = record_bytes();
        let rec = RecordLine {
            key: "0x1000+38400".into(),
            phase: 2,
            frame: 2301,
            why: "first",
            ps: "94d281151ca58b4f".into(),
            view: (0x1000, 1 << 20),
            base: 38_400,
            addr: 0x1000 + 38_400,
            in_view: 3840,
            title: Some(9),
            host: Some(9),
            card_note: "not carded".into(),
            bytes: vec![(9, bytes.clone())],
            flags: word(&bytes, FLAGS),
            colours: colours(&bytes),
            samplers: samplers(&bytes),
            words: decode(&bytes)
                .into_iter()
                .map(|named| Word { named, title_index: None, tex: std::sync::Arc::new(tex.clone()), decal: None })
                .collect(),
            ..RecordLine::default()
        };
        let line = record_line(&rec);
        assert!(one_json_line(&line), "{}", &line[..400]);
        for field in [
            "\"t\":\"record\"",
            "\"why\":\"first\"",
            "\"card\":null",
            "\"flags\":\"0x80000003\"",
            "\"role\":\"selector\",\"k\":null,\"index\":70001",
            "\"role\":\"layer\",\"k\":7,\"index\":8005",
            "\"v\":\"zeroed\"",
            "\"format_name\":\"R8_UNORM \\\"x\\\"\"",
            "\"next_texture\":\"none\"",
        ] {
            assert!(line.contains(field), "{field}");
        }
        assert!(line.contains(&format!("\"{:016x}\":\"{}", 9, hex_bytes(&bytes[..4]))));
        assert_eq!(line.matches("\"names\":\"texture\"").count(), 52);
        // A texture's signature changes with its levels, not with nothing.
        let mut other = tex.clone();
        assert_eq!(other.sig(), tex.sig());
        other.levels[4].title = Some(1);
        assert_ne!(other.sig(), tex.sig());
    }

    /// A word that holds index 0 names no texture: its state is `none`,
    /// counted apart from the unmade ones, and its line says `none`.
    #[test]
    fn index_zero_is_none_not_unmade() {
        let zero = Tex::index_zero();
        assert_eq!(zero.state, State::None);
        assert_eq!((zero.names, zero.state.name()), ("none", "none"));
        assert_ne!(zero.sig(), Tex::none("no view").sig());
        let counts = tally([State::Unmade, State::None, State::None, State::Made]);
        let at = |s: State| State::ALL.iter().position(|&a| a == s).unwrap();
        assert_eq!(counts[at(State::Unmade)], 1, "index 0 is not unmade");
        assert_eq!(counts[at(State::None)], 2);
        assert_eq!(counts.iter().sum::<u64>(), 4);
        let word = Word { named: Named { at: 2068, role: Role::Layer(0), index: 0 }, title_index: None, tex: std::sync::Arc::new(zero), decal: None };
        let line = record_line(&RecordLine { words: vec![word], ..RecordLine::default() });
        assert!(one_json_line(&line), "{line}");
        assert!(line.contains("\"index\":0,\"title_index\":null,\"names\":\"none\",\"state\":\"none\""), "{line}");
    }

    /// `VICTORY_DUMP_RECORD`: `1` reads the records, `card` also reads the
    /// card, `gpu` also probes on the GPU; `VICTORY_DUMP_RECORD_BASE` names BASE values, and without it
    /// the records whose flags have bit 0 set are chosen.
    #[test]
    fn the_card_switches_parse() {
        assert_eq!(parse_record(Some("1")), (true, false, false));
        assert_eq!(parse_record(Some(" Card ")), (true, true, false));
        assert_eq!(parse_record(Some("GPU")), (true, true, true), "gpu extends card");
        assert_eq!(parse_record(Some("0")), (false, false, false));
        assert_eq!(parse_record(None), (false, false, false));
        assert_eq!(parse_bases(Some("7680, x,15360")), [7680, 15360]);
        assert!(parse_bases(None).is_empty());
        assert!(base_chosen(&[], 7680, Some(0x21)));
        assert!(!base_chosen(&[], 15360, Some(0x20)));
        assert!(!base_chosen(&[], 7680, None));
        assert!(base_chosen(&[15360], 15360, Some(0x20)));
        assert!(!base_chosen(&[15360], 7680, Some(0x21)));
    }

    /// The chain's tables as bytes, read as the shader's raw loads read
    /// them (whole dwords inside the view, zeros past its end).
    #[derive(Default)]
    pub(crate) struct Tables(pub(crate) [Vec<u8>; 5]);

    impl Tables {
        pub(crate) fn put(&mut self, t: Table, at: u32, v: u32) {
            let b = &mut self.0[t as usize];
            let end = at as usize + 4;
            if b.len() < end {
                b.resize(end, 0);
            }
            b[at as usize..end].copy_from_slice(&v.to_le_bytes());
        }

        pub(crate) fn read(&self, t: Table, at: u32, out: &mut [u8]) -> bool {
            out.fill(0);
            let b = &self.0[t as usize];
            let n = in_view(b.len() as u64, at, out.len());
            if n > 0 {
                out[..n].copy_from_slice(&b[at as usize..at as usize + n]);
            }
            true
        }
    }

    /// The units, as the pixel shader's IR computes them: every offset is a
    /// byte offset into a raw buffer view; 48 bytes per instance with `e`
    /// at byte 4; 256 bytes per `e` row and 4 per `x`; 100 bytes per decal
    /// entry; all in 32-bit arithmetic. A load reaches whole dwords inside
    /// the view.
    #[test]
    fn the_chain_offsets_are_bytes() {
        assert_eq!((e_at(0), e_at(1), e_at(3)), (4, 52, 148));
        assert_eq!(e_at(u32::MAX), 0xffff_ffd4, "wraps, then | 4");
        assert_eq!(j_at(2, 5), 2 * 256 + 5 * 4);
        assert_eq!(j_at(0xffff, u32::MAX), 0x00ff_fefc, "wraps");
        assert_eq!((entry_at(0, 0), entry_at(0, 1), entry_at(7, 0), entry_at(7, 1)), (0, 100, 700, 800));
        assert_eq!(entry_at(i32::MAX, 1), 0, "(J + 1) * 100 wraps as the shader's does");
        assert_eq!(in_view(100, 96, 8), 4, "the dword at 96 only");
        assert_eq!(in_view(100, 100, 4), 0, "past the end: zero");
        assert_eq!(in_view(100, u32::MAX, 4), 0);
        assert_eq!(in_view(1000, 0, 200), 200);
        assert_eq!(in_view(150, 100, 100), 48, "whole dwords only");
        assert_eq!(TABLES.map(Table::label), ["s1+8", "s0+712", "s1+0", "s0+656", "s0+192"]);
        assert_eq!(TABLES.map(Table::entry), [(1, 8), (0, 712), (1, 0), (0, 656), (0, 192)]);
        assert!(TABLES.iter().enumerate().all(|(i, &t)| t as usize == i), "a table's number is its place");
        assert_eq!(INDEX_BITS, u32::MAX >> 5);
    }

    /// The chain: inst from `s1+8`, e from `s0+712`, x from `s1+0`, J from
    /// `s0+656`, then entries J and J + 1 of `s0+192`; the decal words and
    /// what the shader makes of them (colour, packed, off, texture; the
    /// index masked to 27 bits).
    #[test]
    fn the_chain_follows_the_tables() {
        use Table::*;
        let mut t = Tables::default();
        t.put(Inst, 20, 3);
        t.put(Instances, 148, 0xabcd_0002);
        t.put(X, 72, 5);
        t.put(Map, 532, 7);
        // Entry 7: a colour in +0, texture C at +8, layer 3.
        t.put(Entries, 700, 60_031);
        t.put(Entries, 708, 101_992);
        t.put(Entries, 780, DECAL_COLOUR | 0x40_0000);
        t.put(Entries, 796, 0x0000_0203);
        // Entry 8: texture A with high bits, packed values in +4, every layer.
        t.put(Entries, 800, 0x0800_0000 | 12_345);
        t.put(Entries, 804, 70_000);
        t.put(Entries, 880, DECAL_PACKED);
        t.put(Entries, 896, 255);
        let c = chain(|tb, at, out| t.read(tb, at, out)).expect("every table read");
        assert_eq!(c.values(), (3, 0xabcd_0002, 5, 7));
        assert_eq!(c.e(), 2);
        assert_eq!(word(c.entry(0).unwrap(), 8), Some(101_992));
        assert_eq!(decal_flags(c.entry(0).unwrap()), (DECAL_COLOUR | 0x40_0000, 3));
        assert_eq!(decal_flags(c.entry(1).unwrap()), (DECAL_PACKED, 255));
        let w = decal_words(&c);
        let got: Vec<(u8, u32, Use, u32)> = w.iter().map(|w| (w.n, w.at, w.used, w.index)).collect();
        assert_eq!(
            got,
            [
                (0, 0, Use::Colour, 0),
                (0, 4, Use::Texture, 0),
                (0, 8, Use::Texture, 101_992),
                (1, 0, Use::Texture, 12_345),
                (1, 4, Use::Packed, 0),
                (1, 8, Use::Texture, 0),
            ]
        );
        assert_eq!(w[0].word, 60_031);
        assert_eq!(decode_decals(&c)[2], Named { at: 8, role: Role::Decal(0), index: 101_992 });
        // An entry whose +0 and +8 are 0 is off: none of its words is read.
        let mut off = t;
        off.put(Entries, 700, 0);
        off.put(Entries, 708, 0);
        off.put(Entries, 704, 5);
        let c = chain(|tb, at, out| off.read(tb, at, out)).unwrap();
        assert!(decal_words(&c)[..3].iter().all(|w| w.used == Use::Off && w.index == 0));
        let line = chains_json(&Chains { title: Ok(c), host: Ok(c) }, true);
        assert!(one_json_line(&line), "{line}");
        assert!(line.contains("\"j\":7,\"entry_at\":700,\"entries\":\""), "{line}");
        assert!(line.ends_with(",\"same\":true}"), "{line}");
    }

    /// J < 0 (-1, or any negative word): no entry is read and the decal
    /// words name nothing. A read past a view's end gives zeros (J = 0
    /// here, and the dwords of an entry past the end). A table that cannot
    /// be read is named.
    #[test]
    fn a_negative_j_reads_no_entry() {
        use Table::*;
        let mut t = Tables::default();
        t.put(Inst, 20, 0);
        t.put(Instances, 4, 1);
        t.put(X, 72, 0);
        t.put(Map, 256, u32::MAX);
        let mut entries_read = 0;
        let c = chain(|tb, at, out| {
            entries_read += usize::from(tb == Entries);
            t.read(tb, at, out)
        })
        .unwrap();
        assert_eq!((c.j, c.entries, entries_read), (-1, None, 0));
        assert!(decal_words(&c).iter().all(|w| w.used == Use::NoEntry && w.index == 0 && w.word == 0));
        assert!(decode_decals(&c).iter().all(|n| n.index == 0));
        t.put(Map, 256, 0x8000_0000);
        assert_eq!(chain(|tb, at, out| t.read(tb, at, out)).unwrap().entries, None, "any negative J");
        // A map of 100 bytes: J at byte 256 reads 0, so entries 0 and 1.
        let mut short = Tables::default();
        short.put(Instances, 4, 1);
        short.put(Map, 96, 9);
        short.put(Entries, 0, 44);
        short.put(Entries, 144, 0xdead_beef);
        short.0[Entries as usize].resize(150, 0xee);
        let c = chain(|tb, at, out| short.read(tb, at, out)).unwrap();
        assert_eq!(c.j, 0);
        assert_eq!(word(c.entry(0).unwrap(), 0), Some(44));
        assert_eq!(word(c.entry(1).unwrap(), 44), Some(0xdead_beef), "byte 144, inside the view");
        assert_eq!(word(c.entry(1).unwrap(), 48), Some(0), "bytes 148-151 cross the end: zero");
        assert_eq!(chain(|tb, at, out| tb != Map && t.read(tb, at, out)), Err(Map));
        assert_eq!(chain(|tb, at, out| tb != Inst && t.read(tb, at, out)), Err(Inst));
        assert_eq!(Map.not_read(), "s0+656 not read");
    }
}
