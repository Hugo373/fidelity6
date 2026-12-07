//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::lot4::locks::Lock;
use crate::stripes::{Reading, Striped, Writing};
use crate::watch::PAGE;

#[cfg(feature = "diagnostics")]
pub(crate) mod population;

pub(crate) mod cardlist;
pub(crate) mod whole_pages;
/// VIcky: the title's bytes under flights' shader writes merged on the wide
/// threads, `VICTORY_UNDER_WIDE` (structural stage 5).
pub(crate) mod underwide;
// VIcky (structural lever 3): the submitting thread's wide jobs first.
pub(crate) mod widefirst;

#[cfg(feature = "diagnostics")]
pub(crate) mod straggler;
#[cfg(feature = "diagnostics")]
pub(crate) mod input;
/// VIcky (H2b stage 0): what the windows outside buffers hold,
/// `VICTORY_WINDOW_CENSUS=1` (diagnostics builds; its counting tested in
/// all).
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) mod wcensus;
/// VIcky (H2b stage 1): windows cut to the mapped runs around their asks,
/// `VICTORY_WINDOW_RUNS=1`.
pub(crate) mod runs;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    #[cfg(feature = "diagnostics")]
    refreshed_bytes: Mutex<population::Coverage>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// VIcky (`crate::fence::sent`), for a copy in the PC's memory: the
    /// offsets the title's bytes were put into (the copy and the snapshot,
    /// [`Shadow::merge_under_writes`]) while a value was published ahead of
    /// its landing, as (from, to, that stretch's number,
    /// `crate::fence::ahead_period`): a merge in the same stretch keeps the
    /// title's bytes there ([`Both::Put`]). Locked inside `before`'s lock.
    put_ahead: Mutex<Vec<(usize, usize, u64)>>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// The last refresh that trusted the journal alone: its asking and
    /// range ([`stamp_on`]).
    stamp: Mutex<(u64, usize, usize)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// VIcky (H2b): for a window, the kind of ask that made it ([`Asker`];
    /// `VICTORY_WINDOW_CENSUS`).
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    first_asker: u8,
    /// VIcky (`VICTORY_WINDOW_RUNS`, [`runs`]): the title mapped pages at
    /// the window's end after it was made, or a window made since lies over
    /// it. An ask without a length takes it no more (it would read on past
    /// its end); asks with a length still may.
    outgrown: AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// Diagnostics: the ways shader writes to the copy were declared,
    /// or-ed ([`DECLARED_ROOT`] and the others), for the line that names a
    /// page over the runs left ([`Shadow::over_cap_said`]).
    #[cfg(feature = "diagnostics")]
    declared_by: AtomicU8,
}

/// Diagnostics ([`Shadow::declared_by`]): shader writes to a copy were
/// declared by a root unordered access view, by a buffer view (a table's,
/// or a heap slot a table names), or by `crate::memory` for a copy it
/// numbered just now, one a dispatch names, or one shaders marked lately.
#[cfg(feature = "diagnostics")]
pub(crate) const DECLARED_ROOT: u8 = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const DECLARED_VIEW: u8 = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const DECLARED_MEMORY_NEW: u8 = 4;
#[cfg(feature = "diagnostics")]
pub(crate) const DECLARED_MEMORY_NAMED: u8 = 8;
#[cfg(feature = "diagnostics")]
pub(crate) const DECLARED_MEMORY_MARKED: u8 = 16;

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<DirtyNotes>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, with the number of the send that took them
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentNotes>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// What the card's compare said of each piece ([`Dense`]).
    dense: Dense,
}

/// [`Card::dirty`]: the offsets of a copy in the card's memory whose bytes
/// changed on the CPU's side and have not gone up yet, kept in order so
/// that those a merged stretch overlaps are found by a binary search
/// ([`DirtyNotes::overlapping`]). The merge of every fetched piece
/// (`Shadow::card_merge_relay`) walked all of them, and with the title's
/// dense tables there were thousands (25,700 changed runs a frame in
/// RT66d, against some 1,500 pieces merged).
#[derive(Default)]
struct DirtyNotes {
    ranges: Vec<(usize, usize)>,
    /// `ranges` is out of order, or two of them overlap or touch: put in
    /// order (as [`joined`] leaves ranges) at the next look.
    unsorted: bool,
    /// VIcky ([`dense_patch`]): pages whose changed runs go up as one
    /// masked patch on the card ([`PatchPage`]), in the order noted. Their
    /// runs are left out of merges as `ranges` are, until they are sent
    /// ([`card_dirty`]: then noted in [`Card::sent`] with the send).
    patches: Vec<PatchPage>,
    /// VIcky (`VICTORY_CARD_DIRTY_LIST`, [`cardlist`]): the copy, and
    /// whether it is on the list of copies with changes.
    listing: cardlist::Listing,
}

impl DirtyNotes {
    /// Changes were noted ([`DirtyNotes::add`], a patch): with
    /// `VICTORY_CARD_DIRTY_LIST` the copy goes on the list if it is not on
    /// it ([`cardlist`]), in the lock that noted them.
    fn listed(&mut self) {
        if let Some(me) = self.listing.to_list() {
            cardlist::list(me);
        }
    }

    /// Offsets `[from, to)` (`from < to`) changed: joined with the last
    /// range if they overlap or touch it, else a range of their own, as
    /// before.
    fn add(&mut self, from: usize, to: usize) {
        let n = self.ranges.len();
        if n == 0 {
            self.ranges.push((from, to));
            return;
        }
        let last = self.ranges[n - 1];
        if from <= last.1 && to >= last.0 {
            self.ranges[n - 1] = (last.0.min(from), last.1.max(to));
            // Grown back over the one before.
            if n >= 2 && self.ranges[n - 1].0 <= self.ranges[n - 2].1 {
                self.unsorted = true;
            }
        } else {
            // Before the last (it does not touch it): out of order.
            if from <= last.1 {
                self.unsorted = true;
            }
            self.ranges.push((from, to));
        }
    }

    /// All of them, in order and joined where they overlap or touch (as
    /// [`joined`]): they go up now.
    fn take(&mut self) -> Vec<(usize, usize)> {
        self.unsorted = false;
        joined(std::mem::take(&mut self.ranges))
    }

    /// Onto `out`: the ranges that overlap `[from, to)`. Their union there
    /// is that of the ranges as noted, which is all a merge leaves out
    /// ([`outside`]).
    fn overlapping(&mut self, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        if self.unsorted {
            self.ranges = joined(std::mem::take(&mut self.ranges));
            self.unsorted = false;
        }
        overlapping_in(&self.ranges, from, to, out);
        // The masked patches' runs, byte for byte: what lies between them
        // on their pages is not the title's and is merged.
        for p in &self.patches {
            let (a, b) = p.span();
            if a < to && b > from {
                overlapping_in(&p.runs, from, to, out);
            }
        }
    }

    /// The ranges ([`DirtyNotes::take`]) and the masked patches: they go
    /// up now, with send `sent_as`. With [`relay`] all of them are noted in
    /// `sent` with it, the patches' runs as runs (byte-exact), and the
    /// notes of sends up to `fetched` are dropped.
    fn take_with(&mut self, sent: Option<&mut SentNotes>, sent_as: u64, fetched: u64) -> (Vec<(usize, usize)>, Vec<PatchPage>) {
        let ranges = self.take();
        let patches = std::mem::take(&mut self.patches);
        if let Some(sent) = sent {
            sent.drop_up_to(fetched);
            if patches.is_empty() {
                sent.note(sent_as, ranges.clone());
            } else {
                let mut all = ranges.clone();
                all.extend(patches.iter().flat_map(|p| p.runs.iter().copied()));
                sent.note(sent_as, joined(all));
            }
        }
        (ranges, patches)
    }
}

/// VIcky ([`dense_patch`]): a page of a copy in the card's memory that
/// [`Shadow::merge_under_writes`] found with more changed runs than are left
/// (`VICTORY_MERGE_RUNS`) while flights that may write it were in the air.
/// Instead of settling those flights, the runs' bytes go into the CPU's side
/// (as under the cap) and up as one compute pass on the card
/// (`crate::host`'s `CARD_PATCH`, in `Host::card_before`, behind the
/// flights in the air and ahead of the next lists): per 4-byte word,
/// `card = (card & !mask) | (title & mask)`, the mask 0xff on each byte of
/// a run. What the flights' shaders write beside the runs stays, as with
/// the runs' own copies.
pub(crate) struct PatchPage {
    /// Offset in the copy of the page's part (its title memory `lo`).
    at: usize,
    /// Title memory there, as `merge_under_writes` read it.
    title: Vec<u8>,
    /// The runs, as offsets of the copy `[from, to)`, in order, apart.
    runs: Vec<(usize, usize)>,
}

impl PatchPage {
    /// The page's part at offset `at` of the copy, title memory's bytes
    /// `title` there, and the runs (offsets of the copy, in order, apart,
    /// inside the part).
    pub(crate) fn new(at: usize, title: Vec<u8>, runs: Vec<(usize, usize)>) -> PatchPage {
        debug_assert!(runs.iter().all(|r| at <= r.0 && r.0 < r.1 && r.1 <= at + title.len()));
        PatchPage { at, title, runs }
    }

    /// Offsets of the copy `[from, to)` the page's part covers.
    pub(crate) fn span(&self) -> (usize, usize) {
        (self.at, self.at + self.title.len())
    }

    /// The 4-byte words of the copy the patch covers (a shader stores
    /// words; the copy need not start on one): the first's offset in the
    /// copy, and how many. Bytes of them outside the page's part are not
    /// masked.
    pub(crate) fn window(&self) -> (usize, usize) {
        let from = self.at & !3;
        let to = (self.at + self.title.len() + 3) & !3;
        (from, (to - from) / 4)
    }

    /// The runs, as offsets of the copy `[from, to)`.
    pub(crate) fn runs(&self) -> &[(usize, usize)] {
        &self.runs
    }

    /// The bytes of the runs.
    pub(crate) fn masked(&self) -> usize {
        self.runs.iter().map(|r| r.1 - r.0).sum()
    }

    /// What the patch reads ([`PatchPage::window`]'s words): the title's
    /// bytes, then the mask, 0xff on each byte of a run and 0 elsewhere.
    /// `out` holds 8 bytes a word.
    pub(crate) fn fill(&self, out: &mut [u8]) {
        let (from, words) = self.window();
        let (title, mask) = out[..8 * words].split_at_mut(4 * words);
        title.fill(0);
        mask.fill(0);
        let skew = self.at - from;
        title[skew..skew + self.title.len()].copy_from_slice(&self.title);
        for &(a, b) in &self.runs {
            mask[a - from..b - from].fill(0xff);
        }
    }
}

/// [`Card::sent`]: per send of changed ranges to the card's side, its
/// number and its ranges (in order and joined, as [`DirtyNotes::take`]
/// gives them), so that a merge looks for the ones it overlaps by a binary
/// search in each send it must leave out, not by a walk over every range.
#[derive(Default)]
struct SentNotes(Vec<(u64, Vec<(usize, usize)>)>);

impl SentNotes {
    /// The ranges `ranges` went up with send `sent_as`.
    fn note(&mut self, sent_as: u64, ranges: Vec<(usize, usize)>) {
        if !ranges.is_empty() {
            self.0.push((sent_as, ranges));
        }
    }

    /// Every fetch still to be merged came after send `fetched`: the notes
    /// of sends up to it are of no use any more.
    fn drop_up_to(&mut self, fetched: u64) {
        self.0.retain(|s| s.0 > fetched);
    }

    /// Onto `out`: the ranges of sends after `after` that overlap
    /// `[from, to)`.
    fn overlapping(&self, after: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (sent_as, ranges) in &self.0 {
            if *sent_as > after {
                overlapping_in(ranges, from, to, out);
            }
        }
    }
}

/// Onto `out`: the ranges of `ranges` (in order, none overlapping another)
/// that overlap `[from, to)`.
fn overlapping_in(ranges: &[(usize, usize)], from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
    let first = ranges.partition_point(|r| r.1 <= from);
    out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
}

/// Per 64 KiB piece of a copy in the card's memory (cut as the compare
/// cuts it, [`pieces_of`]): the last frame a landing found the piece
/// flagged by its flight's compare, i.e. written by shaders, and the last
/// send that took it up whole ([`dense_whole`]). Empty unless kept
/// ([`dense_tracked`]).
#[derive(Default)]
struct Dense {
    /// The frame the copy was made in.
    made: u64,
    /// Per piece: 1 + the frame of the last landing whose compare flagged
    /// it (a range without a compare counts as flagged whole); 0: never.
    flagged: Box<[AtomicU64]>,
    /// With [`dense_whole`], per piece: the number of the last send
    /// (`crate::host`'s order of the queue) that took a page of it up
    /// whole ([`whole_pages_done`]); 0: none.
    whole: Box<[AtomicU64]>,
}

impl Dense {
    /// For a copy whose buffers are `size` bytes: a piece more than they
    /// hold, for a copy that does not start on a piece's boundary.
    fn new(size: u64) -> Dense {
        if !dense_tracked() {
            return Dense::default();
        }
        let pieces = (size / PIECE as u64 + 2) as usize;
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect();
        Dense {
            made: crate::frame::current(),
            flagged: zeros(pieces),
            whole: zeros(if dense_whole().is_some() { pieces } else { 0 }),
        }
    }

    /// How many frames before `frame` the piece was last flagged, and
    /// whether it ever was (if not: the frames since the copy was made).
    /// `None` if not kept.
    fn flagged_ago(&self, piece: usize, frame: u64) -> Option<(u64, bool)> {
        let at = self.flagged.get(piece)?.load(Ordering::Relaxed);
        Some(match at {
            0 => (frame.saturating_sub(self.made), false),
            at => (frame.saturating_sub(at - 1), true),
        })
    }
}

/// Whether the copies in the card's memory keep what their compares said
/// of each piece ([`Dense`]): in the diagnostics build, for the line that
/// names a page over the runs left, and with [`dense_whole`].
pub(crate) fn dense_tracked() -> bool {
    cfg!(feature = "diagnostics") || dense_whole().is_some()
}

/// VIcky: whether a page of a copy in the card's memory with more changed
/// runs than are left (`VICTORY_MERGE_RUNS`), while flights that may write
/// it are in the air, goes up whole instead of settling those flights, if
/// the card's compare has not found its piece written by shaders for this
/// many frames (`VICTORY_DENSE_PAGE_WHOLE=1`, off by default;
/// `VICTORY_DENSE_PAGE_WHOLE_FRAMES`, 64). With the relay only: the flags
/// come from its landings ([`Dense`]), and the sends are numbered there.
///
/// RT66d and RT68: a frame bound by the submitting thread settled the
/// flights 1.4 to 2.0 times a frame (50-67 ms of waiting) for pages of a
/// big card copy that the title rewrites as a dense table of small records,
/// a run every 7 to 11 bytes (6,000 to 10,800 runs on one 64 KiB page),
/// whatever the cap. Under the cap each run is a copy of its own; whole,
/// such a page is one copy of up to 64 KiB and one note
/// ([`Shadow::card_put_whole`]), with the semantics the runs have: queued
/// behind the flights in the air and ahead of the next lists, the title's
/// bytes winning over what those flights write there.
///
/// What it gives up: a whole page takes the title's bytes everywhere in it,
/// also where a flight still in the air has its shaders write a byte the
/// title did not change (the runs leave such bytes alone). The page's piece
/// was not flagged for that many frames, so no shader wrote it in that
/// time; a flight that does all the same loses those writes, once, and its
/// landing counts it ([`whole_overwritten`]: must stay about 0), after
/// which the piece is flagged and takes the runs (or the settle) again.
/// A shader write the lists do not declare is not compared, and a whole
/// page goes over it unseen.
pub(crate) fn dense_whole() -> Option<u64> {
    static ON: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_DENSE_PAGE_WHOLE").is_ok_and(|v| v.trim() == "1");
        let frames = std::env::var("VICTORY_DENSE_PAGE_WHOLE_FRAMES").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64);
        (on && crate::host::relay()).then_some(frames)
    })
}

/// VIcky (`VICTORY_DENSE_PAGE_FIRST=1|0|alt`, lever 3 of profile PF5b; default
/// ON when `VICTORY_DENSE_PAGE_WHOLE=1` and the relay are active; `=0` turns
/// it off): see [`dense_first`]. `alt`: twenty seconds off, twenty on, in turn.
static PAGE_FIRST: crate::alt::Alt = crate::alt::Alt::new(
    "VICTORY_DENSE_PAGE_FIRST",
    "a quiet page of a card copy that the title wrote under flights' shader writes goes up whole before its runs are counted",
);

fn dense_first_mode() -> u8 {
    static MODE: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| {
        match std::env::var("VICTORY_DENSE_PAGE_FIRST").ok().as_deref().map(str::trim) {
            Some("0") | Some("check") => 0,
            Some("alt") => {
                let _ = PAGE_FIRST.set();
                2
            }
            Some("1") | None => 1,
            _ => 0,
        }
    });
    *MODE
}

/// Whether `VICTORY_DENSE_PAGE_FIRST` is active (`1`, `alt`, or default-on
/// alongside `VICTORY_DENSE_PAGE_WHOLE=1`) and can work with [`dense_whole`].
pub(crate) fn dense_first_set() -> bool {
    static SET: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let mode = dense_first_mode();
        if mode == 0 {
            return false;
        }
        if dense_whole().is_none() {
            if std::env::var_os("VICTORY_DENSE_PAGE_FIRST").is_some() {
                tracing::warn!(
                    "VICTORY_DENSE_PAGE_FIRST needs VICTORY_DENSE_PAGE_WHOLE=1 (and the relay): off, the pages' runs go up as before"
                );
            }
            return false;
        }
        true
    });
    *SET
}

/// VIcky: a page of a copy in the card's memory that the title wrote while
/// flights that may write it are in the air goes up whole, before its runs
/// are counted, whatever their number, if the card's compare has not found
/// its piece written by shaders for this many frames ([`dense_whole`]'s,
/// `VICTORY_DENSE_PAGE_WHOLE_FRAMES`, 64), as [`dense_whole`] does only for
/// a page with more runs than are left (`VICTORY_DENSE_PAGE_FIRST=1|alt`,
/// [`PAGE_FIRST`]; `None` while off, or in an `alt` phase off).
///
/// Profile PF5b (lever 3): under flights, about 400 such pages a frame gave
/// 13,500 changed runs of about 14 bytes, each a note, a range and a copy
/// of its own on the queue (`crate::host`'s `card_before`: "sent up in
/// 13,768 ranges"), most of `card_before` (14.5 ms of the submitting
/// thread) and of the look for them (`stale_under_flights`, 12.7 ms, the
/// compare 4.9 of it); [`dense_whole`] took only the 95 pages over the
/// runs left.
///
/// The page goes onto the list [`whole_pages_done`] puts up when nothing
/// settles the flights, with the same rules: only a quiet piece, never a
/// page holding shaders' bytes left on the card (`VICTORY_SKIP_WC_BACK`),
/// queued behind the flights in the air and ahead of the next lists, noted
/// as sent whole so that a landing that finds its piece written by those
/// flights counts it ([`whole_overwritten`], "must stay about 0"); dropped
/// if the flights are settled all the same. Where it is put in
/// ([`Shadow::card_put_whole`]) its runs are counted against the CPU's
/// side, on the title bytes read there: with fewer than
/// [`dense_first_runs`] it goes up as its runs instead, as under the cap,
/// and with none nothing goes up, as before.
///
/// What it gives up is what [`dense_whole`] gives up, on three to four
/// times as many pages: a whole page takes the title's bytes everywhere in
/// it, also where a flight still in the air has its shaders write a byte
/// the title did not change, if that piece was quiet for 64 frames.
pub(crate) fn dense_first() -> Option<u64> {
    if !dense_first_set() {
        return None;
    }
    if dense_first_mode() == 2 && !PAGE_FIRST.on() {
        return None;
    }
    dense_whole()
}

/// The fewest runs a page [`dense_first`] took goes up whole with
/// (`VICTORY_DENSE_PAGE_FIRST_RUNS`, 2 by default, at least 1): with fewer
/// it goes up as its runs. One run is one range either way, and fewer bytes
/// and no shader write gone over as itself.
fn dense_first_runs() -> usize {
    static RUNS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *RUNS.get_or_init(|| {
        std::env::var("VICTORY_DENSE_PAGE_FIRST_RUNS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(2, |n| n.max(1))
    })
}

/// [`dense_first`], since the last frame-rate line: pages sent up whole,
/// their bytes and the changed runs they held; pages with fewer runs than
/// [`dense_first_runs`] sent as their runs, and those runs; pages with
/// nothing changed; pages found but not sent because the flights were
/// settled all the same. Only the submitting thread adds to them.
static FIRST: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const FIRST_WHOLE: usize = 0;
const FIRST_BYTES: usize = 1;
const FIRST_RUNS: usize = 2;
const FIRST_FEW: usize = 3;
const FIRST_FEW_RUNS: usize = 4;
const FIRST_NONE: usize = 5;
const FIRST_DROPPED: usize = 6;

/// [`dense_first`]'s clause of the line of title bytes put in under
/// flights' shader writes (`crate::host`), per frame over `frames`; empty
/// without the switch. A page sent whole is one range where its runs were
/// as many: the copy regions saved are the runs less the pages.
pub(crate) fn dense_first_said(frames: f64) -> String {
    if !dense_first_set() {
        return String::new();
    }
    let f = FIRST.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    format!(
        "; quiet pages sent up whole before their runs were counted (VICTORY_DENSE_PAGE_FIRST, {}): {:.1} pages ({:.2} MB) \
         holding {:.0} changed runs, so {:.0} copy regions fewer; {:.1} pages with under {} runs sent as their {:.0} runs, \
         {:.1} with nothing changed, {:.1} found but settled all the same",
        if dense_first_mode() == 2 { PAGE_FIRST.said() } else { "on" },
        f[FIRST_WHOLE],
        f[FIRST_BYTES] / (1 << 20) as f64,
        f[FIRST_RUNS],
        f[FIRST_RUNS] - f[FIRST_WHOLE],
        f[FIRST_FEW],
        dense_first_runs(),
        f[FIRST_FEW_RUNS],
        f[FIRST_NONE],
        f[FIRST_DROPPED],
    )
}

/// A page [`Shadow::merge_under_writes`] found over the runs left whose
/// piece the card's compare has not flagged lately ([`dense_whole`]), or
/// any page whose piece is quiet ([`dense_first`]): it goes up whole if
/// nothing else settles the flights ([`whole_pages_done`]).
pub(crate) struct WholePage {
    /// Title memory `[lo, hi)`: the page's part in the declared range.
    lo: usize,
    hi: usize,
    /// The page's number (title address / `PAGE`).
    page: usize,
    /// The write-watch asking that found it written.
    now: u64,
    /// The range holds all of the page that is in the copy: once up, the
    /// page is noted as taken at `now`.
    all: bool,
    /// Taken by [`dense_first`], its runs not counted yet.
    first: bool,
}

/// [`dense_whole`], since the last frame-rate line: pages sent up whole and
/// their bytes; submissions that settled for none of their pages thanks to
/// them; pages found but not sent because the flights were settled all the
/// same (another page, another cause); pages over the runs left that
/// settled because their piece was flagged lately; and whole pages a flight
/// in the air then turned out to write ([`whole_overwritten`]).
static DENSE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const DENSE_PAGES: usize = 0;
const DENSE_BYTES: usize = 1;
const DENSE_AVOIDED: usize = 2;
const DENSE_DROPPED: usize = 3;
const DENSE_LOUD: usize = 4;
const DENSE_OVERWRITTEN: usize = 5;

/// [`DENSE`]'s last count, since the start.
static DENSE_OVERWRITTEN_ALL: AtomicU64 = AtomicU64::new(0);

/// [`DENSE`], taken; then whole pages a flight then wrote, since the start.
pub(crate) fn dense_stats() -> [u64; 7] {
    let mut out = [0u64; 7];
    for (i, n) in DENSE.iter().enumerate() {
        out[i] = n.swap(0, Ordering::Relaxed);
    }
    out[6] = DENSE_OVERWRITTEN_ALL.load(Ordering::Relaxed);
    out
}

/// After `crate::host`'s look for title bytes under flights' shader writes
/// (`stale_under_flights`): the pages [`Shadow::merge_under_writes`] left
/// to go up whole (per copy) go up now, unless the flights are `settled`
/// all the same (then the refresh takes them as any page, nothing being in
/// the air).
pub(crate) fn whole_pages_done(pages: Vec<(Arc<Shadow>, Vec<WholePage>)>, settled: bool) {
    if pages.is_empty() {
        return;
    }
    if settled {
        let first: u64 = pages.iter().map(|p| p.1.iter().filter(|w| w.first).count() as u64).sum();
        let all: u64 = pages.iter().map(|p| p.1.len() as u64).sum();
        DENSE[DENSE_DROPPED].fetch_add(all - first, Ordering::Relaxed);
        FIRST[FIRST_DROPPED].fetch_add(first, Ordering::Relaxed);
        return;
    }
    // The send that takes them: the next one (`Host::card_before`, later
    // in this submission, under the same submission lock).
    let order = crate::host::queue_order() + 1;
    // (Pages over the runs left; those of [`dense_first`] are counted apart.)
    let sent: u64 = if pages.len() >= 2 {
        let total = std::sync::Arc::new(AtomicU64::new(0));
        let jobs: Vec<Box<dyn FnOnce() + Send>> = pages
            .into_iter()
            .map(|(shadow, p)| {
                let total = total.clone();
                Box::new(move || {
                    let n = shadow.card_put_whole(p, order);
                    if n > 0 {
                        total.fetch_add(n, Ordering::Relaxed);
                    }
                }) as Box<dyn FnOnce() + Send>
            })
            .collect();
        wide_run(jobs);
        total.load(Ordering::Relaxed)
    } else {
        pages.into_iter().map(|(shadow, pages)| shadow.card_put_whole(pages, order)).sum()
    };
    if sent > 0 {
        DENSE[DENSE_AVOIDED].fetch_add(1, Ordering::Relaxed);
    }
}

/// As flights land (`crate::host`, after their merges): `flagged` are the
/// pieces their compares flagged, each with its flight's send. A piece a
/// later send took up whole ([`whole_pages_done`]) was written by shaders
/// of a flight in the air then, and the whole page went over those writes:
/// counted and said (the first 16, then one in 256). An upper bound: the
/// flag may be for bytes of the piece outside the part sent whole, or the
/// flight's merge may have run before the page went up (it then read the
/// merged bytes). Returns how many.
pub(crate) fn whole_overwritten(flagged: &[(Arc<Shadow>, u32, u64)]) -> u64 {
    let mut found = 0;
    for (shadow, piece, flight) in flagged {
        let Some(at) = shadow.card.as_ref().and_then(|c| c.dense.whole.get(*piece as usize)) else {
            continue;
        };
        let whole = at.load(Ordering::Relaxed);
        if whole <= *flight {
            continue;
        }
        found += 1;
        DENSE[DENSE_OVERWRITTEN].fetch_add(1, Ordering::Relaxed);
        let n = DENSE_OVERWRITTEN_ALL.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_multiple_of(256) {
            tracing::warn!(
                "a page sent up whole (VICTORY_DENSE_PAGE_WHOLE) was written by shaders of a flight in the air: copy {} at {:#x}+{:#x}, \
                 piece {piece} (title {:#x}), the flight's send {flight}, the page went up with send {whole}; {n} since the start (the \
                 first 16, then one in 256)",
                shadow.id,
                shadow.start,
                shadow.len,
                (shadow.start as usize / PIECE + *piece as usize) * PIECE,
            );
        }
    }
    found
}

/// VIcky: whether `VICTORY_DENSE_PAGE_PATCH=1` was asked for (off by
/// default), with the relay (the patches' runs are noted as sent by the
/// relay's numbered sends). See [`dense_patch`].
pub(crate) fn dense_patch_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DENSE_PAGE_PATCH").is_ok_and(|v| v.trim() == "1") && crate::host::relay())
}

/// VIcky: whether a page of a copy in the card's memory with more changed
/// runs than are left (`VICTORY_MERGE_RUNS`), while flights that may write
/// it are in the air, is patched on the card ([`PatchPage`]) instead of
/// settling those flights, whatever the card's compare said of its piece
/// (with [`dense_whole`] too, a page whose piece is quiet goes up whole and
/// the others are patched). [`dense_patch_asked`], and the host made the
/// patch's pipeline (`crate::host::card_patch_ready`).
///
/// RT74: with [`dense_whole`], 0.83 settles a frame (39 ms of the
/// submitting thread waiting for the card) were left, all for pages of the
/// title's 182 MB heap (shader writes declared by a buffer view) with 600
/// to 4,500 scattered runs of 1-3 bytes, whose piece shaders wrote a few
/// frames before. A patch keeps what the runs keep: the title's bytes in
/// the runs, queued behind the flights in the air (a byte both changed ends
/// the title's: the 51a3239 rule while a value is ahead, a race on the
/// console otherwise, as under the cap), and the shaders' writes beside
/// them. It costs one note, one dispatch and 128 KiB up (title bytes and
/// mask) per page, not one copy per run.
pub(crate) fn dense_patch() -> bool {
    dense_patch_asked() && crate::host::card_patch_ready()
}

/// [`dense_patch`], since the last frame-rate line: pages noted to be
/// patched, their runs and bytes masked; submissions that settled for none
/// of their pages with some patched, and those that settled all the same
/// (another page or cause; the patches still go up, as runs under the cap
/// do).
static PATCH: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const PATCH_PAGES: usize = 0;
const PATCH_RUNS: usize = 1;
const PATCH_BYTES: usize = 2;
const PATCH_AVOIDED: usize = 3;
const PATCH_SETTLED: usize = 4;

/// Pages noted to be patched since the start ([`patch_round`]).
static PATCH_NOTED_ALL: AtomicU64 = AtomicU64::new(0);

/// [`PATCH`], taken.
pub(crate) fn patch_stats() -> [u64; 5] {
    PATCH.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}

/// Pages noted to be patched since the start: asked by `crate::host`
/// before its look for title bytes under flights' shader writes, and
/// given back to [`patch_round`] after it.
pub(crate) fn patch_noted() -> u64 {
    PATCH_NOTED_ALL.load(Ordering::Relaxed)
}

/// After the look: whether it patched pages (more noted than `before`),
/// and if so whether the flights were `settled` all the same.
pub(crate) fn patch_round(before: u64, settled: bool) {
    if PATCH_NOTED_ALL.load(Ordering::Relaxed) > before {
        PATCH[if settled { PATCH_SETTLED } else { PATCH_AVOIDED }].fetch_add(1, Ordering::Relaxed);
    }
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` (16) and `VICTORY_CARD_BUFFERS_MB` (512).
/// Run 69's gameplay has ten title buffers of 16 MiB or more, 494 MB, and
/// 1,650 MB of the card's budget free.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default) << 20
        };
        // From 1 MiB up and 1,024 MB in all by default (it was 16 and 512):
        // the shader writes of the smaller buffers are then found by the
        // card's hashes too, and with that the first room's walls were
        // drawn in every run.
        let most = mb("VICTORY_CARD_BUFFERS_MB", 1024);
        let Some(least) = min_kb(std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().as_deref()) else {
            return (mb("VICTORY_CARD_BUFFERS_MIN_MB", 1).max(1 << 20), most);
        };
        tracing::info!(
            "host copies of title buffers in the card's memory from {} KiB up (VICTORY_CARD_BUFFERS_MIN_KB), at most {} MB; \
             the card's hashes over {}",
            least >> 10,
            most >> 20,
            if card_hash_len() { "the title buffers' own bytes (VICTORY_CARD_HASH_LEN)" } else { "the copies' whole buffers" }
        );
        (least, most)
    })
}

/// `VICTORY_CARD_BUFFERS_MIN_KB=<KiB>` (unset: [`card_limits`]' least from
/// `VICTORY_CARD_BUFFERS_MIN_MB`, never under 1 MiB), in bytes: the least
/// size in KiB, so that it can go under 1 MiB; 64 is every title buffer
/// (a copy's size is rounded up to 64 KiB). Small buffers under 1 MiB make up
/// the vast majority of buffer allocations while occupying modest total VRAM;
/// in host system memory every load, store and atomic a shader does on them
/// the bus (one tile-reset pass: 737,000 one-dword requests on a 288-byte
/// and a 900 KiB buffer). What it costs: 64 KiB of the card a copy, and a
/// hash and a compare pass more for each copy shaders write.
/// Not set, or not a number above 0: `None`.
fn min_kb(value: Option<&str>) -> Option<u64> {
    value?.trim().parse::<u64>().ok().filter(|&kib| kib > 0).map(|kib| kib << 10)
}

/// Whether the card's hashes and compares of a copy in its memory cover the
/// title buffer's own bytes (rounded up to the hash's 16-byte step) and
/// not the copy's whole buffer ([`Shadow::card_hashed_len`]):
/// `VICTORY_CARD_HASH_LEN=1` on, `=0` off; unset, on with
/// `VICTORY_CARD_BUFFERS_MIN_KB` and off without it (as before).
fn card_hash_len() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        hash_len_on(
            std::env::var("VICTORY_CARD_HASH_LEN").ok().as_deref(),
            min_kb(std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().as_deref()).is_some(),
        )
    })
}

/// [`card_hash_len`] from the switch's value and whether
/// `VICTORY_CARD_BUFFERS_MIN_KB` is set.
fn hash_len_on(value: Option<&str>, min_kb_set: bool) -> bool {
    match value.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => min_kb_set,
    }
}

/// [`Shadow::card_hashed_len`] for a title buffer of `len` bytes whose copy
/// on the card is `size` bytes.
fn hashed_len(len: u64, size: u64, own: bool) -> u64 {
    if own { len.next_multiple_of(16).min(size) } else { size }
}

/// Card copies of title buffers under 1 MiB made since the start
/// (`VICTORY_CARD_BUFFERS_MIN_KB`), and their bytes.
static CARD_SMALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    static SETTLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let settle = *SETTLE.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_BUFFERS_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(20_000)
    });
    let most = card_limits().1;
    let used = CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed);
    static GREW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms();
    let (last, since) = crate::resource::reserve_seen(GREW[0].load(Ordering::Relaxed), GREW[1].load(Ordering::Relaxed), used, now);
    GREW[0].store(last, Ordering::Relaxed);
    GREW[1].store(since, Ordering::Relaxed);
    crate::resource::reserve_kept(most, used, 256 << 20, now.saturating_sub(since), settle)
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Phase 4.3d: the relay merge's stretches, counting only.
/// 0 stretches, 1 bytes in the stretches, 2 microseconds in `merge_piece`,
/// 3 bytes in mapped stretches that differed, 4 microseconds in `both_runs` (put_up),
/// 5 microseconds in `first_difference`, 6 in `last_difference`,
/// 7 in the dirty/sent `skip` search, 8 in `read_into` of title memory,
/// 9 in `card_merge_relay_as` as a whole.
pub(crate) static MERGE_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Adds to [`MERGE_STATS`].
#[inline]
pub(crate) fn merge_stat(i: usize, n: u64) {
    MERGE_STATS[i].fetch_add(n, Ordering::Relaxed);
}

/// [`MERGE_STATS`], taken.
pub(crate) fn merge_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in MERGE_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out
}

/// The card relay's write-back tail, in nanoseconds so fast stages do
/// not round to zero on every stretch.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum WritebackStage {
    Fills,
    OwnView,
    ViewMiss,
    Guards,
    Store,
}

#[cfg(feature = "diagnostics")]
static WRITEBACK_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[cfg(feature = "diagnostics")]
static WRITEBACK_ROUTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
fn writeback_time(stage: WritebackStage, start: std::time::Instant) {
    WRITEBACK_NS[stage as usize].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    match stage {
        WritebackStage::OwnView => { WRITEBACK_ROUTES[0].fetch_add(1, Ordering::Relaxed); }
        WritebackStage::ViewMiss => { WRITEBACK_ROUTES[1].fetch_add(1, Ordering::Relaxed); }
        _ => {}
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn writeback_line(frames: f64) {
    let per = frames.max(1.0);
    let [own, fallback] = WRITEBACK_ROUTES.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / per);
    let [fills, view, miss, guards, store] = WRITEBACK_NS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / (per * 1e6));
    if own + fallback != 0.0 {
        tracing::info!(
            "card relay write-back per frame: fill checks {fills:.2} ms, own views {view:.2} ms ({own:.0} writes), \
             missed views {miss:.2} ms, fallback guards {guards:.2} ms, fallback stores {store:.2} ms ({fallback:.0} writes)"
        );
    }
    if back_payload::enabled() {
        back_payload::line(frames);
    }
}

/// Measure what the guarded fallback asks to store, without changing the
/// store plan or re-reading title memory after the merge.
#[cfg(feature = "diagnostics")]
mod back_payload {
    use std::sync::{Mutex, OnceLock};

    static COUNTS: Mutex<[u64; 7]> = Mutex::new([0; 7]);

    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BACK_PAYLOAD").is_some_and(|v| v == "1"))
    }

    fn inspect(address: usize, before: &[u8], after: &[u8], stored: Option<&[(usize, usize)]>) -> [u64; 7] {
        const LINE: usize = 64;
        const PAGE: usize = 4096;
        let mut out = [0; 7];
        let [calls, submitted, changed, line_bytes, line_runs, page_bytes, page_runs] = &mut out;
        let whole = [(0, after.len())];
        for &(off, len) in stored.unwrap_or(&whole) {
            if len == 0 {
                continue;
            }
            *calls += 1;
            *submitted += len as u64;
            let mut prior_line_dirty = false;
            let mut prior_page_dirty = false;
            let end = off + len;
            let mut at = off;
            while at < end {
                let page_start = at;
                let page_end = (at + PAGE - (address + at) % PAGE).min(end);
                let mut page_dirty = false;
                while at < page_end {
                    let line_end = (at + LINE - (address + at) % LINE).min(page_end);
                    let delta = before[at..line_end].iter().zip(&after[at..line_end]).filter(|(a, b)| a != b).count();
                    let dirty = delta != 0;
                    if dirty {
                        *changed += delta as u64;
                        *line_bytes += (line_end - at) as u64;
                        *line_runs += u64::from(!prior_line_dirty);
                        page_dirty = true;
                    }
                    prior_line_dirty = dirty;
                    at = line_end;
                }
                if page_dirty {
                    *page_bytes += (page_end - page_start) as u64;
                    *page_runs += u64::from(!prior_page_dirty);
                }
                prior_page_dirty = page_dirty;
            }
        }
        out
    }

    pub(super) fn record(address: usize, before: &[u8], after: &[u8], stored: Option<&[(usize, usize)]>) {
        let measured = inspect(address, before, after, stored);
        let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        for (sum, n) in counts.iter_mut().zip(measured) {
            *sum += n;
        }
    }

    pub(super) fn line(frames: f64) {
        let [calls, submitted, changed, line_bytes, line_runs, page_bytes, page_runs] =
            std::mem::take(&mut *COUNTS.lock().unwrap_or_else(|e| e.into_inner()));
        if calls != 0 {
            tracing::info!(
                "card guarded fallback payload: {calls} calls, {submitted} submitted bytes, {changed} changed bytes; \
                 64B cover {line_bytes} bytes in {line_runs} runs; 4KiB cover {page_bytes} bytes in {page_runs} runs; {frames:.0} frames"
            );
        }
    }

    #[test]
    fn payload_counts_only_selected_bytes_and_clips_aligned_covers() {
        let before = [0; 4101];
        let mut after = before;
        for i in [1, 66, 129, 4099] {
            after[i] = 1;
        }
        // The first run begins two bytes before a page and cache-line
        // boundary. The change at 129 is outside either submitted run.
        let runs = [(0, 128), (4096, 5)];
        assert_eq!(inspect(4094, &before, &after, Some(&runs)), [2, 133, 3, 67, 3, 131, 2]);
        assert_eq!(inspect(4094, &before, &before, None), [1, 4101, 0, 0, 0, 0, 0]);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed) + WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
///
/// VIcky ([`dense_patch`]): the pages to patch on the card ([`PatchPage`])
/// are taken too, onto `patches` per copy, and noted as sent with the same
/// send (their runs); a copy with patches and no ranges is in the result
/// with no ranges.
pub(crate) fn card_dirty(sent_as: u64, patches: &mut Vec<(Arc<Shadow>, Vec<PatchPage>)>) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    // VIcky: from the list of copies with changes instead
    // (`VICTORY_CARD_DIRTY_LIST`, [`cardlist`]).
    if cardlist::kept() {
        return cardlist::card_dirty(sent_as, patches);
    }
    let mut out = Vec::new();
    card_dirty_walk(sent_as, patches, &mut out, |_: &mut DirtyNotes| true);
    out
}

/// [`card_dirty`]'s walk over every copy in the card's memory: the notes of
/// each copy `take` says yes to (given them, under their lock) are taken
/// onto `out` and `patches`. The copies looked at.
fn card_dirty_walk(
    sent_as: u64,
    patches: &mut Vec<(Arc<Shadow>, Vec<PatchPage>)>,
    out: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>,
    mut take: impl FnMut(&mut DirtyNotes) -> bool,
) -> u64 {
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    let mut looked = 0;
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        looked += 1;
        let (ranges, patched) = shadow.card.as_ref().map(|c| c.take_dirty(sent_as, fetched, &mut take)).unwrap_or_default();
        card_taken(shadow, ranges, patched, patches, out);
        true
    });
    looked
}

/// One copy's notes taken by [`card_dirty`]: onto `out` (and `patches`)
/// if there are any.
fn card_taken(
    shadow: Arc<Shadow>,
    ranges: Vec<(usize, usize)>,
    patched: Vec<PatchPage>,
    patches: &mut Vec<(Arc<Shadow>, Vec<PatchPage>)>,
    out: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>,
) {
    if !patched.is_empty() {
        patches.push((shadow.clone(), patched));
        out.push((shadow, ranges));
    } else if !ranges.is_empty() {
        out.push((shadow, ranges));
    }
}

impl Card {
    /// [`card_dirty`] for one copy: its ranges and patches, noted as sent
    /// with send `sent_as` with [`relay`], in the lock that took them;
    /// nothing if `take`, given the notes in that lock, says no.
    fn take_dirty(
        &self,
        sent_as: u64,
        fetched: u64,
        take: &mut impl FnMut(&mut DirtyNotes) -> bool,
    ) -> (Vec<(usize, usize)>, Vec<PatchPage>) {
        let mut dirty = self.dirty.lock().unwrap_or_else(|e| e.into_inner());
        if !take(&mut dirty) {
            return Default::default();
        }
        if relay() {
            let mut sent = self.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty.take_with(Some(&mut *sent), sent_as, fetched)
        } else {
            dirty.take_with(None, sent_as, fetched)
        }
    }
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_piece_of, card_span_of, hash_len_on, hashed_len, joined, joined_piece_runs, min_kb};

    /// `VICTORY_CARD_BUFFERS_MIN_KB`: a size in KiB above 0, in bytes;
    /// anything else leaves `card_limits` as it was.
    #[test]
    fn the_least_card_copy_in_kib() {
        assert_eq!(min_kb(Some("64")), Some(64 << 10));
        assert_eq!(min_kb(Some(" 256 ")), Some(256 << 10));
        assert_eq!(min_kb(Some("2048")), Some(2 << 20));
        for unset in [None, Some(""), Some("0"), Some("-1"), Some("64k"), Some("1.5")] {
            assert_eq!(min_kb(unset), None, "{unset:?}");
        }
    }

    /// `VICTORY_CARD_HASH_LEN`: 1 on, 0 off, unset (or anything else) on
    /// only with `VICTORY_CARD_BUFFERS_MIN_KB`; the bytes hashed are the
    /// title buffer's own rounded up to 16, never past the copy's buffer.
    #[test]
    fn the_card_hashes_cover_the_title_buffers_own_bytes_when_asked() {
        assert!(hash_len_on(Some("1"), false) && hash_len_on(Some(" 1 "), true));
        assert!(!hash_len_on(Some("0"), true) && !hash_len_on(Some("0"), false));
        assert!(hash_len_on(None, true) && !hash_len_on(None, false));
        assert!(!hash_len_on(Some("yes"), false) && hash_len_on(Some("yes"), true));
        let size = PIECE as u64;
        assert_eq!(hashed_len(288, size, true), 288);
        assert_eq!(hashed_len(289, size, true), 304);
        assert_eq!(hashed_len(1, size, true), 16);
        assert_eq!(hashed_len(size, size, true), size);
        assert_eq!(hashed_len(3 * size + 5, 4 * size, true), 3 * size + 16);
        assert_eq!(hashed_len(288, size, false), size);
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// The fetch inside flights (`CARD_FETCH` in host.rs) copies each piece
    /// from `inflight_piece_from` on: what the merge takes of the piece lies
    /// in that slot.
    #[test]
    fn a_piece_fetched_in_flight_fits_its_slot() {
        let slot = crate::host::INFLIGHT_SLOT as usize;
        for start in [0usize, 4096, 7, PIECE - 16, PIECE - 3, 3 * PIECE + 0x1f09, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    let at = crate::host::inflight_piece_from(&span, i);
                    assert_eq!(at % 16, 0);
                    assert!(lo >= at && hi - at <= slot, "{start:#x} {from} {to} piece {i}: {lo}..{hi} from {at}");
                }
            }
        }
    }

    /// The slots are a power of two, one per 64 KiB asked, within the
    /// shader's 32-bit offsets.
    #[test]
    fn inflight_slots_are_a_power_of_two() {
        use crate::host::{INFLIGHT_SLOT, inflight_slots};
        assert_eq!(inflight_slots(64 << 20), 1024);
        assert_eq!(inflight_slots(100 << 20), 1024);
        assert_eq!(inflight_slots(1), 1);
        assert_eq!(inflight_slots(1 << 20), 16);
        let most = inflight_slots(u64::MAX);
        assert!(most.is_power_of_two() && u64::from(most) * INFLIGHT_SLOT <= 1 << 32);
    }

    /// Tickets drawn and landed in order, the mark raised as the landing
    /// raises it (every ticket a landed flight drew), through the counter's
    /// wrap with the slots the default gives: no two tickets in the air
    /// that got a slot share one, slots are still given after the wrap, and
    /// the mark follows the counter.
    #[test]
    fn inflight_tickets_never_share_a_slot_across_the_wrap() {
        use crate::host::{inflight_gets_slot, inflight_raise, inflight_slots};
        let slots = inflight_slots(64 << 20);
        let mut landed = u32::MAX - 3000;
        let mut next = landed;
        // Flights of 1 to 700 flagged pieces, up to three in the air:
        // (tickets drawn, those that got a slot).
        let mut air: std::collections::VecDeque<(Vec<u32>, Vec<u32>)> = Default::default();
        let mut after_wrap = 0;
        for flight in 0..40u32 {
            let drawn: Vec<u32> = (0..1 + flight * 37 % 700).map(|i| next.wrapping_add(i)).collect();
            next = next.wrapping_add(drawn.len() as u32);
            let slotted: Vec<u32> = drawn.iter().copied().filter(|&k| inflight_gets_slot(k, landed, slots)).collect();
            after_wrap += slotted.iter().filter(|&&k| k < 1 << 20).count();
            air.push_back((drawn, slotted));
            let mut used: Vec<u32> = air.iter().flat_map(|a| a.1.iter()).map(|k| k % slots).collect();
            let n = used.len();
            used.sort_unstable();
            used.dedup();
            assert_eq!(used.len(), n, "flight {flight}: two tickets in the air share a slot");
            if air.len() == 3
                && let Some((drawn, _)) = air.pop_front()
            {
                for k in drawn {
                    landed = inflight_raise(landed, k);
                }
            }
        }
        while let Some((drawn, _)) = air.pop_front() {
            for k in drawn {
                landed = inflight_raise(landed, k);
            }
        }
        assert!(next < 1 << 20, "the counter wrapped");
        assert!(after_wrap > 0, "slots after the wrap");
        assert_eq!(landed, next);
        // Raised in wrapping order, never back.
        assert_eq!(inflight_raise(u32::MAX - 1, u32::MAX), 0);
        assert_eq!(inflight_raise(5, 2), 5);
        assert_eq!(inflight_raise(u32::MAX - 1, 3), 4);
        assert!(!inflight_gets_slot(3, 4, 8));
    }

    /// Flights 5, 6, 7 in the air with the fetch inside flights: 5 lands
    /// the old way with the queue's count at 7. The title's byte that went
    /// up in send 7 must still be told apart when 6 lands from its slot
    /// (its merge leaves out sends after 6), so send 7's note must outlive
    /// the mark (`card_dirty` keeps notes above it, `card_merge_relay`
    /// leaves out those above its "fetched after").
    #[test]
    fn a_fetch_the_old_way_keeps_the_notes_flights_in_the_air_need() {
        use crate::host::fallback_fetched_mark;
        let notes = [5u64, 6, 7];
        let mark = fallback_fetched_mark(true, 7, Some(5));
        let kept: Vec<u64> = notes.iter().copied().filter(|&s| s > mark).collect();
        assert!(kept.iter().any(|&s| s > 6), "send 7's note was dropped before flight 6 merged");
        assert_eq!(mark, 5);
        // Without the switch every later merge fetches after 7: as before.
        assert_eq!(fallback_fetched_mark(false, 7, Some(5)), 7);
        assert_eq!(fallback_fetched_mark(true, 7, None), 0);
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(Vec<((usize, usize), u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        match self.0.iter_mut().find(|f| f.0 == range) {
            Some(f) => {
                if f.2 != number {
                    f.1 += 1;
                    f.2 = number;
                }
            }
            None => self.0.push((range, 1, number)),
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.iter().position(|f| f.0 == *range) {
                Some(at) => {
                    self.0[at].1 = self.0[at].1.saturating_sub(1);
                    if self.0[at].1 == 0 {
                        self.0.swap_remove(at);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// Whose byte a merge keeps where the card and the title both changed one
/// since the copy's reference was taken ([`merge_piece`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Both {
    /// The card's: the relay's rule (a title write the merge finds there
    /// was made while the card ran, without a wait for it).
    Card,
    /// The title's: while a value is published ahead of its landing
    /// (`crate::fence::sent`, "The title's writes after a value is
    /// published"), the title having been told the flights are done.
    Title,
    /// The title's wherever the card changed a byte: bytes the title put
    /// into the copy and its reference while a value was published ahead
    /// (`Shadow::merge_under_writes`), which `title` no longer tells from
    /// the reference.
    Put,
}

/// The rule of the relay's merges now: [`Both::Title`] while a value is
/// published ahead (with `crate::fence::sent`), with the number of that
/// stretch; else [`Both::Card`]. Asked after title memory is read.
fn both_now() -> (Both, Option<u64>) {
    match crate::fence::sent::keeping() {
        Some(period) => (Both::Title, Some(period)),
        None => (Both::Card, None),
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `held`, and into `title` unless
/// the title changed it too (`title` differs from `held`) and `both` says
/// the title's stays; every other byte of both stays as it is, so a byte
/// the title wrote and the card did not keeps the title's value. Whether
/// `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8], both: Both) -> bool {
    merge_bytes(now, held, title, both, None)
}

/// Phase 4.8's A/B switch: `VICTORY_MERGE_RUNS_INLINE=0` collects the runs
/// kept as the title's with a second pass over the stretch (`both_runs`),
/// as before; unset or `1`, they come out of the merge's own loop. Same
/// runs either way ([`relay_tests::recorded_runs_are_the_runs_both_runs_finds`]).
pub(crate) fn merge_runs_inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_MERGE_RUNS_INLINE").is_some_and(|v| v == "0"))
}

/// [`merge_piece`], also recording into `runs` the runs of bytes this merge
/// keeps as the title's where the card changed them ([`both_runs`]'s bytes):
/// those where the card and the title both changed a byte to different
/// values. `runs` must be empty; it is filled only when `both` is not
/// [`Both::Card`], and is the same list [`both_runs`] gives, from the same
/// values the merge's own loop already has in hand.
fn merge_piece_runs(now: &[u8], held: &mut [u8], title: &mut [u8], both: Both, runs: &mut Vec<(usize, usize)>) -> bool {
    debug_assert!(runs.is_empty());
    merge_bytes(now, held, title, both, (both != Both::Card).then_some(runs))
}

fn merge_bytes(now: &[u8], held: &mut [u8], title: &mut [u8], both: Both, mut runs: Option<&mut Vec<(usize, usize)>>) -> bool {
    let n = now.len().min(held.len()).min(title.len());
    let (now, held, title) = (&now[..n], &mut held[..n], &mut title[..n]);
    let mut run_start = None;
    #[cfg(not(target_arch = "x86_64"))]
    let (at, changed) = (0, false);
    #[cfg(target_arch = "x86_64")]
    let (at, changed) = if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        let at = n / 32 * 32;
        // SAFETY: AVX2 was detected; these slices contain only whole vectors.
        let changed = unsafe {
            merge_avx2(&now[..at], &mut held[..at], &mut title[..at], both, runs.as_deref_mut(), &mut run_start)
        };
        (at, changed)
    } else {
        (0, false)
    };
    // Without a branch, as before: `keep` is all ones where the title's
    // byte stays though the card changed it.
    let (keep, put) = match both {
        Both::Card => (0u8, 0u8),
        Both::Title => (0xff, 0),
        Both::Put => (0xff, 0xff),
    };
    // Also handles the tail of a vectorized stretch. A run may already
    // be open when the tail begins.
    let mut differs = 0u8;
    for (i, ((n, h), t)) in now[at..].iter().zip(&mut held[at..]).zip(&mut title[at..]).enumerate() {
        let i = at + i;
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let titled = if *t != *h { 0xffu8 } else { 0 };
        if let Some(runs) = runs.as_deref_mut() {
            if wrote != 0 && *n != *t && (put != 0 || titled != 0) {
                run_start.get_or_insert(i);
            } else if let Some(start) = run_start.take() {
                runs.push((start, i - start));
            }
        }
        let titled = put | titled;
        let take = wrote & !(titled & keep);
        let merged = (*t & !take) | (*n & take);
        differs |= merged ^ *t;
        *t = merged;
        *h = *n;
    }
    if let (Some(runs), Some(start)) = (runs, run_start) {
        runs.push((start, n - start));
    }
    changed || differs != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn merge_avx2(
    now: &[u8],
    held: &mut [u8],
    title: &mut [u8],
    both: Both,
    mut runs: Option<&mut Vec<(usize, usize)>>,
    run_start: &mut Option<usize>,
) -> bool {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let all = _mm256_set1_epi8(-1);
    let (keep, put) = match both {
        Both::Card => (zero, zero),
        Both::Title => (all, zero),
        Both::Put => (zero, all),
    };
    let mut differs = zero;
    for (block, ((n, h), t)) in now.chunks_exact(32).zip(held.chunks_exact_mut(32)).zip(title.chunks_exact_mut(32)).enumerate() {
        // SAFETY: each chunk has 32 bytes and the loads/stores allow unaligned addresses.
        unsafe {
            let gpu = _mm256_loadu_si256(n.as_ptr().cast());
            let old = _mm256_loadu_si256(h.as_ptr().cast());
            let no_gpu_write = _mm256_cmpeq_epi8(gpu, old);
            if _mm256_movemask_epi8(no_gpu_write) == -1 {
                if let (Some(runs), Some(start)) = (runs.as_deref_mut(), run_start.take()) {
                    runs.push((start, block * 32 - start));
                }
                continue;
            }
            let cpu = _mm256_loadu_si256(t.as_ptr().cast());
            let preserve = _mm256_or_si256(put, _mm256_andnot_si256(_mm256_cmpeq_epi8(cpu, old), keep));
            let merged = _mm256_blendv_epi8(gpu, cpu, _mm256_or_si256(no_gpu_write, preserve));
            differs = _mm256_or_si256(differs, _mm256_xor_si256(merged, cpu));
            _mm256_storeu_si256(h.as_mut_ptr().cast(), gpu);
            _mm256_storeu_si256(t.as_mut_ptr().cast(), merged);

            if let Some(runs) = runs.as_deref_mut() {
                let equal = _mm256_or_si256(no_gpu_write, _mm256_cmpeq_epi8(cpu, gpu));
                let kept = _mm256_movemask_epi8(_mm256_andnot_si256(equal, preserve)) as u32;
                // Compare each lane to its predecessor (including the
                // previous vector's last lane). Only run edges need work.
                let mut edges = kept ^ ((kept << 1) | u32::from(run_start.is_some()));
                while edges != 0 {
                    let at = block * 32 + edges.trailing_zeros() as usize;
                    if let Some(start) = run_start.take() {
                        runs.push((start, at - start));
                    } else {
                        *run_start = Some(at);
                    }
                    edges &= edges - 1;
                }
            }
        }
    }
    _mm256_testz_si256(differs, differs) == 0
}

/// VIcky (`crate::fence::sent`; diagnostics, `VICTORY_FENCE_SENT_CHECK=1`):
/// before a relay merge that keeps the title's bytes ([`Both::Title`],
/// [`Both::Put`]: a value is published ahead), the bytes the card and the
/// title both changed ([`both_changed`]). These were put under the card's
/// before; they are kept as the title's now.
#[cfg(feature = "diagnostics")]
fn both_under_published(now: &[u8], held: &[u8], title: &[u8], both: Both) {
    if both == Both::Card || !crate::fence::sent::check() {
        return;
    }
    let n = both_changed(now, held, title, both == Both::Put);
    if n > 0 {
        crate::fence::pace::both_ahead(n as u64);
    }
}

/// [`both_under_published`]'s count: the bytes the card changed (`now`
/// differs from `held`) that the title changed too, to another value
/// (`title` differs from both). With `put` (the title's bytes put into the
/// copy, [`Both::Put`]) every byte the card changed to another value than
/// the title's.
#[cfg(any(test, feature = "diagnostics"))]
fn both_changed(now: &[u8], held: &[u8], title: &[u8], put: bool) -> usize {
    now.iter().zip(held).zip(title).filter(|&((n, h), t)| n != h && (put || t != h) && t != n).count()
}

/// VIcky (`crate::fence::sent`, "The bytes kept as the title's go up at the
/// landing"): [`both_changed`]'s bytes in runs, as (offset, bytes) in
/// order, asked before the merge. They are the bytes a merge under
/// [`Both::Title`] (or, with `put`, [`Both::Put`]) keeps as the title's
/// while the reference takes the card's: after it, `title` and `held`
/// differ there and nowhere else the card changed.
fn both_runs(now: &[u8], held: &[u8], title: &[u8], put: bool) -> Vec<(usize, usize)> {
    let n = now.len().min(held.len()).min(title.len());
    let kept = |i: usize| now[i] != held[i] && now[i] != title[i] && (put || title[i] != held[i]);
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Bytes the card did not change are passed over, 32 at a time
        // while they last.
        match first_difference(&now[i..n], &held[i..n]) {
            Some(d) => i += d,
            None => break,
        }
        if !kept(i) {
            i += 1;
            continue;
        }
        let first = i;
        while i < n && kept(i) {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// VIcky (`crate::fence::sent`): since the last frame-rate line, of the
/// relay's merges that put the bytes they kept as the title's up at once
/// ([`crate::fence::sent::put_up`]), for copies in the card's memory
/// (0..4) and in the PC's memory (4..8): runs put up, their bytes,
/// stretches whose runs were left to the next preparing (more than
/// [`crate::fence::sent::put_up_most`]), and those runs.
static PUT_UP: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// [`PUT_UP`], taken.
pub(crate) fn put_up_stats() -> [u64; 8] {
    std::array::from_fn(|i| PUT_UP[i].swap(0, Ordering::Relaxed))
}

/// The most runs a merged stretch of a copy in the card's memory (`card`)
/// or in the PC's memory puts up of the bytes it keeps as the title's: 0
/// if it puts none up ([`crate::fence::sent::put_up`]).
fn put_up_limit(card: bool) -> usize {
    let (cards, pcs) = crate::fence::sent::put_up();
    let on = if card { cards } else { pcs };
    if on { crate::fence::sent::put_up_most() } else { 0 }
}

/// Whether a merged stretch of a copy in the card's memory (`card`) or in
/// the PC's memory puts up its `runs` kept as the title's (`bytes` in all):
/// not more than `most`. Counted in [`PUT_UP`] either way.
fn put_up_counted(card: bool, runs: usize, bytes: usize, most: usize) -> bool {
    let i = if card { 0 } else { 4 };
    if runs > most {
        PUT_UP[i + 2].fetch_add(1, Ordering::Relaxed);
        PUT_UP[i + 3].fetch_add(runs as u64, Ordering::Relaxed);
        return false;
    }
    PUT_UP[i].fetch_add(runs as u64, Ordering::Relaxed);
    PUT_UP[i + 1].fetch_add(bytes as u64, Ordering::Relaxed);
    true
}

/// The 4-byte words of title memory a merged stretch at `address` takes a
/// byte of the card's in (`merged` differs from `read`, title memory as the
/// merge read it), in runs, as (offset, bytes): what a merge stores with
/// `VICTORY_FENCE_SENT_KEEP_TITLE=1` ([`crate::fence::sent::keep_exact`]).
/// No byte of a word outside them is stored, so a title write there that
/// lands between the merge's read and its store stays.
fn card_words(address: usize, read: &[u8], merged: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    word_runs(address, read, merged, |at, n| runs.push((at, n)));
    runs
}

/// VIcky (`crate::fence::sent`; diagnostics and tests): of a merged stretch
/// at `address` that title memory read `read` when the merge read it and
/// `again` right before its store, which stores `merged`'s bytes in
/// `stored` ((offset, bytes); all of it if none): the title bytes written
/// in between that the store puts something else over, as (those in words
/// the merge took nothing of the card's in: a title write put back to an
/// older value for nothing; those in words it took the card's bytes in: a
/// race on the word, the card's kept).
#[cfg(any(test, feature = "diagnostics"))]
fn stored_over(address: usize, read: &[u8], merged: &[u8], again: &[u8], stored: Option<&[(usize, usize)]>) -> (usize, usize) {
    let n = read.len().min(merged.len()).min(again.len());
    let whole = [(0, n)];
    let stored = stored.unwrap_or(&whole);
    // The words the merge took a byte of the card's in, byte by byte.
    let mut in_card = vec![false; n];
    for (at, len) in card_words(address, &read[..n], &merged[..n]) {
        in_card[at..at + len].fill(true);
    }
    let (mut title_only, mut late) = (0, 0);
    for &(at, len) in stored {
        for i in at..(at + len).min(n) {
            if again[i] == read[i] || again[i] == merged[i] {
                continue;
            }
            if in_card[i] {
                late += 1;
            } else {
                title_only += 1;
            }
        }
    }
    (title_only, late)
}

/// [`stored_over`] for a store about to be made, while a value is published
/// ahead (`VICTORY_FENCE_SENT_CHECK=1`): title memory is read once more.
#[cfg(feature = "diagnostics")]
fn store_check(address: usize, read: Option<&[u8]>, merged: &[u8], stored: Option<&[(usize, usize)]>) {
    let Some(read) = read else {
        return;
    };
    let mut again = vec![0u8; merged.len()];
    if !crate::host::read_into(address as *const u8, &mut again) {
        return;
    }
    let (title_only, late) = stored_over(address, read, merged, &again, stored);
    if title_only + late > 0 {
        crate::fence::pace::stored_ahead(title_only as u64, late as u64);
    }
}

/// Stores `merged` into title memory at `address`: all of it, or only the
/// runs `stored` ((offset, bytes) in order) if given.
fn write_back(address: usize, merged: &[u8], stored: Option<&[(usize, usize)]>) {
    match stored {
        None => crate::host::write_mapped(address as *mut u8, merged.as_ptr(), merged.len()),
        Some(runs) => {
            for &(at, n) in runs {
                crate::host::write_mapped((address + at) as *mut u8, merged[at..].as_ptr(), n);
            }
        }
    }
    // VIcky (`VICTORY_LOT4_PROBE`): P3's order of snapshots and landings,
    // and in P6's sampled frame, held no-access.
    #[cfg(feature = "diagnostics")]
    crate::lot4::wrote_back(address, merged.len());
}

/// The parts of offsets `[at, at + n)` of a copy that hold title bytes put
/// in while a value was published ahead in stretch `period` (`put`: from,
/// to, stretch; [`Shadow::merge_under_writes`]), as (offset, end) in order.
/// Notes of other stretches are dropped: a merge in a later one is of
/// flights sent after them.
fn put_in(put: &mut Vec<(usize, usize, u64)>, at: usize, n: usize, period: u64) -> Vec<(usize, usize)> {
    put.retain(|p| p.2 == period);
    let mut parts: Vec<(usize, usize)> =
        put.iter().filter(|p| p.0 < at + n && p.1 > at).map(|p| (p.0.max(at), p.1.min(at + n))).collect();
    parts.sort_unstable();
    // Notes that overlap (the same bytes put in twice) are one part.
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
    for (a, b) in parts {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    joined
}

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// The runs of 4-byte words of title memory (cut on its addresses;
/// `read` and `merged` are of the memory at `address`) that hold a byte in
/// which `merged` differs from `read`, as (offset, bytes) in order to
/// `put`. A shader stores words, so these are what the card wrote; every
/// other byte of `merged` is the title's as it was read.
fn word_runs(address: usize, read: &[u8], merged: &[u8], mut put: impl FnMut(usize, usize)) {
    let n = read.len().min(merged.len());
    let mut i = 0;
    while i < n {
        // Equal bytes are passed over, 32 at a time while they last.
        match first_difference(&read[i..n], &merged[i..n]) {
            Some(d) => i += d,
            None => break,
        }
        // From the word that holds this byte (or the stretch's first
        // byte) to the end of the last word in a row that holds one.
        let first = i - ((address + i) & 3).min(i);
        let mut end = first;
        while end < n {
            let word = (((address + end) | 3) + 1 - address).min(n);
            if read[end..word] == merged[end..word] {
                break;
            }
            end = word;
        }
        put(first, end - first);
        i = end;
    }
}

/// Whether the merges that write a stretch of title memory back
/// ([`Shadow::relay_merge`], [`Shadow::card_merge`],
/// [`Shadow::card_merge_relay`]) look, right before that write, for title
/// bytes it is about to put back to older values (`VICTORY_MERGE_RACE=1`;
/// off by default). Logging only: [`merge_race`].
fn merge_race_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_RACE").is_some_and(|v| v == "1"))
}

/// [`merge_race`]'s sums. Of frame `frame`, and in `total` since the
/// start: stretches written back, their bytes, title bytes put back to
/// older values, bytes the title and the card both changed, stretches with
/// either, the runs a write of the card's words alone makes
/// ([`word_runs`]) and their bytes. `said`: the frame's first stretches
/// with either. `quiet`: frames since the last line.
struct MergeRace {
    frame: u64,
    now: [u64; 7],
    said: Vec<String>,
    total: [u64; 7],
    quiet: u64,
}

static MERGE_RACE: Mutex<MergeRace> =
    Mutex::new(MergeRace { frame: 0, now: [0; 7], said: Vec::new(), total: [0; 7], quiet: 0 });

/// With [`merge_race_on`], right before a merge writes `merged` over title
/// memory at `address` (a stretch of the copy of the title buffer `copy`:
/// start and bytes): title memory is read once more and compared with
/// `read`, what the merge read of it before. A byte that changed in
/// between and that the write-back stores with its value as first read
/// (the card did not change it) is a title byte put back to an older
/// value; one the write-back stores with the card's byte is one both
/// changed. Only bytes the write-back stores are looked at. Summed per
/// frame; a line for every frame that has any, and one every 100 frames
/// whatever it holds, so that "none" is said, not assumed.
///
/// A lower bound: a title write that lands after this read (while the
/// write-back itself runs) is not seen, nor one that wrote a byte and then
/// its old value again. Costs one more read and two compares of every
/// stretch written back, on the thread that merges. `stored`: the runs the
/// write-back stores, if not all of the stretch
/// (`VICTORY_FENCE_SENT_KEEP_TITLE=1`).
fn merge_race(
    read: Option<&[u8]>,
    copy: (u64, u64),
    address: usize,
    merged: &[u8],
    stored: Option<&[(usize, usize)]>,
    which: &'static str,
) {
    if !merge_race_on() {
        return;
    }
    let Some(read) = read else {
        return;
    };
    let n = read.len().min(merged.len());
    let (read, merged) = (&read[..n], &merged[..n]);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    word_runs(address, read, merged, |off, len| runs.push((off, len)));
    let whole = [(0, n)];
    let looked: &[(usize, usize)] = stored.unwrap_or(&whole);
    let mut again = vec![0u8; n];
    let (mut put_back, mut both, mut first) = (0u64, 0u64, None);
    if crate::host::read_into(address as *const u8, &mut again) {
        for &(off, len) in looked {
            for i in off..off + len {
                if again[i] == read[i] || again[i] == merged[i] {
                    continue;
                }
                if merged[i] == read[i] {
                    put_back += 1;
                    first.get_or_insert(i);
                } else {
                    both += 1;
                }
            }
        }
    }
    let frame = crate::frame::current();
    let mut race = MERGE_RACE.lock().unwrap_or_else(|e| e.into_inner());
    if race.frame != frame {
        race.quiet += 1;
        if race.now[4] > 0 || race.quiet >= 100 {
            tracing::info!(
                frame = race.frame,
                stretches = race.now[0],
                stretch_bytes = race.now[1],
                put_back = race.now[2],
                both_changed = race.now[3],
                stretches_hit = race.now[4],
                word_runs = race.now[5],
                word_run_bytes = race.now[6],
                stretches_since_start = race.total[0],
                stretch_bytes_since_start = race.total[1],
                put_back_since_start = race.total[2],
                both_changed_since_start = race.total[3],
                stretches_hit_since_start = race.total[4],
                word_runs_since_start = race.total[5],
                word_run_bytes_since_start = race.total[6],
                first = ?race.said,
                "merge race: title bytes that changed between a merge's read of title memory and its write-back of what shaders wrote, in this frame (VICTORY_MERGE_RACE=1)"
            );
            race.quiet = 0;
        }
        race.frame = frame;
        race.now = [0; 7];
        race.said.clear();
    }
    let hit = u64::from(put_back + both > 0);
    let run_bytes: u64 = runs.iter().map(|r| r.1 as u64).sum();
    let add = [1, n as u64, put_back, both, hit, runs.len() as u64, run_bytes];
    for (i, v) in add.iter().enumerate() {
        race.now[i] += v;
        race.total[i] += v;
    }
    if hit > 0 && race.said.len() < 8 {
        race.said.push(format!(
            "{which}: copy {:#x}+{:#x} stretch {address:#x}+{n:#x}: {put_back} put back (first at {:#x}), {both} both changed",
            copy.0,
            copy.1,
            address + first.unwrap_or(0)
        ));
    }
}

#[cfg(test)]
mod notes_tests {
    use super::{DirtyNotes, SentNotes, joined, outside};

    /// Repeatable random numbers (xorshift) for the note sets.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x % n.max(1) as u64) as usize
        }
    }

    /// The notes as they were before the index: `Card::dirty` a plain list
    /// joined only with its last range, `Card::sent` a list of every range
    /// with its send, and the merge's skip a walk over both.
    #[derive(Default)]
    struct Walked {
        dirty: Vec<(usize, usize)>,
        sent: Vec<(usize, usize, u64)>,
    }

    impl Walked {
        /// As `Shadow::card_changed` did.
        fn changed(&mut self, from: usize, to: usize) {
            match self.dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => self.dirty.push((from, to)),
            }
        }

        /// As `card_dirty` did: what goes up.
        fn send(&mut self, fetched: u64, sent_as: u64) -> Vec<(usize, usize)> {
            let ranges = std::mem::take(&mut self.dirty);
            self.sent.retain(|s| s.2 > fetched);
            self.sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
            joined(ranges)
        }

        /// As `Shadow::card_merge_relay` did.
        fn skip(&self, at: usize, n: usize, after: u64) -> Vec<(usize, usize)> {
            self.dirty
                .iter()
                .copied()
                .chain(self.sent.iter().filter(|s| s.2 > after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        }
    }

    /// On random note sets shaped like the title's (runs of a few bytes a
    /// few bytes apart, with now and then a range out of order or a whole
    /// refresh over many pages), the indexed notes send up the same ranges
    /// and leave the same bytes out of every merge as the walk did.
    #[test]
    fn indexed_notes_leave_out_the_same_bytes_as_the_walk() {
        const SPAN: usize = 4 << 20;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut looked = 0u64;
        for _ in 0..60 {
            let mut walked = Walked::default();
            let (mut dirty, mut sent) = (DirtyNotes::default(), SentNotes::default());
            let (mut sent_as, mut fetched, mut cursor) = (0u64, 0u64, 0usize);
            for _ in 0..3000 {
                let (from, to) = match rng.below(20) {
                    // A dense page's runs: a few bytes, a few bytes on
                    // (touching now and then).
                    0..=11 => {
                        let from = cursor + rng.below(16);
                        (from, from + 1 + rng.below(6))
                    }
                    // Somewhere else, or back on a run already noted.
                    12 | 13 => {
                        let from = rng.below(SPAN);
                        (from, from + 1 + rng.below(64))
                    }
                    // A refresh over many pages.
                    14 => {
                        let from = rng.below(SPAN);
                        (from, from + 1 + rng.below(5 << 16))
                    }
                    15 => {
                        sent_as += 1;
                        let up = walked.send(fetched, sent_as);
                        sent.drop_up_to(fetched);
                        let ranges = dirty.take();
                        sent.note(sent_as, ranges.clone());
                        assert_eq!(ranges, up, "the same ranges go up");
                        continue;
                    }
                    16 => {
                        fetched = (fetched + rng.below(3) as u64).min(sent_as);
                        continue;
                    }
                    _ => {
                        let at = rng.below(SPAN);
                        let n = 1 + rng.below(1 << 16);
                        let after = rng.below(sent_as as usize + 1) as u64;
                        let mut skip = Vec::new();
                        dirty.overlapping(at, at + n, &mut skip);
                        sent.overlapping(after, at, at + n, &mut skip);
                        assert_eq!(outside(at, at + n, skip), outside(at, at + n, walked.skip(at, n, after)), "at {at:#x}+{n:#x} after {after}");
                        looked += 1;
                        continue;
                    }
                };
                let to = to.min(SPAN);
                if from >= to {
                    continue;
                }
                cursor = to;
                walked.changed(from, to);
                dirty.add(from, to);
            }
        }
        assert!(looked > 10_000);
    }

    /// Ranges noted in order stay in order and need no sorting; one noted
    /// before the last, or joined back over the one before, is put in order
    /// at the next look, as `joined` leaves ranges.
    #[test]
    fn dirty_notes_keep_order_and_join_as_before() {
        let mut dirty = DirtyNotes::default();
        dirty.add(0, 4);
        dirty.add(4, 6);
        dirty.add(10, 12);
        assert_eq!(dirty.ranges, [(0, 6), (10, 12)]);
        assert!(!dirty.unsorted);
        dirty.add(7, 8);
        assert!(dirty.unsorted);
        dirty.add(5, 20);
        let mut skip = Vec::new();
        dirty.overlapping(0, 100, &mut skip);
        assert_eq!(skip, [(0, 20)]);
        assert!(!dirty.unsorted);
        assert_eq!(dirty.take(), [(0, 20)]);
        assert!(dirty.ranges.is_empty());
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Both, Flights, both_changed, both_runs, card_words, changed_runs, merge_piece, merge_piece_runs, outside, put_in, stored_over};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title, Both::Card));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title, Both::Card));
        assert_eq!((title, held), (title1, held1));
    }

    /// VIcky (`crate::fence::sent`): the check's "both changed" are the
    /// bytes the card and the title both changed, to different values; a
    /// byte only the title changed is never among them. Bytes the title put
    /// into the copy count wherever the card changed them to another value.
    #[test]
    fn both_changed_are_bytes_the_card_and_the_title_changed_differently() {
        let held = [1u8, 2, 3, 4, 5, 6];
        let now = [1u8, 20, 30, 40, 5, 6]; // the card wrote bytes 1, 2, 3
        let title = [1u8, 2, 33, 40, 55, 6]; // the title wrote bytes 2, 3, 4
        // 2: both, to different values; 3: both, the same value; 1: the
        // card alone; 4: the title alone.
        assert_eq!(both_changed(&now, &held, &title, false), 1);
        assert_eq!(both_changed(&now, &held, &held, false), 0, "the title wrote nothing");
        assert_eq!(both_changed(&held, &held, &title, false), 0, "the card wrote nothing");
        // Put in (the reference holds the title's bytes): 1 and 2 differ
        // from the title's, 3 does not.
        assert_eq!(both_changed(&now, &held, &title, true), 2);
    }

    /// VIcky (`crate::fence::sent`): a byte only the title changed is kept
    /// and a byte only the card changed is taken, under either rule; a byte
    /// both changed is the card's under [`Both::Card`] and the title's under
    /// [`Both::Title`]; the reference takes the card's byte wherever the
    /// card changed one, so a later merge does not take it again. Under
    /// [`Both::Put`] (bytes the title put into the copy) the title's byte
    /// stays wherever the card changed one.
    #[test]
    fn each_byte_under_each_rule() {
        // 0: nobody; 1: the card alone; 2: the title alone; 3: both, to
        // different values; 4: both, to the same value.
        let held = [10u8, 11, 12, 13, 14];
        let now = [10u8, 21, 12, 23, 24];
        let title = [10u8, 11, 32, 33, 24];
        for (both, three) in [(Both::Card, 23u8), (Both::Title, 33)] {
            let (mut h, mut t) = (held, title);
            assert!(merge_piece(&now, &mut h, &mut t, both));
            assert_eq!(t[0], 10, "{both:?}: untouched");
            assert_eq!(t[1], 21, "{both:?}: the card's change is taken");
            assert_eq!(t[2], 32, "{both:?}: the title's change is kept");
            assert_eq!(t[3], three, "{both:?}: both changed");
            assert_eq!(t[4], 24, "{both:?}: both wrote the same value");
            assert_eq!(h, now, "{both:?}: the reference takes what the copy holds");
            // A later merge with nothing new changes nothing.
            let t1 = t;
            assert!(!merge_piece(&now, &mut h, &mut t, Both::Card), "{both:?}");
            assert_eq!(t, t1, "{both:?}: the title's byte is not taken back");
        }
        let (mut h, mut t) = (held, title);
        assert!(!merge_piece(&now, &mut h, &mut t, Both::Put), "nothing of the card's is taken");
        assert_eq!(t, title);
        assert_eq!(h, now);
    }

    /// VIcky (`crate::fence::sent`, "The bytes kept as the title's go up at
    /// the landing"): the runs a merge keeps as the title's are the bytes
    /// both changed, to different values. Left as they are, the reference
    /// holds the card's byte there and the next preparing's compare
    /// (`merge_under_writes`: title memory against the reference) finds
    /// them as title writes; put up (the reference takes the title's byte),
    /// it finds what it finds after a merge under the relay's rule: the
    /// bytes only the title changed, no more.
    #[test]
    fn bytes_kept_as_the_titles_and_put_up_leave_the_next_preparing_nothing_more() {
        // 0: nobody; 1: the card alone; 2: the title alone; 3: both, to
        // different values; 4: both, to the same value; 5, 6: both, to
        // different values; 7: the card alone.
        let held = [10u8, 11, 12, 13, 14, 15, 16, 17];
        let now = [10u8, 21, 12, 23, 24, 25, 26, 27];
        let title = [10u8, 11, 32, 33, 24, 35, 36, 17];
        // The relay's rule: the compare finds the title's own byte.
        let (mut h, mut t) = (held, title);
        merge_piece(&now, &mut h, &mut t, Both::Card);
        let after_card = changed_runs(&t, &h);
        assert_eq!(after_card, vec![(2, 1)]);
        let kept = both_runs(&now, &held, &title, false);
        assert_eq!(kept, vec![(3, 1), (5, 2)]);
        assert_eq!(kept.iter().map(|r| r.1).sum::<usize>(), both_changed(&now, &held, &title, false));
        let (mut h, mut t) = (held, title);
        assert!(merge_piece(&now, &mut h, &mut t, Both::Title));
        let merged = t;
        // Left as they are, the compare finds every kept byte as well.
        assert_eq!(changed_runs(&t, &h), vec![(2, 2), (5, 2)]);
        for &(r, m) in &kept {
            h[r..r + m].copy_from_slice(&t[r..r + m]);
        }
        assert_eq!(changed_runs(&t, &h), after_card, "nothing more than under the relay's rule");
        assert_eq!(t, merged, "title memory is as the merge made it");
        assert_eq!(&h[3..7], &[33, 24, 35, 36], "the reference holds the title's bytes");
        // Bytes the title put in (the reference holds them): kept wherever
        // the card changed one to another value; put up, nothing is left.
        let put = [10u8, 11, 12, 13];
        let now = [10u8, 21, 12, 13];
        let kept = both_runs(&now, &put, &put, true);
        assert_eq!(kept, vec![(1, 1)]);
        let (mut h, mut t) = (put, put);
        assert!(!merge_piece(&now, &mut h, &mut t, Both::Put));
        assert_eq!(changed_runs(&t, &h), vec![(1, 1)]);
        for &(r, m) in &kept {
            h[r..r + m].copy_from_slice(&t[r..r + m]);
        }
        assert!(changed_runs(&t, &h).is_empty());
        // Where the title wrote the card's value, nothing is kept.
        assert!(both_runs(&now, &held[..4], &now, false).is_empty(), "both wrote the same value");
    }

    /// VIcky (`crate::fence::sent`), a model of a copy in the PC's memory:
    /// flight F (the frame before's) is in the air; the frame-begin value is
    /// published; the title, told F is done, rewrites bytes F's shader
    /// writes (as on the console, after the card's writes) and others; F
    /// lands. The title's bytes stay and F's other bytes arrive; under the
    /// old rule the title's rewritten bytes were lost (what RT55b's check
    /// counted). A later flight that does not write them leaves them alone.
    #[test]
    fn a_title_write_after_the_publishing_survives_the_merge_of_the_frame_before() {
        const N: usize = 32;
        let base: Vec<u8> = (0..N as u32).map(|i| (i * 3) as u8).collect();
        let (mut copy, snap) = (base.clone(), base.clone());
        // F's shaders write 4..12 on the card.
        for at in 4..12 {
            copy[at] = 0xf0;
        }
        // Published: the title rewrites 8..10 (F's too) and 20 (its own).
        let mut title = base.clone();
        for at in [8usize, 9, 20] {
            title[at] = 0x77;
        }
        let land = |both: Both| {
            let (mut s, mut t) = (snap.clone(), title.clone());
            assert!(merge_piece(&copy, &mut s, &mut t, both));
            (s, t)
        };
        let (mut s, mut t) = land(Both::Title);
        for at in (4..8).chain(10..12) {
            assert_eq!(t[at], 0xf0, "F's byte at {at}");
        }
        assert_eq!((t[8], t[9], t[20]), (0x77, 0x77, 0x77), "the title wrote them after F, as it was told");
        assert_eq!(both_changed(&copy, &snap, &title, false), 2);
        // The old rule: the two bytes both changed went to the card's.
        let (_, old) = land(Both::Card);
        assert_eq!((old[8], old[9], old[20]), (0xf0, 0xf0, 0x77));
        // Flight G, later, writes 0..2 only, with no value ahead: the
        // title's bytes stay.
        for at in 0..2 {
            copy[at] = 0x99;
        }
        assert!(merge_piece(&copy, &mut s, &mut t, Both::Card));
        assert_eq!((t[0], t[1], t[8], t[9]), (0x99, 0x99, 0x77, 0x77));
    }

    /// VIcky (`crate::fence::sent`), a model of a copy in the PC's memory:
    /// while a value is ahead, a submission's preparing puts the title's
    /// rewritten byte into the copy and the snapshot
    /// (`merge_under_writes`); F's shader, still running, writes it again
    /// afterwards. `title` then equals the reference there, so only the
    /// note of the bytes put in ([`Both::Put`]) keeps the title's.
    #[test]
    fn a_title_byte_put_in_while_ahead_survives_a_later_shader_write() {
        let (mut copy, mut snap, mut title) = (vec![5u8; 16], vec![5u8; 16], vec![5u8; 16]);
        // Published; the title writes 3, and it is put in.
        title[3] = 0x77;
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        let put = vec![(3usize, 4usize)];
        // F's shader writes 2..5 afterwards.
        for at in 2..5 {
            copy[at] = 0xf0;
        }
        let merge = |rule_outside: Both, put: &[(usize, usize)]| {
            let (mut s, mut t) = (snap.clone(), title.clone());
            for (a, b) in outside(0, 16, put.to_vec()) {
                merge_piece(&copy[a..b], &mut s[a..b], &mut t[a..b], rule_outside);
            }
            for &(a, b) in put {
                merge_piece(&copy[a..b], &mut s[a..b], &mut t[a..b], Both::Put);
            }
            t
        };
        let t = merge(Both::Title, &put);
        assert_eq!((t[2], t[3], t[4]), (0xf0, 0x77, 0xf0), "the title's byte put in stays");
        // Without the note the title's byte looks like the reference's.
        let t = merge(Both::Title, &[]);
        assert_eq!(t[3], 0xf0);
    }

    /// VIcky (`crate::fence::sent`): the notes of title bytes put in hold
    /// for their stretch only, cut to the range merged and joined where
    /// they overlap.
    #[test]
    fn notes_of_bytes_put_in_hold_for_their_stretch_only() {
        let mut put = vec![(10, 20, 7), (15, 30, 7), (40, 50, 6), (60, 70, 7)];
        assert_eq!(put_in(&mut put, 12, 30, 7), vec![(12, 30)], "cut and joined");
        assert_eq!(put, vec![(10, 20, 7), (15, 30, 7), (60, 70, 7)], "the earlier stretch's note is dropped");
        assert_eq!(put_in(&mut put, 0, 100, 7), vec![(10, 30), (60, 70)]);
        assert_eq!(put_in(&mut put, 0, 100, 8), vec![], "a new stretch: none holds");
        assert!(put.is_empty());
    }

    /// VIcky (`crate::fence::sent`): the words a store with
    /// `VICTORY_FENCE_SENT_KEEP_TITLE=1` takes hold every byte the merge
    /// took from the card and no word without one, cut on title addresses.
    #[test]
    fn the_card_words_hold_every_card_byte_and_no_other_word() {
        let read: Vec<u8> = (0..40u32).map(|i| i as u8).collect();
        let mut merged = read.clone();
        for at in [1usize, 2, 9, 10, 11, 12, 30] {
            merged[at] ^= 0x80;
        }
        // The stretch starts 2 bytes into a word of title memory.
        let address = 0x1002;
        let runs = card_words(address, &read, &merged);
        // Words of title memory in the stretch's offsets: [0, 2), [2, 6),
        // [6, 10), [10, 14), ...; words in a row are one run.
        assert_eq!(runs, vec![(0, 14), (30, 4)]);
        for (at, (r, m)) in read.iter().zip(&merged).enumerate() {
            let held = runs.iter().any(|&(a, n)| a <= at && at < a + n);
            if r != m {
                assert!(held, "the card's byte at {at}");
            }
        }
        let bytes: usize = runs.iter().map(|r| r.1).sum();
        assert_eq!(bytes, 18, "four words and the stretch's first two bytes, nothing else");
        // Nothing the card changed: nothing to store.
        assert!(card_words(address, &read, &read).is_empty());
    }

    /// VIcky (`crate::fence::sent`): title writes made between a merge's
    /// read and its store, as the check counts them. A store of the whole
    /// stretch puts a title write in a word the card did not write back to
    /// the value read (title-only, lost); a store of the card's words only
    /// never does. In a word the card wrote, the card's byte goes over it
    /// either way (a race on the word).
    #[test]
    fn a_store_of_the_card_words_puts_no_title_only_write_back() {
        let address = 0x2000;
        let read = vec![0u8; 16];
        let mut merged = read.clone();
        merged[4] = 0xc0; // the card's byte, in word [4, 8)
        let mut again = read.clone();
        again[5] = 0x11; // the title, after the read: in the card's word
        again[12] = 0x22; // the title, after the read: a word of its own
        again[4] = 0xc0; // the title wrote the card's value: nothing lost
        assert_eq!(stored_over(address, &read, &merged, &again, None), (1, 1), "the whole stretch");
        let words = card_words(address, &read, &merged);
        assert_eq!(words, vec![(4, 4)]);
        assert_eq!(stored_over(address, &read, &merged, &again, Some(&words)), (0, 1), "the card's words");
        assert_eq!(stored_over(address, &read, &merged, &read, None), (0, 0), "nothing written in between");
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t, Both::Card));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t, Both::Card));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t, Both::Card));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t, Both::Card);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title, Both::Card);
        assert_eq!(wrong_title[30], base[30]);
    }

    /// Phase 4.8: the runs `merge_piece_runs` records are the runs
    /// `both_runs` finds, for every rule, on inputs where the card, the
    /// title and the reference differ in every combination. `both_runs`
    /// stays in the tree as the oracle this is checked against.
    #[test]
    fn recorded_runs_are_the_runs_both_runs_finds() {
        // Every byte position takes each of the relations (card changed or
        // not) x (title changed or not) x (title took the card's value or
        // a third one), so a predicate that differs anywhere is caught.
        const N: usize = 96;
        let base: Vec<u8> = (0..N as u32).map(|i| (i * 7 + 3) as u8).collect();
        for pattern in 0..6u8 {
            let now: Vec<u8> = (0..N as u32)
                .map(|i| {
                    let b = base[i as usize];
                    match (pattern, i % 6) {
                        (0, 0) => b ^ 0x11, // card wrote
                        (1, 1) => b ^ 0x22, // card wrote, title wrote the same
                        (2, 2) => b,         // card did not write
                        (3, 3) => b ^ 0x33, // card wrote, title wrote another
                        (4, 4) => b ^ 0x44,
                        (5, 5) => b,
                        _ => b,
                    }
                })
                .collect();
            let title: Vec<u8> = (0..N as u32)
                .map(|i| {
                    let b = base[i as usize];
                    match (pattern, i % 6) {
                        (1, 1) => b ^ 0x22, // the card's own value
                        (3, 3) => b ^ 0x55, // a third value
                        (4, 4) => b ^ 0x66,
                        (5, 5) => b ^ 0x77, // title wrote, card did not
                        _ => b,
                    }
                })
                .collect();
            for both in [Both::Card, Both::Title, Both::Put] {
                let mut held = base.clone();
                let mut t = title.clone();
                let mut runs = Vec::new();
                let differs = merge_piece_runs(&now, &mut held, &mut t, both, &mut runs);
                let oracle = if both == Both::Card {
                    Vec::new()
                } else {
                    both_runs(&now, &base, &title, both == Both::Put)
                };
                assert_eq!(runs, oracle, "pattern {pattern} {both:?}");
                let expected: Vec<_> = now.iter().zip(&base).zip(&title).map(|((&gpu, &old), &cpu)| {
                    if gpu != old && (both == Both::Card || (both == Both::Title && cpu == old)) { gpu } else { cpu }
                }).collect();
                assert_eq!(differs, expected != title, "pattern {pattern} {both:?}");
                assert_eq!(held, now, "pattern {pattern} {both:?}");
                assert_eq!(t, expected, "pattern {pattern} {both:?}");

                let (mut held, mut t) = (base.clone(), title.clone());
                assert_eq!(merge_piece(&now, &mut held, &mut t, both), differs, "pattern {pattern} {both:?}");
                assert_eq!(held, now, "pattern {pattern} {both:?}");
                assert_eq!(t, expected, "pattern {pattern} {both:?}");
            }
        }
    }

    #[test]
    fn recorded_runs_cross_vector_boundaries_and_close_at_the_end() {
        // Offset the slices, include a fully kept vector, and end in a
        // kept run. Prefixes exercise vector ends and partial tails.
        let base = [7u8; 132];
        let mut now = base;
        let mut title = base;
        for i in (2..4).chain(31..97).chain(98..131) {
            now[i] = 0xa0;
            title[i] = 0xb0;
        }
        for len in [0, 30, 31, 32, 33, 63, 64, 65, 95, 96, 97, 98, 128, 130] {
            let range = 1..1 + len;
            let mut held = base;
            let mut t = title;
            let mut runs = Vec::new();
            assert!(!merge_piece_runs(&now[range.clone()], &mut held[range.clone()], &mut t[range.clone()], Both::Title, &mut runs));
            assert_eq!(runs, both_runs(&now[range.clone()], &base[range.clone()], &title[range.clone()], false), "length {len}");
            assert_eq!(&held[range.clone()], &now[range], "length {len}");
            assert_eq!(held[1 + len..], base[1 + len..], "length {len}");
            assert_eq!(t, title, "length {len}");
        }
    }
}

/// Title memory the title asked for with a read-only GPU protection
/// (`PAGE_GRAPHICS_READONLY`, `_EXECUTE` or `_EXECUTE_READ`, and neither
/// `PAGE_GRAPHICS_READWRITE` nor `_EXECUTE_READWRITE`), as sorted, disjoint
/// `[start, end)` intervals ([`title_memory_gpu_readonly`]).
static GPU_READONLY: std::sync::RwLock<Vec<(u64, u64)>> = std::sync::RwLock::new(Vec::new());

/// The lowest start and highest end in [`GPU_READONLY`] (both 0 when empty).
static GPU_READONLY_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn gpu_readonly_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(lo, _)), Some(&(_, hi))) => (lo, hi),
        _ => (0, 0),
    };
    GPU_READONLY_BOUNDS[0].store(lo, Ordering::Relaxed);
    GPU_READONLY_BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// Whether what shaders are declared to write leaves out title memory with a
/// read-only GPU protection (`VICTORY_GPU_RO_SKIP=1`; off by default). Not
/// with [`gpu_ro_check`], which keeps whole ranges to check them.
pub(crate) fn gpu_ro_skip() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !gpu_ro_check() && std::env::var_os("VICTORY_GPU_RO_SKIP").is_some_and(|v| v == "1")
    });
    *ON
}

/// Whether the compare of copies in the card's memory warns of changed
/// pieces in title memory with a read-only GPU protection
/// (`VICTORY_GPU_RO_CHECK=1`; off by default) and logs candidate RO overlap MB/frame.
pub(crate) fn gpu_ro_check() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_GPU_RO_CHECK").is_some_and(|v| v == "1"));
    *ON
}

/// Whether GPU protections the title asks for are noted at all.
pub fn gpu_readonly_noted() -> bool {
    gpu_ro_skip() || gpu_ro_check()
}

/// `VICTORY_GPU_RO_GUARD` (on by default whenever [`gpu_ro_skip`] is on; `0`
/// turns it off): one declared range in [`GUARD_EVERY`] touching read-only
/// memory is kept whole, and a changed piece wholly inside read-only memory
/// turns the skip off for the rest of the run.
pub(crate) fn gpu_ro_guard() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        gpu_ro_skip() && std::env::var_os("VICTORY_GPU_RO_GUARD").is_none_or(|v| v != "0")
    });
    *ON
}

const GUARD_EVERY: u64 = 64;
static GUARD_TRIPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since start: [seen, kept_whole, trips, straddles].
pub(crate) static GUARD_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn gpu_ro_guard_straddle() {
    GUARD_STATS[3].fetch_add(1, Ordering::Relaxed);
}

fn gpu_ro_skip_now() -> bool {
    gpu_ro_skip() && !GUARD_TRIPPED.load(Ordering::Relaxed)
}

pub(crate) fn gpu_ro_looked_at() -> bool {
    gpu_ro_check() || gpu_ro_guard() && !GUARD_TRIPPED.load(Ordering::Relaxed)
}

pub(crate) fn gpu_ro_guard_trip() -> bool {
    if gpu_ro_check() || !gpu_ro_guard() {
        return false;
    }
    let first = !GUARD_TRIPPED.swap(true, Ordering::Relaxed);
    if first {
        GUARD_STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    first
}

fn guard_picks(seen: u64) -> bool {
    seen.is_multiple_of(GUARD_EVERY)
}

fn guard_keeps_whole() -> bool {
    if !gpu_ro_guard() {
        return false;
    }
    let seen = GUARD_STATS[0].fetch_add(1, Ordering::Relaxed);
    let keep = guard_picks(seen);
    if keep {
        GUARD_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    keep
}

/// Bytes shaders were declared to write that [`gpu_ro_skip`] left out since the last meter line.
pub(crate) static GPU_RO_LEFT: AtomicU64 = AtomicU64::new(0);
/// With `VICTORY_GPU_RO_CHECK=1`, since the last meter line: [ro_bytes_seen, ro_ranges_seen, changed_pieces].
pub(crate) static GPU_RO_CHECK_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title asked for `[at, at + len)` with a read-only GPU protection.
pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    if len == 0 || !gpu_readonly_noted() {
        return;
    }
    let Some(end) = (at as u64).checked_add(len as u64) else {
        return;
    };
    let (mut from, mut to) = (at as u64, end);
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut merged = Vec::with_capacity(all.len() + 1);
    let mut placed = false;
    for &(a, b) in all.iter() {
        if b < from {
            merged.push((a, b));
        } else if a > to {
            if !placed {
                merged.push((from, to));
                placed = true;
            }
            merged.push((a, b));
        } else {
            from = from.min(a);
            to = to.max(b);
        }
    }
    if !placed {
        merged.push((from, to));
    }
    *all = merged;
    gpu_readonly_bounds(&all);
    let n = all.len();
    drop(all);
    static NOTED: AtomicU64 = AtomicU64::new(0);
    let times = NOTED.fetch_add(1, Ordering::Relaxed) + 1;
    if times.is_power_of_two() {
        tracing::info!(
            "title memory with a read-only GPU protection noted {times} times, last {at:#x}+{len:#x}; {n} regions now"
        );
    }
}

/// The title asked for `[at, at + len)` with a writable GPU protection (or let it go).
pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if len == 0 || !gpu_readonly_noted() {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(all.len() + 1);
    for &(a, b) in all.iter() {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    *all = next;
    gpu_readonly_bounds(&all);
}

/// The title let go of `[at, at + len)` (`len == 0`: exact start at `at`).
pub fn gpu_readonly_freed(at: usize, len: usize) {
    if !gpu_readonly_noted() {
        return;
    }
    let start = at as u64;
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start {
        return;
    }
    if len != 0 {
        title_memory_gpu_writable(at, len);
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let before = all.len();
    all.retain(|&(a, _)| a != start);
    if all.len() != before {
        gpu_readonly_bounds(&all);
    }
}

/// Whether `[start, start + len)` overlaps title memory with a read-only GPU protection.
pub(crate) fn overlaps_gpu_readonly(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return false;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i).is_some_and(|&(a, _)| a < end)
}

/// Whether all of `[start, start + len)` lies inside read-only GPU intervals.
pub(crate) fn within_gpu_readonly(start: u64, len: u64) -> bool {
    gpu_writable_parts(start, len).is_some_and(|parts| parts.is_empty())
}

/// The parts of `[start, start + len)` shaders may write (`None`: no RO overlap).
fn gpu_writable_parts(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return None;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let mut i = all.partition_point(|&(_, b)| b <= start);
    if all.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        if a > cursor {
            out.push((cursor, a));
        }
        cursor = cursor.max(b.min(end));
        if cursor >= end {
            break;
        }
        i += 1;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some(out)
}

#[cfg(test)]
mod gpu_readonly_tests {
    use super::{
        GPU_READONLY, GUARD_EVERY, gpu_readonly_bounds, gpu_writable_parts, guard_picks,
        overlaps_gpu_readonly, within_gpu_readonly,
    };

    #[test]
    fn read_only_parts_are_cut_out_and_guard_samples_every_64th() {
        let base = 0x7e20_0000_0000u64;
        {
            let mut all = GPU_READONLY.write().unwrap();
            all.push((base + 0x2_0000, base + 0x5_0000));
            all.sort_unstable();
            gpu_readonly_bounds(&all);
        }
        assert_eq!(gpu_writable_parts(base + 0x3_0000, 0x1_0000), Some(vec![]));
        assert_eq!(
            gpu_writable_parts(base, 0x8_0000),
            Some(vec![(base, base + 0x2_0000), (base + 0x5_0000, base + 0x8_0000)])
        );
        assert_eq!(gpu_writable_parts(base, 0x4_0000), Some(vec![(base, base + 0x2_0000)]));
        assert_eq!(gpu_writable_parts(base, 0x2_0000), None);
        assert_eq!(gpu_writable_parts(base + 0x5_0000, 0x3_0000), None);
        assert!(within_gpu_readonly(base + 0x2_0000, 0x3_0000));
        assert!(!within_gpu_readonly(base + 0x1_8000, 0x1_0000));
        assert!(overlaps_gpu_readonly(base + 0x1_8000, 0x1_0000));
        assert!(!overlaps_gpu_readonly(base + 0x5_0000, 0x1000));
        let mut all = GPU_READONLY.write().unwrap();
        all.retain(|&(a, _)| a != base + 0x2_0000);
        gpu_readonly_bounds(&all);

        let kept: Vec<u64> = (0..256).filter(|&n| guard_picks(n)).collect();
        assert_eq!(kept, vec![0, 64, 128, 192]);
        assert_eq!(GUARD_EVERY, 64);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    if sized_most().is_some() {
        return sized_take(n);
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Returns a snapshot buffer to the pool: at most 8 kept, the largest, and
/// of those the largest one and the next ones up to `KEPT` bytes in all.
fn give_back(v: Vec<u8>) {
    if crate::entrymem::holding() {
        return;
    }
    if let Some(most) = sized_most() {
        sized_give(v, most);
        return;
    }
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    pool.truncate(8);
    let (mut seen, mut total) = (0, 0usize);
    pool.retain(|v| {
        seen += 1;
        total = total.saturating_add(v.capacity());
        seen == 1 || total <= KEPT
    });
}

/// Lets go of the snapshot buffers kept for reuse, plain and sized
/// (`VICTORY_ENTRY_TRIM`, under memory pressure at world entry: the
/// structure builder's writes leave up to 1.4 GB of them, run 24). Their
/// bytes.
pub(crate) fn let_go_spare(include_sized: bool) -> u64 {
    let (bytes, taken_pool, taken_sized) = {
        let mut bytes = 0u64;
        let taken_pool = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            bytes += pool.iter().map(|v| v.capacity() as u64).sum::<u64>();
            std::mem::take(&mut *pool)
        };
        let taken_sized = if include_sized {
            let mut sized = SIZED.lock().unwrap_or_else(|e| e.into_inner());
            bytes += sized.1 as u64;
            sized.1 = 0;
            std::mem::take(&mut sized.0)
        } else {
            std::collections::BTreeMap::new()
        };
        (bytes, taken_pool, taken_sized)
    };
    if !taken_pool.is_empty() || !taken_sized.is_empty() {
        crate::reaper::dispose_away((taken_pool, taken_sized), |_| {});
    }
    bytes
}

/// `VICTORY_BACK_JOIN=<bytes>`: when shader writes are put back into title
/// memory, runs of the GPU's bytes no further apart than that are written
/// with one kernel call, the gap between them included (title bytes read
/// a moment before). 0 or unset: each run alone, as upstream #2009 wants.
///
/// Why: each run is one `NtWriteVirtualMemory`. Structure-builder output
/// changes a few bytes here and there in each node, so a 64 KiB piece can
/// hold hundreds of runs: putting back 341 pieces took 248 ms a frame on
/// an RTX 4080 (0.73 ms a piece).
///
/// shortcut: a title write landing in a gap between the read and the write
/// (microseconds) is overwritten with the byte read before it. The gaps are
/// at most this many bytes, and only between bytes the GPU wrote.
fn back_join() -> usize {
    static JOIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *JOIN.get_or_init(|| {
        std::env::var("VICTORY_BACK_JOIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// Of putting shader writes back, since the last frame-rate line: pieces
/// looked at, runs of GPU bytes, kernel writes; microseconds reading title
/// memory and merging, opening guards (`watch::writing`), writing.
/// Then, of the relay's merges ([`Shadow::relay_merge`]): stretches
/// written and microseconds in all.
static BACK_PUT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `VICTORY_REFRESH_STAMP=1`: a refresh of a copy's range that the
/// journal answered alone (the range lies in one asked ahead) is noted with
/// the asking's number; a refresh of a range inside it under the same
/// number returns at once. While the number holds, no write can be noted
/// in such a range: a write of ours moves the number (`watch::wrote`), and
/// a range asked ahead is not asked again until the asking ends. Off by
/// default.
fn stamp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_STAMP").is_some_and(|v| v == "1"))
}

/// Refreshes [`stamp_on`] returned at once, and their bytes.
static STAMP_SKIPS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// `VICTORY_SNAPSHOT_POOL_MB`: snapshot buffers kept for reuse by their
/// size, up to that many megabytes in all; unset, the pool above (eight
/// buffers, 512 MB).
///
/// Why: with shaders that store through title memory by address, a list
/// takes snapshots of hundreds of 4 MiB windows. The pool above keeps the
/// eight largest buffers, so those are made anew each time and every page
/// of them faults in and is zeroed (4.17 million page faults a frame,
/// 16 GB of snapshots, 2.7 s of kernel time on the submitting thread with
/// the structure builder on, RTX 4080).
fn sized_most() -> Option<usize> {
    static MOST: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SNAPSHOT_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
    })
}

/// Snapshot buffers kept by capacity ([`sized_most`]), and their bytes.
static SIZED: Mutex<(BTreeMap<usize, Vec<Vec<u8>>>, usize)> = Mutex::new((BTreeMap::new(), 0));

/// Of the sized pool: reuses, buffers made anew, buffers let go for want
/// of room (since the start).
static SIZED_COUNTS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// An empty buffer with room for `n` bytes: the smallest kept one that
/// holds `n` and is at most four times as large, else a new one.
fn sized_take(n: usize) -> Vec<u8> {
    let most = n.saturating_mul(4).max(1 << 20);
    let mut v = {
        let mut sized = SIZED.lock().unwrap_or_else(|e| e.into_inner());
        let (map, bytes) = &mut *sized;
        let found = map.range_mut(n..=most).find(|(_, list)| !list.is_empty()).map(|(&cap, list)| (cap, list.pop()));
        match found {
            Some((cap, Some(v))) => {
                *bytes -= v.capacity();
                if map.get(&cap).is_some_and(Vec::is_empty) {
                    map.remove(&cap);
                }
                SIZED_COUNTS[0].fetch_add(1, Ordering::Relaxed);
                v
            }
            _ => {
                SIZED_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                Vec::with_capacity(n)
            }
        }
    };
    v.clear();
    v
}

/// Keeps `v` for reuse if the pool has room under `most` bytes.
fn sized_give(v: Vec<u8>, most: usize) {
    let cap = v.capacity();
    if cap == 0 || crate::entrymem::holding() {
        return;
    }
    let mut sized = SIZED.lock().unwrap_or_else(|e| e.into_inner());
    let (map, bytes) = &mut *sized;
    if *bytes + cap > most {
        drop(sized);
        SIZED_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return;
    }
    *bytes += cap;
    map.entry(cap).or_default().push(v);
}


/// The sized pool's buffers and bytes now.
fn sized_held() -> (u64, u64) {
    let sized = SIZED.lock().unwrap_or_else(|e| e.into_inner());
    (sized.0.values().map(|l| l.len() as u64).sum::<u64>(), sized.1 as u64)
}

#[cfg(test)]
mod sized_pool_tests {
    use super::*;

    // Sizes no other test asks for: the pool is the process's.
    #[test]
    fn a_kept_buffer_is_taken_again_for_a_snapshot_it_holds() {
        let v = Vec::<u8>::with_capacity((5 << 20) + 4096);
        let cap = v.capacity();
        sized_give(v, usize::MAX);
        let w = sized_take((5 << 20) + 100);
        assert_eq!(w.capacity(), cap);
        assert!(w.is_empty());
    }

    #[test]
    fn a_buffer_over_four_times_the_ask_is_not_taken() {
        let v = Vec::<u8>::with_capacity((97 << 20) + 8192);
        sized_give(v, usize::MAX);
        let w = sized_take((3 << 20) + 300);
        assert!(w.capacity() < 97 << 20);
        // The big one is still there for a big ask.
        let big = sized_take((90 << 20) + 1);
        assert!(big.capacity() >= (97 << 20) + 8192);
    }

    #[test]
    fn nothing_is_kept_over_the_most() {
        let cap = (7 << 20) + 12288;
        let let_go = SIZED_COUNTS[2].load(Ordering::Relaxed);
        sized_give(Vec::<u8>::with_capacity(cap), 0);
        assert!(SIZED_COUNTS[2].load(Ordering::Relaxed) > let_go);
        assert!(!SIZED.lock().unwrap().0.keys().any(|&c| c >= cap && c < cap + 4096));
    }
}

/// For the memory line: the sized pool's buffers and bytes, and its
/// reuses, buffers made anew and buffers let go since the start.
pub(crate) fn sized_pool() -> Option<[u64; 5]> {
    sized_most()?;
    let (buffers, bytes) = sized_held();
    Some([
        buffers,
        bytes,
        SIZED_COUNTS[0].load(Ordering::Relaxed),
        SIZED_COUNTS[1].load(Ordering::Relaxed),
        SIZED_COUNTS[2].load(Ordering::Relaxed),
    ])
}

fn refresh_check_on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"));
    *ON
}

const NOT_WATCHED: u8 = 2;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if len >= DIFF_CHUNK && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available and the common prefix has equal lengths.
        return unsafe { difference_avx2::<false>(&a[..len], &b[..len]) };
    }
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if len >= DIFF_CHUNK && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available and the common prefix has equal lengths.
        return unsafe { difference_avx2::<true>(&a[..len], &b[..len]) };
    }
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Search from either end, normally checking 128 equal bytes with one
/// mask extraction. Only a block with a difference needs a lane index.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn difference_avx2<const REVERSE: bool>(a: &[u8], b: &[u8]) -> Option<usize> {
    use std::arch::x86_64::*;

    const BLOCK: usize = 4 * DIFF_CHUNK;
    let len = a.len();
    debug_assert_eq!(len, b.len());
    let edge = |mask: u32| {
        if REVERSE { DIFF_CHUNK - 1 - mask.leading_zeros() as usize } else { mask.trailing_zeros() as usize }
    };
    let mut consumed = 0;
    while len - consumed >= BLOCK {
        let at = if REVERSE { len - consumed - BLOCK } else { consumed };
        // SAFETY: all four unaligned loads from each slice fit in the block.
        let equal = unsafe {
            let (a, b) = (a.as_ptr().add(at), b.as_ptr().add(at));
            let compare = |i: usize| _mm256_cmpeq_epi8(_mm256_loadu_si256(a.add(i).cast()), _mm256_loadu_si256(b.add(i).cast()));
            [compare(0), compare(32), compare(64), compare(96)]
        };
        let all = _mm256_and_si256(_mm256_and_si256(equal[0], equal[1]), _mm256_and_si256(equal[2], equal[3]));
        if _mm256_movemask_epi8(all) != -1 {
            for i in 0..equal.len() {
                let lane = if REVERSE { equal.len() - 1 - i } else { i };
                let mask = !(_mm256_movemask_epi8(equal[lane]) as u32);
                if mask != 0 {
                    return Some(at + lane * DIFF_CHUNK + edge(mask));
                }
            }
        }
        consumed += BLOCK;
    }
    while len - consumed >= DIFF_CHUNK {
        let at = if REVERSE { len - consumed - DIFF_CHUNK } else { consumed };
        // SAFETY: there are at least 32 bytes from `at` in both slices.
        let equal = unsafe {
            _mm256_cmpeq_epi8(_mm256_loadu_si256(a.as_ptr().add(at).cast()), _mm256_loadu_si256(b.as_ptr().add(at).cast()))
        };
        let mask = !(_mm256_movemask_epi8(equal) as u32);
        if mask != 0 {
            return Some(at + edge(mask));
        }
        consumed += DIFF_CHUNK;
    }
    if REVERSE {
        a[..len - consumed].iter().zip(&b[..len - consumed]).rposition(|(x, y)| x != y)
    } else {
        a[consumed..].iter().zip(&b[consumed..]).position(|(x, y)| x != y).map(|i| consumed + i)
    }
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..130u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97, 127, 128, 129] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }

    #[test]
    fn full_equal_blocks_are_skipped_from_both_ends() {
        let a = [0u8; 421];
        let mut b = [0u8; 422];
        // A full equal group at either end, with unaligned starts and
        // more than one differing vector in the group that follows.
        for i in [129, 162, 286] {
            b[2 + i] = 1;
        }
        assert_eq!(first_difference(&a[1..], &b[2..]), Some(129));
        assert_eq!(last_difference(&a[1..], &b[2..]), Some(286));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
    /// VIcky (`VICTORY_SUBMIT_LANES`, `crate::host::lanes`): work no caller of
    /// [`wide`] waits for, taken by the kept threads only when `jobs` is empty
    /// (locked inside `jobs`' lock, never around it).
    later: Mutex<std::collections::VecDeque<Job>>,
    /// VIcky (`VICTORY_WIDE_FIRST`, [`widefirst`]): the submitting thread's
    /// jobs, taken by the kept threads before `jobs` (locked inside `jobs`'
    /// lock, or alone, never around it).
    first: Mutex<std::collections::VecDeque<Job>>,
}

/// The next job for a kept thread, `jobs` (the shared queue) held: VIcky
/// (with `VICTORY_WIDE_FIRST` set, `first_set`) the submitting thread's
/// first, then the shared queue's, then the work nobody waits for.
fn take_next(workers: &Workers, jobs: &mut std::collections::VecDeque<Job>, first_set: bool) -> Option<Job> {
    if first_set && let Some(job) = workers.first.lock().unwrap_or_else(|e| e.into_inner()).pop_front() {
        return Some(job);
    }
    if let Some(job) = jobs.pop_front() {
        return Some(job);
    }
    workers.later.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        later: Mutex::new(std::collections::VecDeque::new()),
        first: Mutex::new(std::collections::VecDeque::new()),
    });
    STARTED.call_once(|| {
        let n = kept_threads();
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                let workers = WORKERS.get().expect("made above");
                if std::env::var_os("VICTORY_WIDE_FAST_CORES").is_none_or(|v| v != "0") {
                    crate::framelog::keep_on_fast_cores("victory-wide");
                }
                // VIcky (`VICTORY_HELPER_PRIORITY`, `crate::helpers`).
                let mut priority = crate::helpers::Priority::new();
                loop {
                    priority.keep();
                    let job = {
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            // VIcky (`VICTORY_WIDE_THREADS=alt`): a thread
                            // past the phase's count takes nothing.
                            if !crate::helpers::wide_active(i) {
                                jobs = workers
                                    .more
                                    .wait_timeout(jobs, std::time::Duration::from_millis(50))
                                    .unwrap_or_else(|e| e.into_inner())
                                    .0;
                                continue;
                            }
                            // (VIcky, `VICTORY_WIDE_FIRST`: the submitting
                            // thread's first.)
                            if let Some(job) = take_next(workers, &mut jobs, widefirst::set()) {
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            });
        }
    });
    workers
}

/// The threads kept for [`wide`]: a quarter of the logical processors, 2
/// to 6 (VIcky, `VICTORY_WIDE_THREADS`, `crate::helpers`: or three eighths,
/// 2 to 8, or as many as it says).
fn kept_threads() -> usize {
    crate::helpers::wide_kept()
}

/// The threads [`wide_run`] runs its jobs on: the kept ones and the
/// caller's (with `VICTORY_WIDE_THREADS=alt`, ours).
pub(crate) fn wide_threads() -> usize {
    crate::helpers::wide_sized() + 1
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    wide_traced(jobs, #[cfg(feature = "diagnostics")] None);
}

fn wide_traced(jobs: Vec<Job>, #[cfg(feature = "diagnostics")] trace: Option<&straggler::Trace>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        #[cfg(feature = "diagnostics")]
        if let Some(trace) = trace {
            trace.complete(std::time::Instant::now());
        }
        return;
    }
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    // VIcky (`VICTORY_WIDE_FIRST`, structural lever 3, [`widefirst`]): the
    // submitting thread's jobs ahead of everyone's, and only its own run by
    // it while it waits; its time here timed whatever the switch.
    let on_submitting = widefirst::submitting();
    let first = on_submitting && widefirst::first_now();
    let jobs_in = jobs.len();
    #[cfg(feature = "diagnostics")]
    let enqueue_began = std::time::Instant::now();
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        // (Inside the shared queue's lock: no kept thread misses the word.)
        let mut firsts = first.then(|| workers.first.lock().unwrap_or_else(|e| e.into_inner()));
        for job in jobs {
            let left = left.clone();
            let job: Job = Box::new(move || {
                job();
                if on_submitting {
                    widefirst::own();
                }
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            });
            match firsts.as_mut() {
                Some(firsts) => firsts.push_back(job),
                None => queue.push_back(job),
            }
        }
    }
    workers.more.notify_all();
    let timing = widefirst::Timing::begin(on_submitting, jobs_in);
    #[cfg(feature = "diagnostics")]
    timing.enqueued(enqueue_began.elapsed().as_nanos() as u64);
    loop {
        let queue = if first { &workers.first } else { &workers.jobs };
        let job = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => {
                #[cfg(feature = "diagnostics")]
                let began = std::time::Instant::now();
                timing.run(job);
                #[cfg(feature = "diagnostics")]
                timing.job_took(began.elapsed().as_nanos() as u64);
            }
            None => break,
        }
    }
    // 3g: the tail -- from the moment this thread has nothing left to take, to
    // the last job finishing on another thread. It is the part of the join that
    // no amount of self-work can shorten.
    #[cfg(feature = "diagnostics")]
    let tail_began = std::time::Instant::now();
    timing.stand(|| {
        let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
        while *n > 0 {
            n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
        }
    });
    #[cfg(feature = "diagnostics")]
    {
        timing.tail(tail_began.elapsed().as_nanos() as u64);
        // 3g: hand the call's longest job to the line and clear this thread's slot, so the
        // next call measures its own straggler rather than inheriting this one.
        timing.end_call();
        if let Some(trace) = trace {
            trace.complete(tail_began);
        }
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// A frontwide join with its own jobs' timestamps, not the rest of the pool's.
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_run_traced(jobs: Vec<Job>, trace: &straggler::Trace) {
    wide_traced(jobs, Some(trace));
}

/// VIcky (`VICTORY_SUBMIT_LANES`, `crate::host::lanes`): `jobs` for the kept
/// threads, after their shared work; no caller of [`wide`] waits for them. The
/// caller comes for them itself (each job runs once, whoever takes it first).
pub(crate) fn wide_later(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    if jobs.is_empty() {
        return;
    }
    let workers = workers();
    // Under the shared queue's lock: no kept thread misses the word.
    let _shared = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
    workers.later.lock().unwrap_or_else(|e| e.into_inner()).extend(jobs);
    workers.more.notify_all();
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 256 << 10;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    // VIcky (`VICTORY_LOT4_PROBE`, P3): before title memory takes the
    // shaders' bytes, sampled blocks of the snapshots against it.
    #[cfg(feature = "diagnostics")]
    crate::lot4::landed(work);
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

#[inline]
fn slices_differ(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected; lengths checked equal.
        return unsafe { slices_differ_avx2(a, b) };
    }
    a != b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn slices_differ_avx2(a: &[u8], b: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let n = a.len();
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0usize;
    while i + 128 <= n {
        // SAFETY: AVX2 is enabled for this function, `a.len() == b.len() == n`, and `i + 128 <= n`, so all four 32-byte unaligned loads from `ap` and `bp` are in bounds.
        unsafe {
            let x0 = _mm256_xor_si256(_mm256_loadu_si256(ap.add(i).cast()), _mm256_loadu_si256(bp.add(i).cast()));
            let x1 = _mm256_xor_si256(_mm256_loadu_si256(ap.add(i + 32).cast()), _mm256_loadu_si256(bp.add(i + 32).cast()));
            let x2 = _mm256_xor_si256(_mm256_loadu_si256(ap.add(i + 64).cast()), _mm256_loadu_si256(bp.add(i + 64).cast()));
            let x3 = _mm256_xor_si256(_mm256_loadu_si256(ap.add(i + 96).cast()), _mm256_loadu_si256(bp.add(i + 96).cast()));
            let any = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
            if _mm256_testz_si256(any, any) == 0 {
                return true;
            }
        }
        i += 128;
    }
    while i + 32 <= n {
        // SAFETY: AVX2 is enabled for this function, `a.len() == b.len() == n`, and `i + 32 <= n`, so both 32-byte unaligned loads are in bounds.
        unsafe {
            let x = _mm256_xor_si256(_mm256_loadu_si256(ap.add(i).cast()), _mm256_loadu_si256(bp.add(i).cast()));
            if _mm256_testz_si256(x, x) == 0 {
                return true;
            }
        }
        i += 32;
    }
    a[i..] != b[i..]
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if slices_differ(now, old) {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
    {
        let b: Vec<f64> = BACK_PUT.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if b[0] > 0.0 || b[6] > 0.0 {
            tracing::info!(
                relay_stretches = b[6],
                relay_ms = b[7] / 1000.0,
                pieces = b[0],
                runs = b[1],
                writes = b[2],
                read_merge_ms = b[3] / 1000.0,
                open_ms = b[4] / 1000.0,
                write_ms = b[5] / 1000.0,
                join = back_join(),
                "putting shader writes back, per frame"
            );
        }
    }
    if stamp_on() {
        let (n, bytes) = (STAMP_SKIPS[0].swap(0, Ordering::Relaxed), STAMP_SKIPS[1].swap(0, Ordering::Relaxed));
        tracing::info!(
            refreshes = n as f64 / frames,
            mb = bytes as f64 / frames / (1 << 20) as f64,
            "refreshes skipped per frame: checked already under the asking that stands (VICTORY_REFRESH_STAMP)"
        );
    }
    if let Some([buffers, bytes, reused, made, let_go]) = sized_pool() {
        tracing::info!(
            buffers,
            mb = bytes >> 20,
            reused,
            made,
            let_go,
            cap_mb = sized_most().unwrap_or(0) >> 20,
            "snapshot pool (VICTORY_SNAPSHOT_POOL_MB), since the start"
        );
    }
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes; then the times it said
/// the flights must be settled, by why: the copy is not write-watched
/// ([`MERGED_UNWATCHED`]), the journal could not say what was written, a
/// copy in the PC's memory had no snapshot, a page of a copy in the card's
/// memory had more changed runs than were left (`VICTORY_MERGE_RUNS`);
/// and, summed over those last, the runs the page wanted and those left.
static MERGED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// [`MERGED`]'s first count of settles asked for, by why: not watched, the
/// journal, no snapshot, over the cap (with the runs wanted and left after
/// it).
const MERGED_UNWATCHED: usize = 3;
const MERGED_JOURNAL: usize = 4;
const MERGED_NO_SNAPSHOT: usize = 5;
const MERGED_OVER: usize = 6;

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 9] {
    std::array::from_fn(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics ([`Shadow::over_cap_said`]): pages over the runs left since
/// the start.
#[cfg(feature = "diagnostics")]
static OVER_CAP_TRIPS: AtomicU64 = AtomicU64::new(0);

/// Diagnostics ([`Shadow::over_cap_said`]), since the last frame-rate
/// line, per copy (its number): where it starts, its length, its pages over
/// the runs left and the runs they wanted.
#[cfg(feature = "diagnostics")]
static OVER_CAP_BY_COPY: Mutex<BTreeMap<u64, (u64, u64, u64, u64)>> = Mutex::new(BTreeMap::new());

/// Diagnostics, for the frame-rate line: the three copies with the most
/// pages over the runs left ([`Shadow::over_cap_said`]) since the last one,
/// per frame. Nothing if none.
#[cfg(feature = "diagnostics")]
pub(crate) fn over_cap_line(frames: f64) {
    let all = std::mem::take(&mut *OVER_CAP_BY_COPY.lock().unwrap_or_else(|e| e.into_inner()));
    if all.is_empty() {
        return;
    }
    let mut most: Vec<(u64, (u64, u64, u64, u64))> = all.into_iter().collect();
    let count = most.len();
    most.sort_by_key(|m| (std::cmp::Reverse(m.1.2), m.0));
    let most: Vec<String> = most
        .iter()
        .take(3)
        .map(|(id, (start, len, trips, wanted))| {
            format!(
                "copy {id} at {start:#x}+{len:#x}: {:.2} ({:.0} runs wanted each time)",
                *trips as f64 / frames,
                *wanted as f64 / (*trips).max(1) as f64
            )
        })
        .collect();
    tracing::info!(
        "card copies' pages over the runs left (VICTORY_MERGE_RUNS) per frame, by copy, the most of {count}: {}",
        most.join("; ")
    );
}

/// Diagnostics: the three commonest of `values`, as "value x times", the
/// most first.
#[cfg(feature = "diagnostics")]
fn commonest(values: impl Iterator<Item = usize>) -> String {
    let mut counts: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
    for v in values {
        *counts.entry(v).or_default() += 1;
    }
    let mut counts: Vec<(usize, u64)> = counts.into_iter().collect();
    counts.sort_by_key(|c| (std::cmp::Reverse(c.1), c.0));
    let shown: Vec<String> = counts.iter().take(3).map(|c| format!("{} x{}", c.0, c.1)).collect();
    if shown.is_empty() { "none".into() } else { shown.join(", ") }
}

/// Diagnostics: bytes as hexadecimal pairs.
#[cfg(feature = "diagnostics")]
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// `runs` (in order) with those a gap of `gap` bytes or fewer apart made
/// one run, the gap's bytes included.
fn joined_over(runs: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if gap == 0 || runs.len() < 2 {
        return runs;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (at, n) in runs {
        match out.last_mut() {
            Some(last) if at - (last.0 + last.1) <= gap => last.1 = at + n - last.0,
            _ => out.push((at, n)),
        }
    }
    out
}

/// The gap, in bytes, over which the title bytes put into a copy in the
/// card's memory under flights' shader writes are joined into one run
/// (`VICTORY_MERGE_GAP`, 0 to 64; 0 by default: only the bytes the title
/// changed go up, as before).
///
/// Run 219: the title rewrites some hundred pages of its big buffer a
/// frame while flights that may write that buffer are in the air, and
/// byte by byte the new content differs from the old in 38,000 runs a
/// frame (equal bytes in between, mostly zeros), far over the 512 runs a
/// submission may send, so the flights were settled twice a frame, 50 ms
/// of the submitting thread. Joined over small gaps the same pages are a
/// few runs.
///
/// What it gives up: a gap byte is equal in title memory and on the CPU
/// side of the copy, and goes up with its run. If a flight in the air
/// wrote exactly that byte on the card (a shader store within `gap` bytes
/// between two bytes the title changed in the same frame), the store is
/// overwritten with the old value, and no compare finds it. Exact (0) is
/// the default for that reason.
fn merge_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_MERGE_GAP").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(0, |n| n.min(64)))
}

/// The runs [`Shadow::merge_under_writes`] puts into a page of a copy in
/// the card's memory, each a copy of its own on the queue: where title
/// memory (`title`) differs from the CPU's side (`held`), joined over
/// [`merge_gap`].
fn under_runs(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    joined_over(changed_runs(title, held), merge_gap())
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    each_changed_run(now, was, |at, n| runs.push((at, n)));
    runs
}

/// Calls `f(offset, bytes)` for each run of [`changed_runs`], in order.
///
/// VIcky (profile PF5b, D2): 64 bytes at a time. The block's bytes are
/// compared as wide words ([`differing`]: on x86_64, four 16-byte compares),
/// which gives a mask with a bit per byte that differs, and the runs are the
/// mask's edges, found with `trailing_zeros`; a run open at a block's end
/// goes on into the next. The bytes after the last whole block are
/// compared in a block of their own padded with equal bytes. The loop
/// before compared equal stretches eight bytes at a time but each run, and
/// the bytes around it, one by one: `changed_runs` was 4.9 ms a frame of
/// the submitting thread in PF5b (about 400 pages of 64 KiB looked at,
/// 13,500 runs of 14 bytes put in, and the dense pages' runs counted).
/// Word-at-a-time scans that start each load where the last
/// `trailing_zeros` pointed were slower than the byte loop on short runs:
/// every load waited for the one before; here the loads of a page do not.
/// Same runs (`changed_runs_match_the_byte_scan_*`); timed in
/// `changed_runs_bench`.
#[inline]
fn each_changed_run(now: &[u8], was: &[u8], mut f: impl FnMut(usize, usize)) {
    let n = now.len().min(was.len());
    let (now, was) = (&now[..n], &was[..n]);
    // A run open at the end of the block before: where it started.
    let mut open: Option<usize> = None;
    let mut i = 0;
    while let (Some(a), Some(b)) = (now[i..].first_chunk::<64>(), was[i..].first_chunk::<64>()) {
        let mask = differing(a, b);
        if mask != 0 || open.is_some() {
            run_edges(i, mask, &mut open, &mut f);
        }
        i += 64;
    }
    if i < n {
        let (mut a, mut b) = ([0u8; 64], [0u8; 64]);
        a[..n - i].copy_from_slice(&now[i..]);
        b[..n - i].copy_from_slice(&was[i..]);
        run_edges(i, differing(&a, &b), &mut open, &mut f);
    }
    // A run to the very end (of a length a multiple of 64).
    if let Some(start) = open {
        f(start, n - start);
    }
}

/// [`each_changed_run`] in the block at offset `at` whose byte `k` differs
/// where bit `k` of `mask` is set; `open`: where a run open at the block's
/// start started, and after, where one open at its end did.
#[inline(always)]
fn run_edges(at: usize, mask: u64, open: &mut Option<usize>, f: &mut impl FnMut(usize, usize)) {
    // The bits below `from` are done (always under 64).
    let mut from = 0u32;
    loop {
        if let Some(start) = *open {
            let equal = !mask & (u64::MAX << from);
            if equal == 0 {
                return;
            }
            let end = equal.trailing_zeros();
            f(start, at + end as usize - start);
            *open = None;
            from = end;
        }
        let unequal = mask & (u64::MAX << from);
        if unequal == 0 {
            return;
        }
        let start = unequal.trailing_zeros();
        *open = Some(at + start as usize);
        from = start;
    }
}

/// Bit `k` set where byte `k` of `a` and `b` differ: four 16-byte compares
/// (SSE2, which every x86_64 processor has).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn differing(a: &[u8; 64], b: &[u8; 64]) -> u64 {
    use std::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
    let mut mask = 0u64;
    for k in 0..4 {
        // SAFETY: the 16 bytes at 16 k (k < 4) of two 64-byte arrays, read
        // unaligned; SSE2 is part of x86_64.
        let equal = unsafe {
            let x = _mm_loadu_si128(a.as_ptr().add(16 * k).cast());
            let y = _mm_loadu_si128(b.as_ptr().add(16 * k).cast());
            _mm_movemask_epi8(_mm_cmpeq_epi8(x, y)) as u32 as u64
        };
        mask |= (!equal & 0xffff) << (16 * k);
    }
    mask
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn differing(a: &[u8; 64], b: &[u8; 64]) -> u64 {
    differing_by_words(a, b)
}

/// [`differing`] eight bytes at a time, in plain words (where there is no
/// SSE2; the tests hold the two against each other).
#[cfg(any(test, not(target_arch = "x86_64")))]
#[inline(always)]
fn differing_by_words(a: &[u8; 64], b: &[u8; 64]) -> u64 {
    const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    const HIGH: u64 = !LOW7;
    let mut mask = 0u64;
    for (k, (x, y)) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0).enumerate() {
        let x = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
        // Per byte, the high bit set where the byte is not 0: its low seven
        // bits plus 0x7f carry into it unless they are all 0 (never out of
        // the byte: at most 0xfe), and its own high bit is or-ed in.
        let unequal = (((x & LOW7) + LOW7) | x) & HIGH;
        // Those eight bits gathered into the top byte, byte j's at bit j
        // (each product's bit lands alone: no carries).
        mask |= ((unequal >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * k);
    }
    mask
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }

    /// The runs as a byte-by-byte scan finds them: the reference for
    /// [`changed_runs`], which finds them eight bytes at a time.
    fn runs_byte_by_byte(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        let n = now.len().min(was.len());
        let mut runs = Vec::new();
        let mut i = 0;
        while i < n {
            if now[i] == was[i] {
                i += 1;
                continue;
            }
            let first = i;
            while i < n && now[i] != was[i] {
                i += 1;
            }
            runs.push((first, i - first));
        }
        runs
    }

    /// A little generator of the test's own (no crate for it).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    /// The bytes a change xors in: the low bit, the high bit, all bits and
    /// the others, so that the word's test for a byte of 0 meets each.
    const FLIPS: [u8; 6] = [0x01, 0x80, 0xff, 0x7f, 0x40, 0xfe];

    /// One run of every length at every place, in slices of every length
    /// from 0 to 40 and of 63 to 65, 127 to 129, 192 and 200 bytes (one to
    /// three blocks of 64, and a padded rest), with both sides at each of
    /// the eight alignments in memory (`now` at `a`, `was` at another); and
    /// two runs with every gap of 1 to 70 bytes between them, the first
    /// starting at every place of a block: the same runs as the byte scan.
    #[test]
    fn changed_runs_match_the_byte_scan_at_every_alignment() {
        let base: Vec<u8> = (0..256u32).map(|i| (i * 13 + 5) as u8).collect();
        let lengths = (0..=40usize).chain([63, 64, 65, 127, 128, 129, 192, 200]);
        for len in lengths {
            for a in 0..8usize {
                let b = (a * 5 + 3) % 8;
                let mut was_buffer = vec![0u8; len + 16];
                was_buffer[b..b + len].copy_from_slice(&base[..len]);
                let was = &was_buffer[b..b + len];
                let mut now_buffer = vec![0u8; len + 16];
                // No change.
                now_buffer[a..a + len].copy_from_slice(was);
                assert!(changed_runs(&now_buffer[a..a + len], was).is_empty(), "{len} {a}");
                // (The longest slices at two alignments: the runs' places
                // in their blocks are what matters there.)
                if len > 64 && a % 4 != 1 {
                    continue;
                }
                for start in 0..len {
                    for k in 1..=len - start {
                        now_buffer[a..a + len].copy_from_slice(was);
                        for (j, byte) in now_buffer[a + start..a + start + k].iter_mut().enumerate() {
                            *byte ^= FLIPS[(start + j + k) % FLIPS.len()];
                        }
                        let now = &now_buffer[a..a + len];
                        let runs = changed_runs(now, was);
                        assert_eq!(runs, [(start, k)], "len {len}, alignment {a}/{b}, run {start}+{k}");
                        assert_eq!(runs, runs_byte_by_byte(now, was));
                    }
                }
            }
        }
        // Two runs, every gap.
        let len = 200;
        let was = &base[..len];
        for first in 0..64 {
            for k1 in [1, 3, 9] {
                for gap in 1..=70 {
                    for k2 in [1, 5, 64] {
                        let second = first + k1 + gap;
                        if second + k2 > len {
                            continue;
                        }
                        let mut now = was.to_vec();
                        for at in (first..first + k1).chain(second..second + k2) {
                            now[at] ^= FLIPS[at % FLIPS.len()];
                        }
                        let runs = changed_runs(&now, was);
                        assert_eq!(runs, [(first, k1), (second, k2)], "{first}+{k1}, gap {gap}, +{k2}");
                        for g in [0, gap - 1, gap, gap + 1] {
                            let joined = super::joined_over(runs.clone(), g);
                            assert_eq!(joined.len(), if gap <= g { 1 } else { 2 }, "gap {gap} joined over {g}");
                        }
                    }
                }
            }
        }
    }

    /// The masks of a block's differing bytes: SSE2's (on x86_64) and the
    /// plain words' agree, for every byte alone with every kind of change
    /// and at random.
    #[test]
    fn block_masks_agree() {
        let mut rng = Lcg(99);
        let was: [u8; 64] = std::array::from_fn(|_| rng.next() as u8);
        assert_eq!(super::differing(&was, &was), 0);
        assert_eq!(super::differing_by_words(&was, &was), 0);
        for at in 0..64 {
            for flip in FLIPS {
                let mut now = was;
                now[at] ^= flip;
                assert_eq!(super::differing(&now, &was), 1 << at, "{at} {flip:#x}");
                assert_eq!(super::differing_by_words(&now, &was), 1 << at, "{at} {flip:#x}");
            }
        }
        for _ in 0..20_000 {
            let mut now = was;
            let mut wanted = 0u64;
            for (at, byte) in now.iter_mut().enumerate() {
                if rng.next() % 3 == 0 {
                    *byte ^= FLIPS[(rng.next() % FLIPS.len() as u64) as usize];
                    wanted |= 1 << at;
                }
            }
            assert_eq!(super::differing(&now, &was), wanted);
            assert_eq!(super::differing_by_words(&now, &was), wanted);
        }
    }

    /// Changes at random, from every fourth byte to one in 64, in slices of
    /// every length from 0 to 200 at every pair of alignments, and whole
    /// 64 KiB pages: the same runs as the byte scan.
    #[test]
    fn changed_runs_match_the_byte_scan_at_random() {
        let mut rng = Lcg(0x5eed);
        let base: Vec<u8> = (0..(64usize << 10) + 16).map(|_| rng.next() as u8).collect();
        let check = |now: &[u8], was: &[u8], what: &str| {
            let runs = changed_runs(now, was);
            let wanted = runs_byte_by_byte(now, was);
            assert_eq!(runs, wanted, "{what}");
        };
        for one_in in [2u64, 4, 16, 64] {
            for len in 0..=200usize {
                for a in 0..8usize {
                    for b in 0..8usize {
                        let was = &base[b..b + len];
                        let mut now_buffer = vec![0u8; len + 8];
                        now_buffer[a..a + len].copy_from_slice(was);
                        for i in 0..len {
                            if rng.next() % one_in == 0 {
                                now_buffer[a + i] ^= FLIPS[(rng.next() % FLIPS.len() as u64) as usize];
                            }
                        }
                        check(&now_buffer[a..a + len], was, &format!("1 in {one_in}, len {len}, alignment {a}/{b}"));
                    }
                }
            }
            // A whole page, both sides off the word's alignment.
            let len = 64usize << 10;
            let was = &base[3..3 + len];
            let mut now_buffer = vec![0u8; len + 8];
            now_buffer[5..5 + len].copy_from_slice(was);
            for i in 0..len {
                if rng.next() % one_in == 0 {
                    now_buffer[5 + i] ^= FLIPS[(rng.next() % FLIPS.len() as u64) as usize];
                }
            }
            check(&now_buffer[5..5 + len], was, &format!("1 in {one_in}, a whole page"));
        }
        // Sides of two lengths: only the common length is compared.
        assert_eq!(changed_runs(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[1, 0, 3]), [(1, 1)]);
        assert_eq!(changed_runs(&[1, 0, 3], &[1, 2, 3, 4, 5, 6, 7, 8, 9]), [(1, 1)]);
        // All differ.
        assert_eq!(changed_runs(&[0xffu8; 23], &[0u8; 23]), [(0, 23)]);
    }

    /// Micro-benchmark (`cargo test -p victory-gpu --release changed_runs_bench -- --ignored --nocapture`):
    /// the byte scan of before (equal stretches eight bytes at a time, each
    /// run byte by byte) against [`changed_runs`], on 64 KiB pages with runs
    /// of 14 bytes about every 100 (PF5b's shape), of 1-3 bytes every 7 to
    /// 11 (RT66d's dense table), and with no change; ns a page and MB/s.
    #[test]
    #[ignore = "a benchmark: run alone, with --nocapture"]
    fn changed_runs_bench() {
        fn before(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
            let n = now.len().min(was.len());
            let mut runs = Vec::new();
            let mut i = 0;
            while i < n {
                while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
                    i += 8;
                }
                while i < n && now[i] == was[i] {
                    i += 1;
                }
                if i >= n {
                    break;
                }
                let first = i;
                while i < n && now[i] != was[i] {
                    i += 1;
                }
                runs.push((first, i - first));
            }
            runs
        }
        let mut rng = Lcg(7);
        let len = 64usize << 10;
        let was: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        let shaped = |every: (u64, u64), run: (u64, u64), rng: &mut Lcg| {
            let mut now = was.clone();
            let mut i = (rng.next() % every.1) as usize;
            while i < len {
                let n = (run.0 + rng.next() % (run.1 - run.0 + 1)) as usize;
                for b in &mut now[i..(i + n).min(len)] {
                    *b ^= 0x5a;
                }
                i += n + (every.0 + rng.next() % (every.1 - every.0 + 1)) as usize;
            }
            now
        };
        let cases = [
            ("runs of 14 bytes about every 100", shaped((60, 140), (10, 18), &mut rng)),
            ("runs of 1-3 bytes every 7-11", shaped((4, 8), (1, 3), &mut rng)),
            ("no change", was.clone()),
        ];
        for (what, now) in &cases {
            assert_eq!(before(now, &was), changed_runs(now, &was));
            let time = |f: &dyn Fn() -> usize| {
                let rounds = 400;
                let started = std::time::Instant::now();
                let mut sink = 0;
                for _ in 0..rounds {
                    sink += f();
                }
                std::hint::black_box(sink);
                started.elapsed().as_nanos() as f64 / rounds as f64
            };
            let old = time(&|| before(std::hint::black_box(now), &was).len());
            let new = time(&|| changed_runs(std::hint::black_box(now), &was).len());
            let runs = changed_runs(now, &was).len();
            println!(
                "changed_runs bench, 64 KiB page, {what} ({runs} runs): before {old:.0} ns ({:.0} MB/s), now {new:.0} ns ({:.0} MB/s, \
                 {:.1}x)",
                len as f64 / old * 1e3,
                len as f64 / new * 1e3,
                old / new
            );
        }
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Tests (VIcky, structural stages 4 and 5): copies of plain memory with
/// their buffers on the software adapter, for the modules that spread
/// copies' work over the wide threads.
#[cfg(test)]
impl Shadow {
    /// A copy of `[start, start + len)` held at `side` (as many bytes), its
    /// buffer on the software adapter (64 KiB, never touched by what is
    /// tested); `None` without that adapter. The memory is not
    /// write-watched: an update copies its range whole.
    pub(crate) fn on_warp(side: *mut u8, start: usize, len: usize) -> Option<Shadow> {
        Some(Shadow::new(warp_buffer()?, side, 0, start as u64, len as u64))
    }
}

/// Tests (VIcky, structural stages 4 and 5): a plain 64 KiB buffer on the
/// software adapter (a copy's `buffer`, a card's `staging`); `None` without
/// that adapter.
#[cfg(test)]
pub(crate) fn warp_buffer() -> Option<ID3D12Resource> {
    {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let device = device?;
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64 << 10,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .ok()?;
            buffer
        }
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        crate::census::copy_gone(self.id, self.start, self.len);
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there when submissions are sent ahead.
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }

    /// The guarded-hole split zeroes the two absent blocks and reads the
    /// committed island, rather than asking the sparse reader to rediscover
    /// the holes through failing kernel calls.
    #[test]
    fn stale_copy_zeroes_proven_holes_and_reads_the_island() {
        use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
        use windows::core::Interface;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: a fresh source reservation, only its middle block mapped,
        // and a separate ordinary host destination.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        // SAFETY: `[p + PAGE, p + 2 * PAGE)` lies inside the `3 * PAGE` reservation `p` just returned by `VirtualAlloc`.
        assert_eq!(unsafe { VirtualAlloc((p + PAGE) as *mut _, PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize, p + PAGE);
        // SAFETY: the middle page `[p + PAGE, p + 2 * PAGE)` was committed read-write above.
        unsafe { ((p + PAGE + 37) as *mut u8).write(0x91) };
        let mut destination = vec![0xccu8; 3 * PAGE];
        // A non-null aligned opaque COM handle is enough: this copy never
        // invokes it, and it is deliberately forgotten with the shadow below.
        let mut opaque = [0usize; 1];
        // SAFETY: `opaque` is non-null and pointer-aligned; `resource` is never dereferenced as a COM vtable and `shadow` is `mem::forget`ten below so `Release` never runs.
        let resource = unsafe { ID3D12Resource::from_raw(opaque.as_mut_ptr().cast()) };
        let shadow = Shadow::new(resource, destination.as_mut_ptr(), 0, p as u64, (3 * PAGE) as u64);
        let copied = shadow.copy_stale(
            p,
            p + 3 * PAGE,
            7,
            &[(p / PAGE + 1, 7)],
            &[(p, p + PAGE), (p + 2 * PAGE, p + 3 * PAGE)],
            #[cfg(feature = "diagnostics")]
            None,
        );
        assert_eq!(copied, 3 * PAGE);
        assert!(destination[..PAGE].iter().all(|&b| b == 0));
        assert_eq!(destination[PAGE + 37], 0x91);
        assert!(destination[2 * PAGE..].iter().all(|&b| b == 0));
        assert!(destination[PAGE + 37 + 1..2 * PAGE].iter().all(|&b| b == 0));
        // SAFETY: `p` is the base address of the `VirtualAlloc` reservation above, which is not accessed after this point (`shadow` is forgotten on the next line).
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        std::mem::forget(shadow);
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// VIcky (`crate::descriptor::left`'s line): windows made since the start
/// whose window (start, length) was let go before ([`GONE_WINDOWS`]).
static REMADE: AtomicU64 = AtomicU64::new(0);

/// VIcky: the windows (start, length) let go and not made again since, for
/// [`REMADE`]; forgotten all at once past [`GONE_MOST`].
static GONE_WINDOWS: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);

/// What [`GONE_WINDOWS`] holds at most.
const GONE_MOST: usize = 1 << 16;

/// VIcky: a window `key` was made; counted in [`REMADE`] if it was let go
/// before.
fn window_made(key: (u64, u64)) {
    let mut gone = GONE_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
    if gone.as_mut().is_some_and(|gone| gone.remove(&key)) {
        REMADE.fetch_add(1, Ordering::Relaxed);
    }
}

/// VIcky (`crate::descriptor::left`'s line): the window copies let go and
/// made again (of a window let go before) since the start.
pub(crate) fn window_churn() -> [u64; 2] {
    [LET_GO[0].load(Ordering::Relaxed), REMADE.load(Ordering::Relaxed)]
}

/// VIcky (`VICTORY_TABLE_BOUND`, diagnostics): of the window copies alive
/// (each once, under however many keys), those held by a list not yet reset
/// or another holder of the copy (a comparison) besides the table of windows
/// and the pass's kept ranges; of the others, those held only by descriptor
/// slots (a slot keeps the buffer it views), only by the kept ranges of the
/// pass over buffer views, by both, and by neither (let go once idle,
/// [`let_go_idle`]). `kept`: the copies the kept ranges name, one entry per
/// range, sorted (`crate::draw::heap_pass::kept_copies`). Stage 2 lets go of
/// the slots and the kept ranges of the tables' slots; a copy held only by
/// those may then be let go and made again.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_holders(kept: &[usize]) -> [u64; 6] {
    let loose = LOOSE.read(false);
    let mut keys: std::collections::HashMap<usize, (usize, &Arc<Shadow>)> = std::collections::HashMap::new();
    for s in loose.values() {
        keys.entry(Arc::as_ptr(s) as usize).or_insert((0, s)).0 += 1;
    }
    let mut out = [0u64; 6];
    for (&at, &(under, s)) in &keys {
        let in_ranges = kept.partition_point(|&p| p <= at) - kept.partition_point(|&p| p < at);
        let others = Arc::strong_count(s).saturating_sub(under + in_ranges);
        let slots = crate::host::references(&s.buffer) > 1;
        out[0] += 1;
        let class = match (others > 0, slots, in_ranges > 0) {
            (true, _, _) => 1,
            (false, true, false) => 2,
            (false, false, true) => 3,
            (false, true, true) => 4,
            (false, false, false) => 5,
        };
        out[class] += 1;
    }
    out
}

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read(false);
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read(false);
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

#[cfg(test)]
thread_local! {
    /// Tests (VIcky, the holds of `crate::descriptor::left`): with `Some`,
    /// [`let_go_idle`] on this thread looks at the copy of that number alone
    /// and takes it as idle whatever its time (the other conditions stay).
    pub(crate) static TEST_IDLE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    let is_idle = |s: &Arc<Shadow>| -> bool {
        #[cfg(test)]
        if let Some(id) = TEST_IDLE.get() {
            return s.id == id && Arc::strong_count(s) == 1 && crate::host::references(&s.buffer) == 1;
        }
        Arc::strong_count(s) == 1
            && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
            && crate::host::references(&s.buffer) == 1
    };
    // Pre-scan candidates under a shared read lock first so sweeps with zero
    // idle windows (~85% of 1 Hz ticks) never starve behind 16-stripe write
    // lock acquisition.
    let candidates: Vec<(u64, u64)> = {
        let map = LOOSE.read(false);
        if map.is_empty() {
            return;
        }
        map.iter().filter(|(_, s)| is_idle(s)).map(|(key, _)| *key).collect()
    };
    if candidates.is_empty() {
        return;
    }
    let gone: Vec<Arc<Shadow>> = {
        // Re-verify under the exclusive lock so no copy handed out between the
        // read pre-scan and the write lock is removed.
        let mut map = LOOSE.write(stripes_set());
        bump_map_epoch();
        let idle: Vec<(u64, u64)> = candidates
            .into_iter()
            .filter(|key| map.get(key).is_some_and(is_idle))
            .collect();
        if !idle.is_empty() {
            let mut gone = GONE_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
            let gone = gone.get_or_insert_with(Default::default);
            if gone.len() + idle.len() > GONE_MOST {
                gone.clear();
            }
            gone.extend(idle.iter().copied());
        }
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read(false);
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = match sized_pool() {
        Some([buffers, bytes, ..]) => (buffers, bytes),
        None => {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
        }
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The copy as `crate::census` names it.
    pub(crate) fn census(&self) -> crate::census::Which {
        crate::census::Which {
            id: self.id,
            start: self.start,
            len: self.len,
            window: self.window,
        }
    }

    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = self.refresh_len(address, len);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes [`Shadow::refresh`] brings up to date for `len` bytes at
    /// `address`: no further than the copy's end.
    pub(crate) fn refresh_len(&self, address: u64, len: u64) -> u64 {
        len.min(self.start + self.len - address)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        crate::census::copy_made(start, len);
        Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            #[cfg(feature = "diagnostics")]
            refreshed_bytes: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            put_ahead: Mutex::default(),
            kept: Mutex::default(),
            stamp: Mutex::new((u64::MAX, 0, 0)),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            first_asker: Asker::Other as u8,
            outgrown: AtomicBool::new(false),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            place: None,
            #[cfg(feature = "diagnostics")]
            declared_by: AtomicU8::new(0),
        }
    }

    /// Diagnostics: shader writes to the copy are declared by `by`
    /// ([`DECLARED_ROOT`] and the others).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn declared_by(&self, by: u8) {
        if self.declared_by.load(Ordering::Relaxed) & by != by {
            self.declared_by.fetch_or(by, Ordering::Relaxed);
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// VIcky (`VICTORY_LOT4_PROBE`, P3): whether title memory at
    /// `[from, to)` still holds the snapshot's bytes there (`None`: no
    /// snapshot, or title memory not readable). `title` is scratch.
    pub(crate) fn lot4_matches(&self, from: usize, to: usize, title: &mut Vec<u8>) -> Option<bool> {
        let (a, e) = self.inside(from, to.saturating_sub(from));
        if a >= e {
            return None;
        }
        title.resize(e - a, 0);
        if !crate::host::read_into((self.start as usize + a) as *const u8, title) {
            return None;
        }
        let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.as_ref()?.get(a..e)?;
        Some(snapshot == &title[..])
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            // With `VICTORY_INPLACE_CONSTANTS` the range still goes into the
            // flights' account of title memory their shaders may write
            // (nothing is snapshot or copied back for it: `writing`,
            // `copy_back` and `copy_back_done` pass over a copy in place),
            // so that what reads or writes it on the CPU at a later
            // submission waits for them as it does for a copy's range.
            if crate::inplace::constants_on() {
                let len = len.min(self.left(address));
                list.defer_gpu_write(self, address as usize, len as usize);
            }
            return;
        }
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// through an unordered-access view: cuts out GPU-read-only parts when
    /// [`gpu_ro_skip_now`] is on, or measures candidate overlap when
    /// [`gpu_ro_check`] is on while keeping the whole range.
    pub(crate) fn shader_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.place.is_some() {
            return self.gpu_writes(list, address, len);
        }
        let checking = gpu_ro_check();
        if !checking && !gpu_ro_skip_now() {
            return self.gpu_writes(list, address, len);
        }
        let capped = len.min(self.left(address));
        let Some(parts) = gpu_writable_parts(address, capped) else {
            return self.gpu_writes(list, address, len);
        };
        let kept: u64 = parts.iter().map(|&(a, b)| b - a).sum();
        let ro_bytes = capped.saturating_sub(kept);
        if checking {
            GPU_RO_CHECK_STATS[0].fetch_add(ro_bytes, Ordering::Relaxed);
            GPU_RO_CHECK_STATS[1].fetch_add(1, Ordering::Relaxed);
            return self.gpu_writes(list, address, len);
        }
        if guard_keeps_whole() {
            return self.gpu_writes(list, address, len);
        }
        GPU_RO_LEFT.fetch_add(ro_bytes, Ordering::Relaxed);
        for (a, b) in parts {
            self.gpu_writes(list, a, b - a);
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        #[cfg(feature = "diagnostics")]
        crate::lot4::snapped(self.start, &parts);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::inplace::ground_pc(&self.census(), taken as u64, 0, 0);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (such as overwriting CPU-updated fence list entries with -1). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let timed = std::time::Instant::now();
                let piece = back_piece(host, old, &mut title, &mut mask, &mut runs, read);
                BACK_PUT[0].fetch_add(1, Ordering::Relaxed);
                BACK_PUT[3].fetch_add(timed.elapsed().as_micros() as u64, Ordering::Relaxed);
                let Some((first, n)) = piece else {
                    continue;
                };
                let at = at + first;
                crate::host::shaders_write(start + at, &title[..n.min(title.len())]);
                let timed = std::time::Instant::now();
                crate::watch::writing(start + at, n);
                BACK_PUT[4].fetch_add(timed.elapsed().as_micros() as u64, Ordering::Relaxed);
                let timed = std::time::Instant::now();
                // Only the GPU's bytes (upstream #2009): the rest of the
                // stretch is the title's as read, and a title write landing
                // there since stays. With [`back_join`], runs closer than
                // that many bytes are written as one, gaps included (the
                // title's bytes as read just now).
                let join = back_join();
                let mut i = 0;
                while i < runs.len() {
                    let (off, mut end) = (runs[i].0, runs[i].0 + runs[i].1);
                    written += runs[i].1;
                    let mut j = i + 1;
                    while j < runs.len() && runs[j].0 - end <= join {
                        end = runs[j].0 + runs[j].1;
                        written += runs[j].1;
                        j += 1;
                    }
                    crate::host::write_mapped((start + at + off) as *mut u8, title[off..].as_ptr(), end - off);
                    BACK_PUT[2].fetch_add(1, Ordering::Relaxed);
                    i = j;
                }
                BACK_PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                BACK_PUT[5].fetch_add(timed.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        #[cfg(feature = "diagnostics")]
        crate::inplace::ground_pc(&self.census(), 0, 0, written as u64);
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
            crate::inplace::ground_pc(&self.census(), 0, (to - from) as u64, 0);
        }
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written with what was read: a later
    /// flight's shaders may be writing it at this moment. (While a value is
    /// published ahead, the bytes the merge keeps as the title's where the
    /// card changed them too go into the copy and the snapshot, as
    /// [`Shadow::merge_under_writes`] puts the title's bytes in:
    /// `crate::fence::sent`, "The bytes kept as the title's go up at the
    /// landing".) Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let timed = std::time::Instant::now();
        let written = self.relay_merge_timed(at, n, now, title);
        BACK_PUT[7].fetch_add(timed.elapsed().as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::inplace::ground_pc(&self.census(), 0, 0, written as u64);
        if written != 0 {
            BACK_PUT[6].fetch_add(1, Ordering::Relaxed);
        }
        written
    }

    /// [`Shadow::relay_merge`], untimed.
    fn relay_merge_timed(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        self.relay_merge_as(at, n, now, title, both_now, crate::fence::sent::keep_exact(), put_up_limit(false))
    }

    /// [`Shadow::relay_merge`] with the rule for bytes both the card and the
    /// title changed given by `rule` ([`both_now`]: asked once title memory
    /// is read) and, with `exact`, only the card's words stored while it is
    /// not [`Both::Card`] ([`card_words`]). While it is not, up to
    /// `put_up` runs of bytes kept as the title's go into the copy and the
    /// snapshot at once ([`put_up_limit`]; 0: none).
    #[allow(clippy::too_many_arguments)]
    fn relay_merge_as(
        &self,
        at: usize,
        n: usize,
        now: &mut Vec<u8>,
        title: &mut Vec<u8>,
        rule: impl FnOnce() -> (Both, Option<u64>),
        exact: bool,
        put_up: usize,
    ) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        // VIcky (`crate::fence::sent`): asked now that title memory is read.
        let (both, period) = rule();
        let exact = exact && both != Both::Card;
        #[cfg(feature = "diagnostics")]
        let check = both != Both::Card && crate::fence::sent::check();
        #[cfg(not(feature = "diagnostics"))]
        let check = false;
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        let as_read = (merge_race_on() || exact || check).then(|| title.clone());
        // The title's bytes put into the copy while this value was ahead:
        // the title's wherever the card changed one.
        let put = match period {
            Some(period) => put_in(&mut self.put_ahead.lock().unwrap_or_else(|e| e.into_inner()), at, n, period),
            None => Vec::new(),
        };
        let parts: Vec<(usize, usize, Both)> = if put.is_empty() {
            vec![(at, at + n, both)]
        } else {
            let mut parts: Vec<(usize, usize, Both)> = outside(at, at + n, put.clone()).into_iter().map(|(a, b)| (a, b, both)).collect();
            parts.extend(put.into_iter().map(|(a, b)| (a, b, Both::Put)));
            parts
        };
        // VIcky (`crate::fence::sent`, "The bytes kept as the title's go up
        // at the landing"): the runs this merge keeps as the title's, at
        // their offsets in the stretch, and whether a note of them is due
        // (bytes put in before are noted already).
        let put_up = if period.is_some() { put_up } else { 0 };
        let mut kept: Vec<(usize, usize, bool)> = Vec::new();
        let mut changed = false;
        for (a, b, both) in parts {
            let (a, b) = (a - at, b - at);
            #[cfg(feature = "diagnostics")]
            both_under_published(&now[a..b], &held[a..b], &title[a..b], both);
            if put_up > 0 && both != Both::Card {
                let runs = both_runs(&now[a..b], &held[a..b], &title[a..b], both == Both::Put);
                kept.extend(runs.into_iter().map(|(r, m)| (a + r, m, both == Both::Title)));
            }
            changed |= merge_piece(&now[a..b], &mut held[a..b], &mut title[a..b], both);
        }
        // They go into the copy and the snapshot, and are noted for the
        // stretch, as `merge_under_writes` would put them in at the next
        // preparing (exactly the bytes: nothing the card may be writing
        // beside them is stored).
        if !kept.is_empty()
            && let Some(period) = period
            && put_up_counted(false, kept.len(), kept.iter().map(|k| k.1).sum(), put_up)
        {
            let mut notes = self.put_ahead.lock().unwrap_or_else(|e| e.into_inner());
            for &(r, m, note) in &kept {
                // SAFETY: inside the copy's mapping (checked above). The
                // card may be writing the copy beside these bytes; they
                // are written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
                if note {
                    notes.push((at + r, at + r + m, period));
                }
            }
        }
        if !changed {
            return 0;
        }
        // With `VICTORY_FENCE_SENT_KEEP_TITLE=1`: only the card's words.
        let stored = if exact { as_read.as_deref().map(|read| card_words(start + at, read, title)) } else { None };
        let stored = stored.as_deref();
        let written = stored.map_or(n, |runs| runs.iter().map(|r| r.1).sum());
        crate::host::shaders_write(start + at, &title[..]);
        #[cfg(feature = "diagnostics")]
        if check {
            store_check(start + at, as_read.as_deref(), title, stored);
        }
        if self.put_back_own(start + at, &title[..], stored) {
            return written;
        }
        crate::watch::writing(start + at, n);
        merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], stored, "pc relay");
        write_back(start + at, title, stored);
        written
    }

    /// With `crate::inplace::back_own` (`VICTORY_BACK_OWN_VIEW=1`): stores
    /// what a merge made of title memory `[at, at + bytes.len())` (inside
    /// one 64 KiB page, as every merged stretch is) through a view of our
    /// own, tells the journal, and notes the page current for this copy if
    /// it was current before: the copy holds the same bytes (the merge put
    /// them into both), so the next refresh need not take the page again.
    /// The guards are not touched: a title write to the page still faults
    /// and is reported at a later asking, which every copy then takes,
    /// this one too. False with nothing done if the switch is off or the
    /// memory cannot be written that way (the caller writes as before).
    /// `stored`: only those runs of `bytes` ((offset, bytes) in order) are
    /// stored, if given (`VICTORY_FENCE_SENT_KEEP_TITLE=1`).
    fn put_back_own(&self, at: usize, bytes: &[u8], stored: Option<&[(usize, usize)]>) -> bool {
        /// Since the start: stretches and bytes stored this way, pages
        /// noted current for their copy, stretches written the old way;
        /// and with `VICTORY_BACK_OWN_CHECK=1`: stores the title's own
        /// address did not show afterwards, pages noted current whose
        /// CPU side in the copy differs from title memory, and those of
        /// them whose guard was clean (a hole in the rule: a title write
        /// on its way leaves the guard open).
        static OWN_WRITES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let check = *CHECK.get_or_init(|| std::env::var_os("VICTORY_BACK_OWN_CHECK").is_some_and(|v| v == "1"));
        if !crate::inplace::back_own() {
            return false;
        }
        let whole = [(0, bytes.len())];
        let runs = stored.unwrap_or(&whole);
        let Some(others) = crate::inplace::write_own(at, bytes, runs) else {
            OWN_WRITES[3].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if check {
            // The title's own address must show what went in through ours.
            let mut back = vec![0u8; bytes.len()];
            if crate::host::read_into(at as *const u8, &mut back) && runs.iter().any(|&(a, n)| back[a..a + n] != bytes[a..a + n]) {
                OWN_WRITES[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        let page = at / PAGE;
        let (before, now) = crate::watch::wrote_own(page, &others);
        // A placed texture there changed with no descriptor written (what
        // `crate::watch::writing` tells the texture table on the old way).
        crate::descriptor::host::remapped(at, bytes.len());
        let base = self.start as usize / PAGE;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(taken) = page.checked_sub(base).and_then(|i| copied.get_mut(i))
                && *taken != 0
                && *taken >= before
            {
                *taken = (*taken).max(now);
                OWN_WRITES[2].fetch_add(1, Ordering::Relaxed);
                // A copy in the card's memory only: its CPU side is never
                // written by the card, so it must equal title memory now.
                if check && self.card.is_some() {
                    let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                    let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
                    if lo < hi {
                        let mut title = vec![0u8; hi - lo];
                        // SAFETY: inside the copy's mapping; read only.
                        let held = unsafe { std::slice::from_raw_parts(self.data.add(lo - start).cast_const(), hi - lo) };
                        if crate::host::read_into(lo as *const u8, &mut title) && title != held {
                            OWN_WRITES[5].fetch_add(1, Ordering::Relaxed);
                            if crate::watch::clean(page) {
                                OWN_WRITES[6].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
        OWN_WRITES[1].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let n = OWN_WRITES[0].fetch_add(1, Ordering::Relaxed) + 1;
        if n % 16384 == 0 {
            tracing::info!(
                "what shaders wrote, stored through views of our own (VICTORY_BACK_OWN_VIEW=1), since the start: {n} stretches {} MB, {} pages noted current for the copy that wrote them (not copied in again), {} stretches written the old way; with VICTORY_BACK_OWN_CHECK=1: {} stores the title's address did not show, {} pages noted current whose CPU side differs from title memory, {} of those with the guard clean",
                OWN_WRITES[1].load(Ordering::Relaxed) >> 20,
                OWN_WRITES[2].load(Ordering::Relaxed),
                OWN_WRITES[3].load(Ordering::Relaxed),
                OWN_WRITES[4].load(Ordering::Relaxed),
                OWN_WRITES[5].load(Ordering::Relaxed),
                OWN_WRITES[6].load(Ordering::Relaxed)
            );
        }
        true
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| !free.contains(r));
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
        // No range is declared any more: no merge is left to keep the
        // title's bytes put in from (`crate::fence::sent`).
        self.put_ahead.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }


    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    fn with_title_page_buf<R>(f: impl FnOnce(&mut [u8; PAGE]) -> R) -> R {
        thread_local! {
            static TLS_TITLE_PAGE: std::cell::RefCell<Option<Box<[u8; PAGE]>>> =
                const { std::cell::RefCell::new(None) };
        }
        TLS_TITLE_PAGE.with(|cell| match cell.try_borrow_mut() {
            Ok(mut slot) => {
                let buf = slot.get_or_insert_with(|| vec![0u8; PAGE].into_boxed_slice().try_into().unwrap());
                f(buf)
            }
            Err(_) => {
                let mut fallback: Box<[u8; PAGE]> = vec![0u8; PAGE].into_boxed_slice().try_into().unwrap();
                f(&mut fallback)
            }
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    ///
    /// VIcky ([`dense_whole`]): a page of a copy in the card's memory with
    /// more runs than are left, whose piece the card's compare has not
    /// flagged lately, goes onto `whole` instead (it takes one run of what
    /// is left), for the caller to put up whole if nothing settles the
    /// flights ([`whole_pages_done`]). Empty without the switch.
    ///
    /// VIcky ([`dense_patch`]): such a page that does not go up whole has
    /// its runs put into the CPU's side as under the cap and is noted to be
    /// patched on the card ([`PatchPage`]) instead of settling the flights
    /// (it takes one run of what is left).
    ///
    /// VIcky ([`dense_first`]): a page of a copy in the card's memory whose
    /// piece is quiet goes onto `whole` first, its runs not counted (it
    /// takes one run of what is left).
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize, whole: &mut Vec<WholePage>) -> bool {
        self.merge_under_writes_as(address, len, runs_left, whole, dense_patch(), dense_first())
    }

    /// [`Shadow::merge_under_writes`], with pages over the runs left patched
    /// on the card if `patch`, and with `first` ([`dense_first`]'s frames)
    /// pages whose piece is that quiet put on `whole` before their runs are
    /// counted.
    fn merge_under_writes_as(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
        whole: &mut Vec<WholePage>,
        patch: bool,
        first: Option<u64>,
    ) -> bool {
        self.merge_under_writes_in(address, len, runs_left, whole, patch, first, None, false)
    }

    /// [`Shadow::merge_under_writes_as`] with the runs left in `runs_left`,
    /// which may be shared by threads merging other copies at once (VIcky,
    /// `VICTORY_UNDER_WIDE`, [`underwide`]). The pages looked at and the runs
    /// put in are also counted into `into` ([`underwide::Tally`], the line's
    /// own counts). With `dry` (`VICTORY_UNDER_WIDE=check`) nothing is
    /// written, put in, noted, taken or counted in the line: only `into` and
    /// the runs left are, as the merge would take them. (The write watch is
    /// asked as the merge asks it; what that finds stays in the journal, and
    /// the merge after the look is answered the same.)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn merge_under_writes_in<C: underwide::RunsLeft>(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut C,
        whole: &mut Vec<WholePage>,
        patch: bool,
        first: Option<u64>,
        mut into: Option<&mut underwide::Tally>,
        dry: bool,
    ) -> bool {
        let writes = !dry;
        // The line's counts (not in a dry look), and the caller's.
        let mut tally = |pages: u64, runs: u64| {
            if let Some(t) = into.as_deref_mut() {
                t.pages += pages;
                t.runs += runs;
            }
            if writes {
                MERGED[0].fetch_add(pages, Ordering::Relaxed);
                MERGED[1].fetch_add(runs, Ordering::Relaxed);
            }
        };
        let first = first.filter(|_| self.card.is_some());
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            if writes {
                MERGED[MERGED_UNWATCHED].fetch_add(1, Ordering::Relaxed);
            }
            return true;
        }
        let base = start / PAGE;
        Self::with_title_page_buf(|title| {
        for (a, e) in busy {
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            // (VIcky, a dry look asks as the merge does: what it finds is in
            // the journal for the merge after it.)
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                if writes {
                    MERGED[MERGED_JOURNAL].fetch_add(1, Ordering::Relaxed);
                }
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                // VIcky (`VICTORY_DENSE_PAGE_FIRST`): a quiet page goes up
                // whole, under the rules of the branch for a page over the
                // runs left below; title memory is read, and the runs
                // counted, where the caller puts it in (`card_put_whole`).
                // Counted as looked at, so that the line's pages are the
                // same with the switch and without.
                if let Some(frames) = first
                    && self.card_quiet(page, frames)
                    && crate::census::stale_pages(self.id, lo, hi).is_empty()
                {
                    let all = (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e;
                    if writes {
                        whole.push(WholePage { lo, hi, page, now, all, first: true });
                    }
                    runs_left.take_one();
                    tally(1, 0);
                    continue;
                }
                let n = hi - lo;
                let title = &mut title[..n];
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread ([`relay`]) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_into(lo as *const u8, title) {
                    continue;
                }
                tally(1, 0);
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes (VIcky,
                    // `VICTORY_UNDER_WIDE`: or the one wide thread merging
                    // this copy for it while it waits), and the relay's
                    // merges under the lock held here.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    let runs = under_runs(title, held);
                    if !runs_left.try_take(runs.len()) {
                        // VIcky (`VICTORY_DENSE_PAGE_WHOLE`): whole, if no
                        // shader wrote the piece lately. Put in, and taken,
                        // by the caller once nothing settles the flights.
                        // Not a page holding shaders' bytes left on the card
                        // (`VICTORY_SKIP_WC_BACK`): title memory lacks them.
                        if let Some(frames) = dense_whole()
                            && self.card_quiet(page, frames)
                            && crate::census::stale_pages(self.id, lo, hi).is_empty()
                        {
                            let all = (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e;
                            if writes {
                                whole.push(WholePage { lo, hi, page, now, all, first: false });
                            }
                            runs_left.take_one();
                            continue;
                        }
                        if !patch {
                            if writes {
                                if dense_whole().is_some() {
                                    DENSE[DENSE_LOUD].fetch_add(1, Ordering::Relaxed);
                                }
                                MERGED[MERGED_OVER].fetch_add(1, Ordering::Relaxed);
                                MERGED[MERGED_OVER + 1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                                MERGED[MERGED_OVER + 2].fetch_add(runs_left.left() as u64, Ordering::Relaxed);
                                #[cfg(feature = "diagnostics")]
                                self.over_cap_said(lo, (a, e), title, held, &runs, runs_left.left());
                            }
                            return true;
                        }
                        // VIcky (`VICTORY_DENSE_PAGE_PATCH`): the runs into
                        // the CPU's side as under the cap, and up as one
                        // masked patch (`Host::card_before`).
                        if writes {
                            for &(r, m) in &runs {
                                held[r..r + m].copy_from_slice(&title[r..r + m]);
                            }
                            self.card_patch_noted(at, title, &runs);
                        }
                        runs_left.take_one();
                    } else if writes {
                        for (r, m) in runs {
                            held[r..r + m].copy_from_slice(&title[r..r + m]);
                            self.card_changed(at + r, at + r + m);
                            tally(0, 1);
                            MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                        }
                    } else {
                        tally(0, runs.len() as u64);
                    }
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        if writes {
                            MERGED[MERGED_NO_SNAPSHOT].fetch_add(1, Ordering::Relaxed);
                        }
                        return true;
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    if !writes {
                        tally(0, changed_runs(title, held).len() as u64);
                        continue;
                    }
                    // VIcky (`crate::fence::sent`): while a value is
                    // published ahead, the bytes put in are noted, so that
                    // a merge keeps them over a shader of the frame before
                    // that writes them afterwards ([`Both::Put`]).
                    let ahead = crate::fence::sent::keeping();
                    let mut put = ahead.map(|_| self.put_ahead.lock().unwrap_or_else(|e| e.into_inner()));
                    for (r, m) in changed_runs(title, held) {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        if let (Some(put), Some(period)) = (put.as_mut(), ahead) {
                            put.push((at + r, at + r + m, period));
                        }
                        tally(0, 1);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                    if let (Some(put), Some(period)) = (put.as_mut(), ahead) {
                        // Notes of an earlier stretch are of no use.
                        put.retain(|p| p.2 == period);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if writes && (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
        }
        false
        })
    }

    /// Diagnostics, where [`Shadow::merge_under_writes`] settles for a page
    /// of a copy in the card's memory with more changed runs than are left
    /// (`VICTORY_MERGE_RUNS`): counted per copy for the frame-rate line
    /// ([`over_cap_line`]), and said (the first 16 times, then one in 256)
    /// with what tells the table apart: the copy, who declared its shader
    /// writes, the page (title address `page`, in the declared range
    /// `declared`), the runs (`runs`, offsets in the page) and the commonest
    /// gaps between their starts and lengths, whether the card's compare
    /// ever found the page written by shaders, and the first runs' bytes as
    /// the CPU's side holds them (`held`) and as title memory has them now
    /// (`title`).
    #[cfg(feature = "diagnostics")]
    fn over_cap_said(&self, page: usize, declared: (usize, usize), title: &[u8], held: &[u8], runs: &[(usize, usize)], left: usize) {
        let frame = crate::frame::current();
        {
            let mut by = OVER_CAP_BY_COPY.lock().unwrap_or_else(|e| e.into_inner());
            let entry = by.entry(self.id).or_insert((self.start, self.len, 0, 0));
            entry.2 += 1;
            entry.3 += runs.len() as u64;
        }
        let n = OVER_CAP_TRIPS.fetch_add(1, Ordering::Relaxed) + 1;
        if n > 16 && !n.is_multiple_of(256) {
            return;
        }
        let start = self.start as usize;
        let bytes: usize = runs.iter().map(|r| r.1).sum();
        let (first, last) = (runs.first().map_or(0, |r| r.0), runs.last().map_or(0, |r| r.0 + r.1));
        let gaps = commonest(runs.windows(2).map(|w| w[1].0 - w[0].0));
        let lengths = commonest(runs.iter().map(|r| r.1));
        let piece = page / PIECE - start / PIECE;
        let compare = match self.card.as_ref().and_then(|c| c.dense.flagged_ago(piece, frame)) {
            Some((ago, true)) => format!("last flagged the piece written by shaders {ago} frames ago"),
            Some((ago, false)) => format!("never flagged the piece written by shaders (the copy was made {ago} frames ago)"),
            None => "is not kept per piece".into(),
        };
        let shown: Vec<String> = runs
            .iter()
            .take(8)
            .map(|&(r, m)| {
                let k = m.min(16);
                let more = if m > k { "..." } else { "" };
                format!("+{r:#x} {m}: {}{more} -> {}{more}", hex(&held[r..r + k]), hex(&title[r..r + k]))
            })
            .collect();
        let by = self.declared_by.load(Ordering::Relaxed);
        let declarers: Vec<&str> = [
            (DECLARED_ROOT, "a root unordered access view"),
            (DECLARED_VIEW, "a buffer view"),
            (DECLARED_MEMORY_NEW, "memory: numbered just now"),
            (DECLARED_MEMORY_NAMED, "memory: named by a dispatch"),
            (DECLARED_MEMORY_MARKED, "memory: marked by shaders lately"),
        ]
        .iter()
        .filter(|d| by & d.0 != 0)
        .map(|d| d.1)
        .collect();
        tracing::info!(
            "a card copy's page over the runs left (VICTORY_MERGE_RUNS), trip {n} (the first 16, then one in 256), frame {frame}: \
             copy {} at title {start:#x}..{:#x} ({} bytes, buffers of {} bytes in the {} memory{}), shader writes declared by {}; \
             the page from {page:#x} (offset {:#x} in the copy) in the declared range {:#x}..{:#x}; {} runs wanted with {left} left, \
             {bytes} bytes changed from +{first:#x} to +{last:#x} of the page; the commonest gaps between run starts \
             (bytes x times): {gaps}; run lengths: {lengths}; the card's compare {compare}; the first runs (offset in the page, \
             bytes: the CPU's side -> title memory): {}",
            self.id,
            start + self.len as usize,
            self.len,
            self.card.as_ref().map_or(self.len, |c| c.size),
            if self.card.is_some() { "card's" } else { "PC's" },
            if self.window { ", a window outside buffers" } else { "" },
            if declarers.is_empty() { "nothing recorded".into() } else { declarers.join(", ") },
            page - start,
            declared.0,
            declared.1,
            runs.len(),
            shown.join("; "),
        );
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        self.update_inner(address, len, #[cfg(feature = "diagnostics")] None, #[cfg(feature = "diagnostics")] None)
    }

    /// [`Shadow::update`], with the ranges it refreshed noted into `parts` (3h: the
    /// straggler's bytes and internal path).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn update_part(&self, address: usize, len: usize, part: &mut straggler::Part) -> usize {
        let mut population = population::Population::default();
        let tracked = population::enabled();
        let began = std::time::Instant::now();
        let copied = self.update_inner(address, len, tracked.then_some(&mut population), Some(part));
        part.ns = began.elapsed().as_nanos() as u64;
        part.copied = copied;
        part.first_bytes = tracked.then(|| population.first_bytes());
        copied
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn update_with_population(&self, address: usize, len: usize, totals: &mut population::Population) -> usize {
        self.update_inner(address, len, Some(totals), None)
    }

    fn update_inner(
        &self,
        address: usize,
        len: usize,
        #[cfg(feature = "diagnostics")] mut totals: Option<&mut population::Population>,
        #[cfg(feature = "diagnostics")] part: Option<&mut straggler::Part>,
    ) -> usize {
        // `crate::census`: the copy takes what other copies wrote back here.
        if crate::census::tracking() {
            use crate::census::Taker;
            let kind = match (self.place.is_some(), self.window) {
                (true, _) => Taker::InPlace,
                (false, true) => Taker::Window,
                (false, false) => Taker::Copy,
            };
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            crate::census::asked(self.id, kind, address.max(start), address.saturating_add(len).min(end));
        }
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            #[cfg(feature = "diagnostics")]
            if let Some(p) = part {
                *p = straggler::Part { id: self.id, from: address, to: address + len, route: straggler::Route::InPlace, ..Default::default() };
            }
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            #[cfg(feature = "diagnostics")]
            if let Some(p) = part {
                *p = straggler::Part { id: self.id, from: address, to: address + len, route: straggler::Route::Outside, ..Default::default() };
            }
            return 0;
        }
        // VIcky (`VICTORY_WHOLE_PAGES=1`, after Marvisak/VIctory #3289): the
        // whole pages it touches, of a copy whose memory is watched (the
        // ranges shaders write are still left out, below).
        let (from, to) = if whole_pages::on() && self.watched.load(Ordering::Relaxed) == 1 {
            whole_pages::widened(from, to, start, end)
        } else {
            (from, to)
        };
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        #[cfg(feature = "diagnostics")]
        let route = if busy.is_empty() { straggler::Route::Free } else { straggler::Route::Gaps };
        #[cfg(feature = "diagnostics")]
        let mut free_seen = part.is_some().then_some(straggler::Free::None);
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a, #[cfg(feature = "diagnostics")] totals.as_deref_mut(), #[cfg(feature = "diagnostics")] free_seen.as_mut());
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to, #[cfg(feature = "diagnostics")] totals, #[cfg(feature = "diagnostics")] free_seen.as_mut());
            }
            #[cfg(feature = "diagnostics")]
            if let Some(p) = part {
                *p = straggler::Part { id: self.id, from, to, route, free: free_seen.unwrap_or_default(), ..Default::default() };
            }
            return bytes;
        }
        let bytes = self.update_free(from, to, #[cfg(feature = "diagnostics")] totals, #[cfg(feature = "diagnostics")] free_seen.as_mut());
        #[cfg(feature = "diagnostics")]
        if let Some(p) = part {
            *p = straggler::Part { id: self.id, from, to, route, free: free_seen.unwrap_or_default(), ..Default::default() };
        }
        bytes
    }

    /// Completes a front refresh if the copy already holds the whole span.
    /// A clean journal result is the refresh, not a hint to query it again.
    pub(crate) fn try_light_front_update(&self, address: usize, len: usize) -> bool {
        if crate::census::tracking() || refresh_check_on()
            || crate::lot4::device::recording()
        {
            return false;
        }
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return true;
        }
        let (from, to) = if whole_pages::on() && self.watched.load(Ordering::Relaxed) == 1 {
            whole_pages::widened(from, to, start, end)
        } else {
            (from, to)
        };
        if !crate::watch::light() || !self.nothing_new(from, to) {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::LightNothingNew, 1);
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        true
    }

    /// Diagnostics (`VICTORY_REFRESH_FRONT_CHECK=1`, `crate::host::front`;
    /// VIcky: also `VICTORY_FRONT_WIDE=check`, `crate::host::frontwide`):
    /// [`Shadow::update`] of `[address, address + len)`, and of the range's
    /// first `most` bytes inside the buffer, how many were compared and how
    /// many the update changed in the copy.
    pub(crate) fn update_compared(&self, address: usize, len: usize, most: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if self.place.is_some() || from >= to {
            self.update(address, len);
            return (0, 0);
        }
        let n = (to - from).min(most);
        // SAFETY: `[from, from + n)` lies inside the buffer, so inside the
        // copy's mapping (read as `refresh_check` reads it).
        let held = || unsafe { std::slice::from_raw_parts(self.data.add(from - start).cast_const(), n) };
        let before = held().to_vec();
        self.update(address, len);
        let after = held();
        let mut differed = 0;
        for (a, b) in before.chunks(4096).zip(after.chunks(4096)) {
            if a != b {
                differed += a.iter().zip(b).filter(|(x, y)| x != y).count();
            }
        }
        (n, differed)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(
        &self,
        from: usize,
        to: usize,
        #[cfg(feature = "diagnostics")] totals: Option<&mut population::Population>,
        #[cfg(feature = "diagnostics")] mut free: Option<&mut straggler::Free>,
    ) -> usize {
        #[cfg(feature = "diagnostics")]
        macro_rules! took {
            ($route:expr) => {
                if let Some(f) = free.as_deref_mut() {
                    *f = (*f).dearer($route);
                }
            };
        }
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            // The light refresh (`VICTORY_LIGHT_REFRESH`): nothing of the
            // range was written that the copy
            // does not hold, and the journal says so with nothing asked.
            if crate::watch::light() && self.nothing_new(from, to) {
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::LightNothingNew, 1);
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from) as u64);
                    took!(straggler::Free::Light);
                }
                return 0;
            }
            // Checked already under the asking that stands, and the
            // journal alone answers for the range: nothing can be newer.
            let ahead = if stamp_on() { crate::watch::ahead_now(from, to) } else { None };
            if let Some(now) = ahead {
                let stamp = *self.stamp.lock().unwrap_or_else(|e| e.into_inner());
                if stamp.0 == now && stamp.1 <= from && to <= stamp.2 {
                    STAMP_SKIPS[0].fetch_add(1, Ordering::Relaxed);
                    STAMP_SKIPS[1].fetch_add((to - from) as u64, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    took!(straggler::Free::Stamp);
                    return 0;
                }
            }
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            let answer = crate::watch::writes(from, to, true);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::WritesAsked, 1);
                add(C::WritesNs, asking.elapsed().as_nanos() as u64);
            }
            if let Some((now, written)) = answer {
                self.watched.store(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                took!(straggler::Free::Watch);
                #[cfg(feature = "diagnostics")]
                let copying = std::time::Instant::now();
                let copied = self.copy_stale(
                    from,
                    to,
                    now,
                    &written,
                    &[],
                    #[cfg(feature = "diagnostics")] totals.map(|t| &mut t.watched),
                );
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::CopyStaleNs, copying.elapsed().as_nanos() as u64);
                if ahead == Some(now) {
                    *self.stamp.lock().unwrap_or_else(|e| e.into_inner()) = (now, from, to);
                }
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
            took!(straggler::Free::Whole);
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to, #[cfg(feature = "diagnostics")] totals.map(|t| &mut t.fallback));
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Whether [`Shadow::update_free`] of `[from, to)` would copy nothing,
    /// known without asking the kernel or the guards
    /// (`crate::watch::nothing_new`): the memory is watched, every page of
    /// the range was taken, and none was noted written after it was.
    /// `false` if the refresh would have to ask.
    fn nothing_new(&self, from: usize, to: usize) -> bool {
        if self.watched.load(Ordering::Relaxed) != 1 {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        crate::watch::nothing_new(from, to, self.start as usize / PAGE, &copied)
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        if !refresh_check_on() {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer. `zeros` are disjoint byte
    /// runs the guarded watch just proved uncommitted: zero their bytes
    /// directly instead of provoking the sparse reader's failing probes.
    fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        zeros: &[(usize, usize)],
        #[cfg(feature = "diagnostics")] mut totals: Option<&mut population::Copies>,
    ) -> usize {
        let base = self.start as usize / PAGE;
        #[cfg(feature = "diagnostics")]
        let measured = crate::copystat::stale::start();
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let lock_ns = measured.map_or(0, |start| start.elapsed().as_nanos() as u64);
        let mut writes = written.iter().peekable();
        let (mut bytes, mut run) = (0, None);
        let last = (to - 1) / PAGE;
        #[cfg(feature = "diagnostics")]
        let (mut first_pages, mut newer_pages, mut runs, mut copy_ns) = (0, 0, 0, 0);
        #[allow(unused_mut)] // Only the diagnostics build accumulates copy timings.
        let mut copy_run = |first: usize, end: usize| {
            #[cfg(feature = "diagnostics")]
            let began = measured.map(|_| std::time::Instant::now());
            let (start, end) = ((first * PAGE).max(from), (end * PAGE).min(to));
            // A page whose shader bytes are deliberately still on the card
            // uses `copy_title_changes`, not a whole zeroed destination.
            // Leave that uncommon run on its existing path in full.
            if !zeros.is_empty()
                && self.card.is_some()
                && !crate::census::stale_pages(self.id, start, end).is_empty()
            {
                let bytes = self.copy(start, end, #[cfg(feature = "diagnostics")] totals.as_deref_mut());
                #[cfg(feature = "diagnostics")]
                if let Some(start) = began {
                    copy_ns += start.elapsed().as_nanos() as u64;
                    runs += 1;
                }
                return bytes;
            }
            let mut bytes = 0;
            let mut at = start;
            for &(a, b) in zeros {
                if b <= at {
                    continue;
                }
                if a >= end {
                    break;
                }
                if at < a {
                    bytes += self.copy(at, a.min(end), #[cfg(feature = "diagnostics")] totals.as_deref_mut());
                }
                // The guard proved this run uncommitted under its lock.
                // Unlike a general MEM_RESERVE guess, it preserves an
                // ordinary commit by exporting no hole for that block.
                let (lo, hi) = (a.max(at), b.min(end));
                if lo < hi {
                    let offset = lo - self.start as usize;
                    // SAFETY: `zeros` and this run are inside the refresh
                    // range, which is inside this copy's mapped buffer.
                    unsafe { self.data.add(offset).write_bytes(0, hi - lo) };
                    self.changed(offset, hi - lo);
                    self.card_changed(offset, hi - lo);
                    if self.card.is_some() {
                        crate::census::recopied(self.id, lo, hi);
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, (hi - lo) as u64);
                    bytes += hi - lo;
                }
                at = hi.max(at);
            }
            if at < end {
                bytes += self.copy(at, end, #[cfg(feature = "diagnostics")] totals.as_deref_mut());
            }
            #[cfg(feature = "diagnostics")]
            if let Some(start) = began {
                copy_ns += start.elapsed().as_nanos() as u64;
                runs += 1;
            }
            bytes
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut todo_runs: Vec<(usize, usize)> = Vec::new();
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            if *at == 0 || write > *at {
                #[cfg(feature = "diagnostics")]
                if measured.is_some() {
                    first_pages += u64::from(*at == 0);
                    newer_pages += u64::from(*at != 0);
                }
                let whole = (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
                if whole {
                    *at = now;
                }
                whole_pages::taken(whole, ((page + 1) * PAGE).min(to).saturating_sub((page * PAGE).max(from)));
                run.get_or_insert(page);
            } else if let Some(first) = run.take() {
                todo_runs.push((first, page));
            }
        }
        if let Some(first) = run {
            todo_runs.push((first, last + 1));
        }
        // Drop `self.copied` before `copy_run` so multi-MB buffers sliced across
        // `frontwide` workers copy disjoint 64 KiB page runs in parallel.
        drop(copied);
        for (first, end_page) in todo_runs {
            bytes += copy_run(first, end_page);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(start) = measured {
            let wall_ns = start.elapsed().as_nanos() as u64;
            crate::copystat::stale::scan([
                1, (last + 1 - from / PAGE) as u64, written.len() as u64, first_pages, newer_pages,
                runs, bytes as u64, wall_ns, lock_ns, copy_ns,
            ]);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    ///
    /// `VICTORY_SKIP_WC_BACK` (`crate::census::skip_wc_back`): on a page
    /// where shaders' bytes were left on the card, title memory and the
    /// CPU's side both lack them, and title memory differs from the CPU's
    /// side only where the title wrote since. Only those bytes go in and
    /// up; the card keeps the shaders' bytes beside them (taken whole, the
    /// page would put title memory's old bytes over them).
    fn copy(
        &self,
        from: usize,
        to: usize,
        #[cfg(feature = "diagnostics")] totals: Option<&mut population::Copies>,
    ) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        #[cfg(feature = "diagnostics")]
        let started = totals.as_ref().map(|_| std::time::Instant::now());
        #[cfg(feature = "diagnostics")]
        let mut routes = totals.as_ref().map(|_| population::Mapped::default());
        let copied = self.copy_range(from, to, #[cfg(feature = "diagnostics")] routes.as_mut());
        #[cfg(feature = "diagnostics")]
        if population::enabled() && copied != 0 {
            let elapsed = started.map(|t| t.elapsed().as_nanos() as u64);
            let first = self.refreshed_bytes.lock().unwrap_or_else(|e| e.into_inner()).add(from, to);
            if let Some((t, ns)) = totals.zip(elapsed) {
                t.record(copied, first, ns);
                if first == copied && let Some(routes) = routes {
                    t.record_first_routes(routes);
                }
            }
        }
        copied
    }

    fn copy_range(
        &self,
        from: usize,
        to: usize,
        #[cfg(feature = "diagnostics")] mut routes: Option<&mut population::Mapped>,
    ) -> usize {
        // VIcky (`VICTORY_LOT4_PROBE`, P1): the blocks found written.
        #[cfg(feature = "diagnostics")]
        crate::lot4::copied(from, to, self.card.is_some());
        if self.card.is_some() {
            let stale = crate::census::stale_pages(self.id, from, to);
            if !stale.is_empty() {
                let mut at = from;
                for page in stale {
                    let (lo, hi) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                    if at < lo {
                        self.copy_whole(at, lo, #[cfg(feature = "diagnostics")] routes.as_deref_mut());
                    }
                    self.copy_title_changes(lo, hi, #[cfg(feature = "diagnostics")] routes.as_deref_mut());
                    at = hi;
                }
                if at < to {
                    self.copy_whole(at, to, #[cfg(feature = "diagnostics")] routes);
                }
                return to - from;
            }
        }
        self.copy_whole(from, to, #[cfg(feature = "diagnostics")] routes)
    }

    /// [`Shadow::copy`] of a stale page's part `[from, to)` (inside the
    /// buffer): the runs where title memory differs from the CPU's side.
    fn copy_title_changes(
        &self,
        from: usize,
        to: usize,
        #[cfg(feature = "diagnostics")] routes: Option<&mut population::Mapped>,
    ) {
        let start = self.start as usize;
        let mut title = vec![0u8; to - from];
        Self::read_title(title.as_mut_ptr(), from, to - from, #[cfg(feature = "diagnostics")] routes);
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), to - from) };
        let mut up = 0;
        for (r, m) in changed_runs(&title, held) {
            held[r..r + m].copy_from_slice(&title[r..r + m]);
            let (a, b) = (from - start + r, from - start + r + m);
            self.changed(a, b);
            self.card_changed(a, b);
            up += m;
        }
        if up > 0 {
            crate::census::title_over(up);
        }
    }

    /// [`Shadow::copy`] of `[from, to)` (inside the buffer), whole.
    fn copy_whole(
        &self,
        from: usize,
        to: usize,
        #[cfg(feature = "diagnostics")] routes: Option<&mut population::Mapped>,
    ) -> usize {
        let start = self.start as usize;
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        // Lot 4's P8 times the copies of one frame in 64 (`VICTORY_LOT4_PROBE=1`).
        let timed = crate::lot4::device::recording().then(std::time::Instant::now);
        Self::read_title(at, from, to - from, #[cfg(feature = "diagnostics")] routes);
        if let Some(began) = timed {
            let watched = self.watched.load(Ordering::Relaxed) == 1;
            let ns = began.elapsed().as_nanos() as u64;
            crate::lot4::device::copied(self.id, (self.start, self.len), self.card.is_some(), watched, from, to, ns);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        if self.card.is_some() {
            crate::census::recopied(self.id, from, to);
        }
        to - from
    }

    fn read_title(
        dst: *mut u8,
        from: usize,
        len: usize,
        #[cfg(feature = "diagnostics")] routes: Option<&mut population::Mapped>,
    ) {
        #[cfg(feature = "diagnostics")]
        if let Some(routes) = routes {
            crate::host::copy_mapped_measured(dst, from as *const u8, len, routes);
            return;
        }
        crate::host::copy_mapped(dst, from as *const u8, len, false);
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether this is title memory in place (`crate::inplace`), not a copy.
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// VIcky (`VICTORY_DUMP_RECORD`, `crate::draw::frame_dump::records`): the
    /// copy's bytes at title `address` into `out`, as its CPU side holds them
    /// (a copy in the card's memory: that side; in place: title memory
    /// itself). Read through the kernel, as title memory is: a diagnostic
    /// look at a mapping the submitting thread writes. False if they do not
    /// all lie in the copy, or cannot be read.
    pub(crate) fn host_bytes(&self, address: u64, out: &mut [u8]) -> bool {
        let Some(at) = self.offset_in(address) else {
            return false;
        };
        at + out.len() as u64 <= self.len && crate::host::read_into(self.data.wrapping_add(at as usize), out)
    }

    /// VIcky (`VICTORY_DUMP_RECORD`): whether a range shaders of a submission
    /// not copied back yet may be writing overlaps `[address, address + len)`.
    pub(crate) fn writes_pending_over(&self, address: u64, len: u64) -> bool {
        let (from, to) = (address as usize, address.saturating_add(len) as usize);
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.add(from, to);
        dirty.listed();
    }

    /// VIcky ([`dense_patch`]): the page's part at offset `at` of the copy,
    /// whose CPU side took title memory's bytes `title` (read at `at`) in
    /// `runs` (offsets in the part, in order), is noted to be patched on
    /// the card ([`PatchPage`]). Called under the CPU side's lock, as
    /// [`Shadow::card_changed`] is by `merge_under_writes`.
    fn card_patch_noted(&self, at: usize, title: &[u8], runs: &[(usize, usize)]) {
        let Some(card) = &self.card else {
            return;
        };
        let page = PatchPage::new(at, title.to_vec(), runs.iter().map(|&(r, m)| (at + r, at + r + m)).collect());
        PATCH[PATCH_PAGES].fetch_add(1, Ordering::Relaxed);
        PATCH[PATCH_RUNS].fetch_add(runs.len() as u64, Ordering::Relaxed);
        PATCH[PATCH_BYTES].fetch_add(page.masked() as u64, Ordering::Relaxed);
        PATCH_NOTED_ALL.fetch_add(1, Ordering::Relaxed);
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.patches.push(page);
        dirty.listed();
    }

    /// A landing found piece `piece` of the copy (numbered as the compare
    /// numbers them, [`CardSpan::first`]) flagged by its flight's compare:
    /// shaders wrote it ([`Dense`]; nothing if not kept).
    pub(crate) fn card_flagged(&self, piece: u32) {
        if let Some(at) = self.card.as_ref().and_then(|c| c.dense.flagged.get(piece as usize)) {
            at.store(crate::frame::current() + 1, Ordering::Relaxed);
        }
    }

    /// VIcky ([`dense_whole`]): whether no landing found the piece of title
    /// page `page` flagged by its compare for `frames` frames or more
    /// (never flagged: that long since the copy was made).
    fn card_quiet(&self, page: usize, frames: u64) -> bool {
        let piece = page - self.start as usize / PIECE;
        self.card
            .as_ref()
            .and_then(|c| c.dense.flagged_ago(piece, crate::frame::current()))
            .is_some_and(|(ago, _)| ago >= frames)
    }

    /// VIcky ([`whole_pages_done`]): each page goes into the CPU's side
    /// whole, as title memory has it now, and is noted to go up as one
    /// range, as [`Shadow::merge_under_writes`] notes its runs; with send
    /// `order` it is noted as sent whole ([`Dense::whole`]), and taken at
    /// its asking if its range held all of it. A page that is not there is
    /// left as it is (stale, looked at again next time). Returns the pages
    /// put in, of those over the runs left ([`dense_first`]'s are counted
    /// in [`FIRST`]).
    ///
    /// A page of [`dense_first`] has its runs counted here first, against
    /// the CPU's side as [`Shadow::merge_under_writes`] counts them: with
    /// none nothing goes up and it is only taken; with fewer than
    /// [`dense_first_runs`] they go up as runs, as under the cap; else it
    /// goes up whole as above. Either way the CPU's side takes the runs
    /// only (the bytes between are equal already).
    fn card_put_whole(&self, mut pages: Vec<WholePage>, order: u64) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let start = self.start as usize;
        // A page in two declared ranges was found twice.
        pages.sort_unstable_by_key(|p| (p.lo, p.hi));
        pages.dedup_by_key(|p| (p.lo, p.hi));
        Self::with_title_page_buf(|title| {
        let mut put = 0;
        for p in pages {
            let (n, at) = (p.hi - p.lo, p.lo - start);
            let title = &mut title[..n];
            // As `merge_under_writes`: the reference's lock from before
            // title memory is read until its bytes are in, so that a merge
            // of the relay's comes wholly before or wholly after.
            let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            if !crate::host::read_into(p.lo as *const u8, title) {
                continue;
            }
            // SAFETY: inside the mapping of the copy's CPU side (`lo` and
            // `hi` lie in the copy), which only the submitting thread
            // writes, and the relay's merges under the lock held here.
            let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
            if p.first {
                let runs = under_runs(title, held);
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if runs.is_empty() {
                    FIRST[FIRST_NONE].fetch_add(1, Ordering::Relaxed);
                } else if runs.len() < dense_first_runs() {
                    for &(r, m) in &runs {
                        self.card_changed(at + r, at + r + m);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                    FIRST[FIRST_FEW].fetch_add(1, Ordering::Relaxed);
                    FIRST[FIRST_FEW_RUNS].fetch_add(runs.len() as u64, Ordering::Relaxed);
                } else {
                    self.card_changed(at, at + n);
                    if let Some(whole) = card.dense.whole.get(p.page - start / PIECE) {
                        whole.store(order, Ordering::Relaxed);
                    }
                    FIRST[FIRST_WHOLE].fetch_add(1, Ordering::Relaxed);
                    FIRST[FIRST_BYTES].fetch_add(n as u64, Ordering::Relaxed);
                    FIRST[FIRST_RUNS].fetch_add(runs.len() as u64, Ordering::Relaxed);
                }
            } else {
                held.copy_from_slice(title);
                self.card_changed(at, at + n);
                if let Some(whole) = card.dense.whole.get(p.page - start / PIECE) {
                    whole.store(order, Ordering::Relaxed);
                }
                DENSE[DENSE_PAGES].fetch_add(1, Ordering::Relaxed);
                DENSE[DENSE_BYTES].fetch_add(n as u64, Ordering::Relaxed);
                put += 1;
            }
            drop(before);
            if p.all {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(at) = copied.get_mut(p.page - start / PAGE) {
                    *at = p.now;
                }
            }
        }
        put
        })
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Whether this copy in the card's memory already has its `before`
    /// piece-hash buffer (`VICTORY_SEND_OWN` / `VICTORY_SUBMIT_SPLIT`).
    pub(crate) fn card_has_before(&self) -> bool {
        self.card
            .as_ref()
            .is_some_and(|card| card.before.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// Copies dirty ranges into a packed upload while excluding relay merges.
    ///
    /// # Safety
    /// The ranges lie in the mapping and `dst` holds their combined length.
    pub(crate) unsafe fn take_card_bytes(&self, ranges: &[(usize, usize)], mut dst: *mut u8) {
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        for &(a, b) in ranges {
            // SAFETY: the caller owns the upload mapping; both ranges are in bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(self.data.add(a), dst, b - a);
                dst = dst.add(b - a);
            }
        }
    }

    /// Of a copy in the card's memory of `size` bytes: the bytes the card's
    /// hash and compare passes walk. The whole buffer as before; with
    /// [`card_hash_len`] the title buffer's own bytes, rounded up to the
    /// hash's 16-byte step: the copy is the title buffer rounded up to 64
    /// KiB, and a piece's thread walked all of it, 4,096 steps for a title
    /// buffer of 288 bytes where 18 hold all that can go back to the title
    /// (fetched pieces are cut to the title buffer too, [`Self::card_piece`]).
    pub(crate) fn card_hashed_len(&self, size: u64) -> u64 {
        hashed_len(self.len, size, card_hash_len())
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }


    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // VIcky (`crate::fence::sent`): asked now that title memory is
            // read.
            let (both, _) = both_now();
            let keep = if both == Both::Card { 0u8 } else { 0xff };
            let exact = both != Both::Card && crate::fence::sent::keep_exact();
            #[cfg(feature = "diagnostics")]
            let check = both != Both::Card && crate::fence::sent::check();
            #[cfg(not(feature = "diagnostics"))]
            let check = false;
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            let as_read = (merge_race_on() || exact || check).then(|| title.clone());
            #[cfg(feature = "diagnostics")]
            both_under_published(gpu, old, title, both);
            // The card's byte where it is not what it was before the
            // submission, else the title's; while a value is published
            // ahead the title's also where both changed it (as
            // `copy_back` always has it, [`merge_piece`]'s rule).
            let mut differs = 0u8;
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let titled = if *t != *o { 0xffu8 } else { 0 };
                let take = wrote & !(titled & keep);
                let merged = (*t & !take) | (*g & take);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                // With `VICTORY_FENCE_SENT_KEEP_TITLE=1`: only the card's
                // words.
                let stored = if exact { as_read.as_deref().map(|read| card_words(start + at, read, title)) } else { None };
                let stored = stored.as_deref();
                crate::host::shaders_write(start + at, &title[..]);
                #[cfg(feature = "diagnostics")]
                if check {
                    store_check(start + at, as_read.as_deref(), title, stored);
                }
                crate::watch::writing(start + at, n);
                merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], stored, "card");
                write_back(start + at, title, stored);
                written = stored.map_or(n, |runs| runs.iter().map(|r| r.1).sum());
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing of the
    /// card's is sent up afterwards (the card holds these bytes or newer
    /// ones: sending them up could undo a later flight's write), and the
    /// title's other bytes are left to the refresh, except, while a value
    /// is published ahead, the bytes the merge keeps as the title's where
    /// the card changed them too: those go into the CPU's side and up at
    /// once (`crate::fence::sent`, "The bytes kept as the title's go up at
    /// the landing").
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        // Phase 4.3d: the two full-piece scans before the merge starts.
        let at_first = std::time::Instant::now();
        let first = first_difference(gpu, held);
        merge_stat(5, at_first.elapsed().as_micros() as u64);
        let Some(first) = first else {
            return 0;
        };
        let at_last = std::time::Instant::now();
        let last = last_difference(gpu, held).unwrap_or(first);
        merge_stat(6, at_last.elapsed().as_micros() as u64);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        // Found in the notes by a binary search, not by a walk over all of
        // them ([`DirtyNotes`], [`SentNotes`]).
        let at_skip = std::time::Instant::now();
        let skip: Vec<(usize, usize)> = {
            let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip = Vec::new();
            dirty.overlapping(at, at + n, &mut skip);
            sent.overlapping(fetched_after, at, at + n, &mut skip);
            skip
        };
        merge_stat(7, at_skip.elapsed().as_micros() as u64);
        let address = start + at;
        // The reader overwrites every byte on success. Keep the backing
        // storage initialized, but don't clear it again for each piece.
        if title.len() < n {
            title.resize(n, 0);
        }
        let title = &mut title[..n];
        // Phase 4.3d: reading title memory for the piece.
        let at_read = std::time::Instant::now();
        let mapped = crate::host::read_into(address as *const u8, title);
        merge_stat(8, at_read.elapsed().as_micros() as u64);
        let at_as = std::time::Instant::now();
        let written = self.card_merge_relay_as(at, gpu, held, skip, title, mapped, both_now, crate::fence::sent::keep_exact(), put_up_limit(true));
        merge_stat(9, at_as.elapsed().as_micros() as u64);
        written
    }

    /// [`Shadow::card_merge_relay`] once title memory is read (`mapped`:
    /// it was), with the rule for bytes both the card and the title changed
    /// given by `rule` ([`both_now`]) and, with `exact`, only the card's
    /// words stored while it is not [`Both::Card`] ([`card_words`]). While
    /// it is not, up to `put_up` runs of bytes kept as the title's go into
    /// the CPU's side at once and up before the next submission
    /// ([`put_up_limit`]; 0: none). `gpu` and `held` are the stretch from
    /// the first byte that differs to the last, at offset `at`; `skip`,
    /// ranges of the copy not merged.
    #[allow(clippy::too_many_arguments)]
    fn card_merge_relay_as(
        &self,
        at: usize,
        gpu: &[u8],
        held: &mut [u8],
        skip: Vec<(usize, usize)>,
        title: &mut [u8],
        mapped: bool,
        rule: impl FnOnce() -> (Both, Option<u64>),
        exact: bool,
        put_up: usize,
    ) -> usize {
        let (start, n) = (self.start as usize, gpu.len());
        // A failed read may leave any part of the scratch stale. Only
        // update the CPU reference, still honoring the dirty/sent skips.
        if !mapped {
            for (a, b) in outside(at, at + n, skip) {
                let (a, b) = (a - at, b - at);
                merge_stat(0, 1);
                merge_stat(1, (b - a) as u64);
                let at_piece = std::time::Instant::now();
                held[a..b].copy_from_slice(&gpu[a..b]);
                merge_stat(2, at_piece.elapsed().as_micros() as u64);
            }
            return 0;
        }
        // VIcky (`crate::fence::sent`): asked now that title memory is read.
        let both = rule().0;
        let exact = exact && both != Both::Card;
        #[cfg(feature = "diagnostics")]
        let check = both != Both::Card && crate::fence::sent::check();
        #[cfg(not(feature = "diagnostics"))]
        let check = false;
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        #[cfg(feature = "diagnostics")]
        let probe_payload = back_payload::enabled();
        #[cfg(not(feature = "diagnostics"))]
        let probe_payload = false;
        thread_local! {
            static RELAY_AS_READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let need_as_read = merge_race_on() || exact || check || probe_payload;
        if need_as_read {
            RELAY_AS_READ.with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < title.len() {
                    buf.resize(title.len(), 0);
                }
                buf[..title.len()].copy_from_slice(title);
            });
        }
        // VIcky (`crate::fence::sent`, "The bytes kept as the title's go up
        // at the landing"): the runs this merge keeps as the title's, at
        // their offsets in the stretch, joined as `merge_under_writes` joins
        // what it puts in (each part on its own: nothing left out is in).
        let put_up = if both == Both::Card { 0 } else { put_up };
        let mut kept: Vec<(usize, usize)> = Vec::new();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        // Keep the changed subspans for the dry-run writeback fingerprints.
        let mut merged = outside(at, at + n, skip);
        merged.retain(|&(a, b)| {
            let (a, b) = (a - at, b - at);
            merge_stat(0, 1);
            merge_stat(1, (b - a) as u64);
            #[cfg(feature = "diagnostics")]
            both_under_published(&gpu[a..b], &held[a..b], &title[a..b], both);
            runs.clear();
            let differs;
            if merge_runs_inline() {
                let at_piece = std::time::Instant::now();
                differs = if put_up > 0 {
                    merge_piece_runs(&gpu[a..b], &mut held[a..b], &mut title[a..b], both, &mut runs)
                } else {
                    merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b], both)
                };
                merge_stat(2, at_piece.elapsed().as_micros() as u64);
                let at_runs = std::time::Instant::now();
                if put_up > 0 && !runs.is_empty() {
                    let joined = joined_over(std::mem::take(&mut runs), merge_gap());
                    kept.extend(joined.into_iter().map(|(r, m)| (a + r, m)));
                }
                merge_stat(4, at_runs.elapsed().as_micros() as u64);
            } else {
                // The old way, for the A/B: a second pass over the stretch
                // before the merge, then the merge on its own.
                let at_runs = std::time::Instant::now();
                if put_up > 0 {
                    runs = both_runs(&gpu[a..b], &held[a..b], &title[a..b], both == Both::Put);
                }
                merge_stat(4, at_runs.elapsed().as_micros() as u64);
                let at_piece = std::time::Instant::now();
                differs = merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b], both);
                merge_stat(2, at_piece.elapsed().as_micros() as u64);
                if put_up > 0 && !runs.is_empty() {
                    let joined = joined_over(std::mem::take(&mut runs), merge_gap());
                    kept.extend(joined.into_iter().map(|(r, m)| (a + r, m)));
                }
            }
            if differs {
                merge_stat(3, (b - a) as u64);
            }
            differs
        });
        // They go into the CPU's side, and up before the next submission,
        // as `merge_under_writes` would put them in at the next preparing.
        // Each run's bytes are in before it is noted to go up, so a send
        // never takes a run without them.
        if !kept.is_empty() && put_up_counted(true, kept.len(), kept.iter().map(|k| k.1).sum(), put_up) {
            for &(r, m) in &kept {
                held[r..r + m].copy_from_slice(&title[r..r + m]);
                self.card_changed(at + r, at + r + m);
            }
        }
        if merged.is_empty() {
            return 0;
        }
        // With `VICTORY_FENCE_SENT_KEEP_TITLE=1`: only the card's words.
        let with_as_read = |f: &mut dyn FnMut(Option<&[u8]>)| {
            if need_as_read {
                RELAY_AS_READ.with(|cell| {
                    let buf = cell.borrow();
                    f(Some(&buf[..title.len()]));
                });
            } else {
                f(None);
            }
        };
        // With `VICTORY_FENCE_SENT_KEEP_TITLE=1`: only the card's words.
        let mut stored_vec = None;
        if exact {
            with_as_read(&mut |read| {
                stored_vec = read.map(|r| card_words(start + at, r, title));
            });
        }
        let stored = stored_vec.as_deref();
        let written = stored.map_or(n, |runs| runs.iter().map(|r| r.1).sum());
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        crate::host::shaders_write(start + at, title);
        #[cfg(feature = "diagnostics")]
        writeback_time(WritebackStage::Fills, started);
        #[cfg(feature = "diagnostics")]
        if check {
            with_as_read(&mut |read| store_check(start + at, read, title, stored));
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let in_view = self.put_back_own(start + at, title, stored);
        #[cfg(feature = "diagnostics")]
        writeback_time(if in_view { WritebackStage::OwnView } else { WritebackStage::ViewMiss }, started);
        if in_view {
            return written;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        crate::watch::writing(start + at, n);
        #[cfg(feature = "diagnostics")]
        writeback_time(WritebackStage::Guards, started);
        with_as_read(&mut |read| {
            merge_race(read, (self.start, self.len), start + at, title, stored, "card relay");
        });
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        write_back(start + at, title, stored);
        #[cfg(feature = "diagnostics")]
        writeback_time(WritebackStage::Store, started);
        #[cfg(feature = "diagnostics")]
        if probe_payload {
            with_as_read(&mut |read| {
                if let Some(read) = read {
                    back_payload::record(start + at, read, title, stored);
                }
            });
        }
        written
    }
}

/// Copies dirty card-copy byte runs across `dirty` into packed upload `dst` (`total_bytes`),
/// fanning ≥1 MiB payloads across the persistent `wide` worker pool while holding each
/// unique `Shadow::before` lock in ascending pointer order. Returns total range count.
///
/// # Safety
/// Every `(a, b)` in `dirty` lies within its `Shadow::data`, and `dst` is valid for `total_bytes`.
pub(crate) unsafe fn take_card_bytes_batch(
    dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)],
    dst: *mut u8,
    total_bytes: u64,
) -> u64 {
    if total_bytes == 0 {
        return 0;
    }
    if total_bytes < (1 << 20) {
        let mut out = dst;
        let mut count = 0u64;
        for (shadow, ranges) in dirty {
            if ranges.is_empty() {
                continue;
            }
            // SAFETY: caller's contract.
            unsafe {
                shadow.take_card_bytes(ranges, out);
                out = out.add(ranges.iter().map(|&(a, b)| b - a).sum());
            }
            count += ranges.len() as u64;
        }
        return count;
    }
    let mut unique: Vec<&Shadow> = dirty
        .iter()
        .filter(|(_, r)| !r.is_empty())
        .map(|(s, _)| s.as_ref())
        .collect();
    unique.sort_unstable_by_key(|s| std::ptr::from_ref(*s) as usize);
    unique.dedup_by_key(|s| std::ptr::from_ref(*s) as usize);
    let _guards: Vec<_> = unique
        .iter()
        .map(|s| s.before.lock().unwrap_or_else(|e| e.into_inner()))
        .collect();
    let slices: Vec<(usize, &[(usize, usize)])> = dirty
        .iter()
        .filter(|(_, r)| !r.is_empty())
        .map(|(s, r)| (s.data as usize, r.as_slice()))
        .collect();
    // SAFETY: `before` locks exclude relay writes to `s.data`; `dst` spans `total_bytes`.
    unsafe { copy_packed_slices_wide(&slices, dst, total_bytes) }
}

unsafe fn copy_packed_slices_wide(
    slices: &[(usize, &[(usize, usize)])],
    dst: *mut u8,
    total_bytes: u64,
) -> u64 {
    let count: u64 = slices.iter().map(|(_, r)| r.len() as u64).sum();
    let threads = wide_threads().clamp(2, 8);
    let target = (total_bytes as usize).div_ceil(threads).max(256 << 10);
    let mut jobs: Vec<Job> = Vec::with_capacity(threads + 1);
    let mut cur: Vec<(usize, usize, usize)> = Vec::new();
    let mut acc = 0usize;
    let mut out_addr = dst as usize;
    for &(src_base, ranges) in slices {
        for &(a, b) in ranges {
            let mut pos = a;
            while pos < b {
                let take = (b - pos).min(target - acc);
                cur.push((src_base + pos, out_addr, take));
                pos += take;
                out_addr += take;
                acc += take;
                if acc >= target {
                    let part = std::mem::take(&mut cur);
                    jobs.push(Box::new(move || {
                        for (s, d, len) in part {
                            // SAFETY: disjoint non-overlapping slice within `dst`.
                            unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, len) };
                        }
                    }));
                    acc = 0;
                }
            }
        }
    }
    if !cur.is_empty() {
        jobs.push(Box::new(move || {
            for (s, d, len) in cur {
                // SAFETY: disjoint non-overlapping slice within `dst`.
                unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, len) };
            }
        }));
    }
    wide(jobs);
    count
}

struct Entry {
    end: u64,
    /// The copy, once made: set under [`MAKING`] (with the table read),
    /// taken out only with the table written ([`in_place_let_go`]).
    shadow: std::sync::OnceLock<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// VIcky (`VICTORY_BUFFERS_STRIPES`, [`crate::stripes`]): read on stripes
/// with the switch on, else alone as the plain mutex was.
/// Sorted index of title buffers with suffix-max `reach` over prefix entries,
/// finding the innermost buffer covering `[address, end)` in `O(log n)` without
/// `.rev().take(64)` truncation (port of Darner `1f84fae`).
struct BufferIndex {
    keys: Vec<(u64, usize)>,
    cap: usize,
    tree: Vec<u64>,
}

impl BufferIndex {
    fn build(map: &BTreeMap<(u64, usize), Entry>) -> Self {
        let n = map.len();
        let cap = n.max(1).next_power_of_two();
        let mut keys = Vec::with_capacity(n);
        let mut tree = vec![0u64; 2 * cap];
        for (i, (&k, e)) in map.iter().enumerate() {
            keys.push(k);
            tree[cap + i] = e.end;
        }
        for p in (1..cap).rev() {
            tree[p] = tree[2 * p].max(tree[2 * p + 1]);
        }
        Self { keys, cap, tree }
    }

    fn find_last(&self, node: usize, nl: usize, nr: usize, limit: usize, end: u64) -> Option<usize> {
        if nl >= limit || self.tree[node] < end {
            return None;
        }
        if nr - nl == 1 {
            return Some(nl);
        }
        let mid = (nl + nr) / 2;
        self.find_last(2 * node + 1, mid, nr, limit, end)
            .or_else(|| self.find_last(2 * node, nl, mid, limit, end))
    }

    fn find_key(&self, address: u64, end: u64) -> Option<(u64, usize)> {
        let limit = self.keys.partition_point(|k| *k <= (address, usize::MAX));
        if limit == 0 {
            return None;
        }
        let idx = self.find_last(1, 0, self.cap, limit, end)?;
        Some(self.keys[idx])
    }
}

struct Buffers {
    map: BTreeMap<(u64, usize), Entry>,
    sizes: BTreeMap<u64, usize>,
    index: std::sync::OnceLock<BufferIndex>,
}

impl Buffers {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            sizes: BTreeMap::new(),
            index: std::sync::OnceLock::new(),
        }
    }

    fn max_size(&self) -> u64 {
        self.sizes.last_key_value().map_or(0, |(&len, _)| len)
    }

    fn add_size(&mut self, len: u64) {
        *self.sizes.entry(len).or_insert(0) += 1;
    }

    fn sub_size(&mut self, len: u64) {
        if let std::collections::btree_map::Entry::Occupied(mut o) = self.sizes.entry(len) {
            if *o.get() <= 1 {
                o.remove();
            } else {
                *o.get_mut() -= 1;
            }
        }
    }

    fn insert_entry(&mut self, key: (u64, usize), entry: Entry) {
        let len = entry.end.saturating_sub(key.0);
        if let Some(prev) = self.map.insert(key, entry) {
            self.sub_size(prev.end.saturating_sub(key.0));
        }
        self.add_size(len);
        let _ = self.index.take();
    }

    fn remove_entry(&mut self, key: &(u64, usize)) -> Option<Entry> {
        let prev = self.map.remove(key)?;
        self.sub_size(prev.end.saturating_sub(key.0));
        let _ = self.index.take();
        Some(prev)
    }

    fn find_walk(&self, address: u64, end: u64) -> Option<(&(u64, usize), &Entry)> {
        let max = self.max_size();
        if max == 0 || end.saturating_sub(address) > max {
            return None;
        }
        let floor = end.saturating_sub(max);
        self.map
            .range((floor, 0)..=(address, usize::MAX))
            .rev()
            .find(|(_, e)| e.end >= end)
    }

    fn find_covering(&self, address: u64, end: u64, use_index: bool) -> Option<(&(u64, usize), &Entry)> {
        if !use_index {
            return self.find_walk(address, end);
        }
        let max = self.max_size();
        if max == 0 || end.saturating_sub(address) > max {
            return None;
        }
        let idx = self.index.get_or_init(|| BufferIndex::build(&self.map));
        let key = idx.find_key(address, end)?;
        self.map.get_key_value(&key)
    }
}

impl std::ops::Deref for Buffers {
    type Target = BTreeMap<(u64, usize), Entry>;
    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

fn find_index_on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_FIND_INDEX").is_none_or(|v| v != "0"));
    *ON
}

static BUFFERS: Striped<Buffers> =
    Striped::new(Buffers::new(), [Lock::Buffers, Lock::BuffersRead, Lock::BuffersWrite]);

/// The copies made on first use ([`lookup`], [`copy_ahead_of`]): one at a
/// time, with the table read. Before the switch, the table's one lock held
/// them (and every lookup with them); with it set, they also keep
/// [`constants_fresh`]'s look at the other buffers' copies whole.
static MAKING: Mutex<()> = Mutex::new(());

/// VIcky (roadmap A1): `VICTORY_BUFFERS_STRIPES=1|alt` (off by default).
/// The lookups of host copies (the title buffers', then the windows')
/// read their table on a stripe of their thread's ([`crate::stripes`])
/// instead of taking its one lock alone; the table's changes (a buffer
/// made or released, a window made or let go) take every stripe. Same
/// tables, same walks, same answers; only the locks differ. `alt`: twenty
/// seconds alone, twenty on stripes, in turn.
pub(crate) static BUFFERS_STRIPES: crate::alt::Alt =
    crate::alt::Alt::new("VICTORY_BUFFERS_STRIPES", "the tables of host copies are read on striped locks");

#[cfg(test)]
thread_local! {
    /// Tests: whether this thread reads on stripes, whatever the switch.
    pub(crate) static TEST_STRIPES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether a lookup reads its table on a stripe now.
#[inline]
fn striped() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_STRIPES.get() {
        return on;
    }
    BUFFERS_STRIPES.on()
}

/// Whether a reader may hold a stripe at all: then a change takes them
/// all. (Tests: always, as their threads choose their way themselves.)
#[inline]
fn stripes_set() -> bool {
    cfg!(test) || BUFFERS_STRIPES.set()
}

/// The title buffers' table, read by a lookup.
fn buffers_read() -> Reading<'static, Buffers> {
    BUFFERS.read(striped())
}

/// The title buffers' table, read alone (the rare walks over all of it).
fn buffers_alone() -> Reading<'static, Buffers> {
    BUFFERS.read(false)
}

static SHADOW_MAP_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn bump_map_epoch() {
    SHADOW_MAP_EPOCH.fetch_add(1, Ordering::Release);
}

#[inline]
pub(crate) fn map_epoch() -> u64 {
    SHADOW_MAP_EPOCH.load(Ordering::Acquire)
}

/// The title buffers' table, written.
fn buffers_written() -> Writing<'static, Buffers> {
    let w = BUFFERS.write(stripes_set());
    bump_map_epoch();
    w
}

/// VIcky (`VICTORY_LOT4_PROBE`, P1): every live host copy, of title buffers
/// and windows: its title start and bytes, whether it is in the card's
/// memory, whether it is a window.
pub(crate) fn lot4_copies() -> Vec<(u64, u64, bool, bool)> {
    let mut out: Vec<(u64, u64, bool, bool)> =
        buffers_alone().values().filter_map(|e| e.shadow.get()).map(|s| (s.start, s.len, s.card.is_some(), false)).collect();
    out.extend(LOOSE.read(false).values().map(|s| (s.start, s.len, s.card.is_some(), true)));
    out
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    buffers_written().insert_entry(
        (start, resource),
        Entry {
            end: start + len,
            shadow: std::sync::OnceLock::new(),
        },
    );
    crate::copy_ahead::declared(resource, start);
}

/// With [`crate::copy_ahead`]: makes the copy of the buffer `resource` at
/// `start` if the title has not let it go and no ask made the copy yet.
/// Returns its length and whether a copy was made.
pub(crate) fn copy_ahead_of(resource: usize, start: u64) -> Option<(u64, bool)> {
    let map = buffers_read();
    let key = (start, resource);
    let entry = map.get(&key)?;
    let len = entry.end - start;
    if entry.shadow.get().is_some() {
        return Some((len, false));
    }
    // In place in the constants heap as at a first use
    // (`VICTORY_INPLACE_CONSTANTS`).
    let (_, made) = made_in(&map, key, entry)?;
    Some((len, made))
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers_written().remove_entry(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    let Some(end) = address.checked_add(1) else {
        return None;
    };
    buffers_alone()
        .find_covering(address, end, find_index_on())
        .map(|(k, e)| (k.0, e.end - k.0))
}


/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write(stripes_set());
        bump_map_epoch();
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut buffers = buffers_written();
        let max = buffers.max_size();
        if max > 0 {
            let floor = at.saturating_sub(max);
            for (_, entry) in buffers.map.range_mut((floor, 0)..(end, 0)).rev() {
                if entry.end > at && entry.shadow.get().is_some_and(|s| s.place.is_some()) {
                    gone.extend(entry.shadow.take());
                }
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> =
        buffers_alone().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.read(false);
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// `VICTORY_STREAM_BOUND=1`: bounds unsized root SRV lookups (`find_stream`)
/// to the next texture in title memory within the 4 MiB cell (`>= 64 KiB`),
/// avoiding 4 MiB over-allocations when paired with `VICTORY_WINDOW_KB=256`.
fn stream_bound() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_STREAM_BOUND").is_some_and(|v| v == "1"));
    *ON
}

fn stream_len(address: u64, next: impl Fn(u64, u64) -> Option<u64>) -> Option<u64> {
    let limit = (address & !(WINDOW - 1)).checked_add(WINDOW)?;
    let next = next(address, limit)?;
    if next <= address {
        return None;
    }
    Some((next - address).max(64 << 10).min(limit - address))
}

pub(crate) fn find_stream(address: u64) -> Option<Arc<Shadow>> {
    if stream_bound()
        && let Some(len) = stream_len(address, |a, limit| {
            let spans = crate::descriptor::host::next_start(a, limit);
            let placed = crate::resource::placed_next(a, limit, 4096, 15_000);
            spans.into_iter().chain(placed).min()
        })
    {
        return find(address, len);
    }
    find(address, 1)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// VIcky (`VICTORY_WINDOW_RUNS`): the copy a root constant buffer view at
/// `address` reads. A title buffer's copy as [`find`] finds it for one byte
/// (the innermost that holds `address`); outside buffers, the window of an
/// ask of 64 KiB, what a constant buffer view reads at most, cut at the
/// 4 MiB line as the old window was: a window cut to its mapped run then
/// holds all the constants. Without the switch, exactly `find(address, 1)`.
pub(crate) fn find_constants(address: u64) -> Option<Arc<Shadow>> {
    if !runs::on() {
        return find(address, 1);
    }
    let map = buffers_read();
    let found = address
        .checked_add(1)
        .and_then(|end| map.find_covering(address, end, find_index_on()));
    let Some((&key, entry)) = found else {
        drop(map);
        let top = (address & !(WINDOW - 1)) + WINDOW;
        runs::CONSTANT_ASKS.fetch_add(1, Ordering::Relaxed);
        return loose(address, address.saturating_add(runs::CONSTANTS).min(top), false, true);
    };
    if let Some(shadow) = entry.shadow.get() {
        return Some(shadow.clone());
    }
    made_in(&map, key, entry).map(|(shadow, _)| shadow)
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let map = buffers_read();
    let found = map.find_covering(address, end, find_index_on());
    let Some((&key, entry)) = found else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    if let Some(shadow) = entry.shadow.get() {
        return Some(shadow.clone());
    }
    made_in(&map, key, entry).map(|(shadow, _)| shadow)
}

/// The copy of the title buffer `key` (`entry` in `map`, which is read),
/// made now if no other thread made it meanwhile: under [`MAKING`], as
/// under the table's one lock before. Also whether this call made it.
fn made_in(map: &BTreeMap<(u64, usize), Entry>, key: (u64, usize), entry: &Entry) -> Option<(Arc<Shadow>, bool)> {
    let _making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = entry.shadow.get() {
        return Some((shadow.clone(), false));
    }
    let fresh = constants_fresh(map, key);
    let shadow = make_copy(entry.end - key.0, key, fresh)?;
    // (Set: only the holder of `MAKING` sets one, and none had.)
    let _ = entry.shadow.set(shadow.clone());
    bump_map_epoch();
    Some((shadow, true))
}

/// With `VICTORY_INPLACE_CONSTANTS`, for the title buffer `key` if it has
/// no copy yet: whether no title buffer in its pages has one either (the
/// constants heap opens a region only then: one memory, one form,
/// `crate::inplace::place_constants`).
fn constants_fresh(map: &BTreeMap<(u64, usize), Entry>, key: (u64, usize)) -> bool {
    crate::inplace::constants_on()
        && map.get(&key).is_some_and(|entry| entry.shadow.get().is_none())
        && {
            let (at, to) = crate::inplace::pages_of_range(key.0, map.get(&key).map_or(0, |entry| entry.end - key.0));
            let copied = |entry: &Entry| entry.shadow.get().is_some_and(|s| !s.in_place());
            !map.range((at, 0)..(to, 0)).any(|(_, entry)| copied(entry))
                && !map.range(..(at, 0)).rev().take(256).any(|(_, entry)| entry.end > at && copied(entry))
        }
}

/// Makes the host copy of the title buffer `key` (`len` bytes; its entry
/// has none yet), for its entry: on first use ([`lookup`]) or, with
/// [`crate::copy_ahead`], when the title declares the buffer. `fresh`:
/// [`constants_fresh`].
fn make_copy(len: u64, key: (u64, usize), fresh: bool) -> Option<Arc<Shadow>> {
    // The title's constants heap, and what lies inside it, in place
    // whatever its size (`crate::inplace::constants_on`).
    if let Some(placed) = crate::inplace::place_constants(key.0, len, fresh) {
        return Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
    }
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && size >= card_limits().0;
    if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
        return Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
    }
    let (buffer, data) = host()?.shared_buffer(size)?;
    crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
    // A big one, with `cards`: shaders get a buffer in the card's own
    // memory, and the one just made is the CPU's side.
    let (buffer, card) = match card_for(size) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
            if size < 1 << 20 {
                // Only with `VICTORY_CARD_BUFFERS_MIN_KB` (some 3,700
                // of them): the first 32, then every 256th.
                let n = CARD_SMALL[0].fetch_add(1, Ordering::Relaxed) + 1;
                let bytes = CARD_SMALL[1].fetch_add(size, Ordering::Relaxed) + size;
                if n <= 32 || n.is_multiple_of(256) {
                    tracing::info!(
                        start = format_args!("{:#x}", key.0),
                        len,
                        "a buffer's host copy under 1 MiB is in the card's memory (VICTORY_CARD_BUFFERS_MIN_KB): {n} such \
                         copies so far, {} MB",
                        bytes >> 20
                    );
                }
            } else {
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
            }
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size,
                dense: Dense::new(size),
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{:#x}", key.0),
            len,
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{:#x}", key.0),
            len,
            "buffer copied to the host"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        cardlist::carded(&shadow);
    }
    Some(shadow)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Default cross-cell reach in KiB for unsized root views (`2.5 MiB`, strictly
/// above the `2.4 MB` longest mesh vertex stream offset observed in retail titles).
const DEFAULT_REACH_KB: u64 = 2560;

/// What an ask without a length can read past the end of its 4 MiB cell, in
/// bytes: `2.5 MiB` unless `VICTORY_WINDOW_REACH_KB` says otherwise (a
/// multiple of 64 up to 4096; `0` restores strict 4 MiB cell clipping).
///
/// Root SRVs/UAVs have no byte length on Xbox, and `draw.rs` binds each root
/// view as a bounded raw descriptor of `shadow.left(address)` bytes. Titles
/// bind a mesh's vertex stream block (`positions`, `normals`, `UVs`,
/// `part numbers`, up to `2.4 MB` apart) as an unsized root SRV: clipping a
/// window at `cell + 4 MiB` zeroes the upper streams of any block starting in
/// the upper half of a cell, collapsing vehicle bodies and character torsos to
/// the origin while smaller tire/hair sub-meshes still render.
pub(crate) fn reach() -> u64 {
    static REACH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *REACH.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_REACH_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        reach_of(kb)
    })
}

fn reach_of(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb % 64 == 0 && kb <= 4096 => kb << 10,
        _ => DEFAULT_REACH_KB << 10,
    }
}

fn unsized_window(address: u64, reach: u64) -> (u64, u64) {
    (address & !(WINDOW - 1), WINDOW + reach)
}

fn named_window(address: u64, end: u64, unsized_ask: bool, grid: u64, reach: u64) -> (u64, u64) {
    let long = unsized_window(address, reach);
    if unsized_ask {
        return long;
    }
    let sized = window_of(address, end, grid);
    if sized == (long.0, WINDOW) { long } else { sized }
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64, reach: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len + reach - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid,
/// tails, or VIcky's mapped runs, [`runs`]): only then is there more than
/// one window to choose from.
fn fine() -> bool {
    runs::on() || tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read(false);
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(
    windows: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
    reach: u64,
) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len + reach)
        .min()
}

/// VIcky (H2b): the kind of ask a lookup of title memory serves, noted on a
/// window it makes ([`Shadow::first_asker`]) for `VICTORY_WINDOW_CENSUS`'s
/// line ([`asking`]). Not told: [`Asker::Other`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Asker {
    Other = 0,
    RootSrv,
    RootCbv,
    RootUav,
    /// A draw's vertex or index buffer.
    Vertex,
    /// Indirect arguments and their count.
    Indirect,
    /// A buffer view in a descriptor slot (made, or brought up to date by
    /// the pass over the heap).
    Slot,
}

/// [`Asker`]'s names, in its order.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
pub(crate) const ASKERS: [&str; 7] = ["other", "root SRV", "root CBV", "root UAV", "vertex/index", "indirect", "slot view"];

thread_local! {
    /// The kind of ask this thread's lookups serve now ([`asking`]).
    static ASKER: std::cell::Cell<u8> = const { std::cell::Cell::new(Asker::Other as u8) };
}

/// Runs `look` (lookups of title memory) as asks of kind `who`.
pub(crate) fn asking<R>(who: Asker, look: impl FnOnce() -> R) -> R {
    let was = ASKER.replace(who as u8);
    let found = look();
    ASKER.set(was);
    found
}

/// The kind of ask this thread's lookups serve now.
fn asker() -> u8 {
    ASKER.get()
}

/// Copies of title memory outside buffers, by (start, length). VIcky
/// (`VICTORY_BUFFERS_STRIPES`): read on stripes as [`BUFFERS`].
static LOOSE: Striped<BTreeMap<(u64, u64), Arc<Shadow>>> =
    Striped::new(BTreeMap::new(), [Lock::Loose, Lock::LooseRead, Lock::LooseWrite]);

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    // VIcky (`VICTORY_WINDOW_RUNS`): the mapped run around the ask.
    if runs::on() {
        return runs::loose(address, end, unsized_ask, any);
    }
    let reach = reach();
    let (cell, _) = window_of(address, end, WINDOW);
    let named = named_window(address, end, unsized_ask, window(), reach);
    let choose = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| {
        if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end, reach).unwrap_or_else(|| tail_of(address, end, reach))
        } else if any && fine() && !unsized_ask {
            // The windows that begin in the ask's cell at or below the ask
            // (one that begins in a cell below and reaches this far is
            // passed over: the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        }
    };
    // VIcky (`VICTORY_BUFFERS_STRIPES`): found with the table read; one to
    // make is made with it written, the window chosen again (read on a
    // stripe, another thread may have made it meanwhile; read alone, the
    // whole lock was kept, as the one lock was before).
    let map = LOOSE.read(striped());
    let (start, len) = choose(&map);
    if let Some(shadow) = map.get(&(start, len)) {
        note_ask(shadow, address, end, unsized_ask);
        return Some(shadow.clone());
    }
    let mut map = map.upgrade(stripes_set());
    bump_map_epoch();
    let (start, len) = choose(&map);
    if let Some(shadow) = map.get(&(start, len)) {
        note_ask(shadow, address, end, unsized_ask);
        return Some(shadow.clone());
    }
    make_window(&mut map, start, len, address, end, unsized_ask)
}

#[derive(Clone, Copy, Default)]
struct ListShadowEntry {
    ref_ep: u64,
    map_ep: u64,
    kind: u8,
    address: u64,
    len: u64,
    gpu: u64,
}

thread_local! {
    static TLS_LIST_SHADOW: std::cell::Cell<[ListShadowEntry; 256]> =
        const { std::cell::Cell::new([ListShadowEntry {
            ref_ep: 0,
            map_ep: 0,
            kind: 0,
            address: 0,
            len: 0,
            gpu: 0,
        }; 256]) };
}

#[inline]
fn list_shadow_slot(kind: u8, address: u64, len: u64) -> usize {
    let h = address
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(17)
        ^ len.wrapping_mul(0x517c_c1b7_2722_0a95)
        ^ u64::from(kind).wrapping_mul(0x2545_f491_4f6c_dd1d);
    ((h >> 56) as usize) ^ ((h as usize) & 0xff)
}

/// Fast-path vertex/index lookup + per-list refresh (`Asker::Vertex`, `find_any`),
/// hitting a 256-slot thread-local L1 cache when `list.refresh_epoch()` and
/// [`map_epoch`] are unchanged so `BUFFERS`/`LOOSE` locks, `Arc<Shadow>` atomic
/// refcount bouncing, and `list.deferred` locking are all bypassed on repeat binds.
pub(crate) fn refresh_any_gpu(list: &crate::host::HostList, address: u64, len: u64) -> Option<u64> {
    const KIND_ANY: u8 = 1;
    let ref_ep = list.refresh_epoch();
    let map_ep = map_epoch();
    let idx = list_shadow_slot(KIND_ANY, address, len);
    let cached = TLS_LIST_SHADOW.with(|c| {
        // SAFETY: thread-local `Cell` accessed non-reentrantly as a slice.
        let arr = unsafe { &*c.as_ptr() };
        let e = arr[idx];
        (e.ref_ep == ref_ep
            && e.map_ep == map_ep
            && e.kind == KIND_ANY
            && e.address == address
            && e.len == len)
            .then_some(e.gpu)
    });
    if let Some(gpu) = cached {
        return Some(gpu);
    }
    let shadow = asking(Asker::Vertex, || find_any(address, len))?;
    shadow.refresh(list, address, len);
    let gpu = shadow.gpu(address);
    if list.refresh_epoch() == ref_ep && map_epoch() == map_ep {
        TLS_LIST_SHADOW.with(|c| {
            // SAFETY: thread-local `Cell` updated non-reentrantly.
            let arr = unsafe { &mut *c.as_ptr() };
            arr[idx] = ListShadowEntry {
                ref_ep,
                map_ep,
                kind: KIND_ANY,
                address,
                len,
                gpu,
            };
        });
    }
    Some(gpu)
}

/// Fast-path root CBV/SRV lookup + per-list refresh (`find_constants` / `find_stream`).
/// Unaligned root CBVs copy into per-draw scratch and are never cached in `TLS_LIST_SHADOW`.
pub(crate) fn refresh_root_view_gpu(
    list: &crate::host::HostList,
    address: u64,
    srv: bool,
    limit: u64,
) -> Option<u64> {
    let kind = if srv { 2u8 } else { 3u8 };
    let ref_ep = list.refresh_epoch();
    let map_ep = map_epoch();
    let idx = list_shadow_slot(kind, address, limit);
    let cached = TLS_LIST_SHADOW.with(|c| {
        // SAFETY: thread-local `Cell` accessed non-reentrantly.
        let arr = unsafe { &*c.as_ptr() };
        let e = arr[idx];
        (e.ref_ep == ref_ep
            && e.map_ep == map_ep
            && e.kind == kind
            && e.address == address
            && e.len == limit)
            .then_some(e.gpu)
    });
    if let Some(gpu) = cached {
        return Some(gpu);
    }
    let asker = if srv { Asker::RootSrv } else { Asker::RootCbv };
    let shadow = asking(asker, || {
        if srv {
            find_stream(address)
        } else {
            find_constants(address)
        }
    })?;
    let len = shadow.left(address).min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu.is_multiple_of(256) {
        shadow.refresh(list, address, len);
        if list.refresh_epoch() == ref_ep && map_epoch() == map_ep {
            TLS_LIST_SHADOW.with(|c| {
                // SAFETY: thread-local `Cell` updated non-reentrantly.
                let arr = unsafe { &mut *c.as_ptr() };
                arr[idx] = ListShadowEntry {
                    ref_ep,
                    map_ep,
                    kind,
                    address,
                    len: limit,
                    gpu,
                };
            });
        }
        return Some(gpu);
    }
    let (scratch_gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize);
    Some(scratch_gpu)
}

/// Notes an ask of `[address, end)` on the window `shadow` that serves it.
/// Under the table's lock, with the handing out: see `let_go_idle`.
fn note_ask(shadow: &Shadow, address: u64, end: u64, unsized_ask: bool) {
    shadow.used.store(crate::host::moment(), Ordering::Relaxed);
    shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    if unsized_ask {
        shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
    }
}

/// Makes the window `(start, len)` for an ask of `[address, end)` and puts
/// it in `map` (the table of windows, written).
fn make_window(
    map: &mut BTreeMap<(u64, u64), Arc<Shadow>>,
    start: u64,
    len: u64,
    address: u64,
    end: u64,
    unsized_ask: bool,
) -> Option<Arc<Shadow>> {
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::inplace::place_for(start, len, true) {
        let mut shadow = Shadow::placed(placed, start, len, true);
        shadow.first_asker = asker();
        let shadow = Arc::new(shadow);
        note_ask(&shadow, address, end, unsized_ask);
        map.insert((start, len), shadow.clone());
        window_made((start, len));
        return Some(shadow);
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size: len,
                dense: Dense::new(len),
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    shadow.first_asker = asker();
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        cardlist::carded(&shadow);
    }
    note_ask(&shadow, address, end, unsized_ask);
    map.insert((start, len), shadow.clone());
    window_made((start, len));
    Some(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `own_bytes`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    if len == 0 {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_OWN_COPY=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{DEFAULT_REACH_KB, WINDOW, cover, grid, holder, longest_tail, named_window, reach_of, tail_of, window_of};

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1, 0), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000, 0), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1, 0), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1, 0), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1, 0), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1, 0), Some((cell, WINDOW)));
        // With cross-cell reach, tails extend `reach` bytes into the next cell.
        let r = DEFAULT_REACH_KB << 10;
        assert_eq!(tail_of(ask, ask + 1, r), (cell + 0x10_0000, WINDOW + r - 0x10_0000));
        assert_eq!(
            longest_tail([(cell, WINDOW + r), (cell + 0x8_0000, WINDOW + r - 0x8_0000)].into_iter(), ask, ask + 1, r),
            Some((cell, WINDOW + r))
        );
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    #[test]
    fn reach_setting_and_named_window_hold_cross_cell_mesh_streams() {
        let def = DEFAULT_REACH_KB << 10;
        assert_eq!(reach_of(None), def);
        assert_eq!(reach_of(Some(0)), 0);
        assert_eq!(reach_of(Some(2048)), 2 << 20);
        assert_eq!(reach_of(Some(2560)), def);
        assert_eq!(reach_of(Some(4096)), WINDOW);
        for bad in [1, 32, 100, 4160, 8192] {
            assert_eq!(reach_of(Some(bad)), def, "{bad}");
        }
        let cell = 0xd_1200_0000u64;
        let near_end = cell + WINDOW - (128 << 10);
        let (start, len) = named_window(near_end, near_end + 1, true, WINDOW, def);
        assert_eq!((start, len), (cell, WINDOW + def));
        assert!((start + len) - near_end > 2_500_000, "holds >2.4 MB mesh stream block near cell end");
        // Whole-cell sized ask shares the cell's long window; finer-grid and cross-cell asks keep theirs.
        assert_eq!(named_window(near_end, near_end + 4096, false, WINDOW, def), (cell, WINDOW + def));
        assert_eq!(named_window(near_end, near_end + 4096, false, 256 << 10, def), (cell + WINDOW - (256 << 10), 256 << 10));
        assert_eq!(named_window(near_end, cell + WINDOW + 64, false, WINDOW, def), (cell, 2 * WINDOW));
    }
}

#[cfg(test)]
mod card_merge_tests {
    use super::{Both, Card, Dense, PAGE, SentNotes, Shadow, WholePage, whole_overwritten};
    use std::sync::Mutex;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;

    /// `VICTORY_SKIP_WC_BACK` (`crate::census::skip_wc_back`), on a real
    /// copy in the card's memory: a refresh over a page whose shaders'
    /// bytes were left on the card takes only what the title changed there
    /// into the CPU's side and up (the card keeps its bytes beside them);
    /// the pages around go in and up whole, as before.
    #[test]
    fn a_refresh_over_bytes_left_on_the_card_sends_only_the_titles_changes() {
        let _warp = crate::test_warp::hold();
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 3 * PAGE;
        let content: Vec<u8> = (0..LEN).map(|i| (i * 3 + i / 977) as u8).collect();
        let mut title = content.clone();
        let mut side = content.clone();
        let start = title.as_ptr() as usize;
        // A page wholly inside the copy, at offset `at`.
        let at = (start / PAGE + 1) * PAGE - start;
        let at = if at < 16 { at + PAGE } else { at };
        let (before, inside, after) = (at - 10, at + 1000, at + PAGE + 10);
        for i in [before, inside, after] {
            title[i] ^= 0x77;
        }
        let mut shadow = Shadow::new(buffer, side.as_mut_ptr(), 0, start as u64, LEN as u64);
        shadow.card = Some(Card {
            staging,
            before: Mutex::new(None),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            // 0: no card bytes counted (`Drop` takes them off again).
            size: 0,
            dense: Dense::default(),
        });
        crate::census::left_for_test(shadow.id, Some((start + at + 100, start + at + 200)));
        let copied = shadow.copy(start, start + LEN, #[cfg(feature = "diagnostics")] None);
        let dirty = shadow.card.as_ref().map(|c| c.dirty.lock().unwrap().ranges.clone()).unwrap_or_default();
        crate::census::left_for_test(shadow.id, None);
        drop(shadow);
        assert_eq!(copied, LEN);
        assert_eq!(side, title, "every byte the title changed is in the CPU's side");
        assert_eq!(dirty, vec![(0, at), (inside, inside + 1), (at + PAGE, LEN)]);
    }

    /// A plain buffer on the software adapter: what a copy's `buffer` and
    /// its card's `staging` are; the merge never touches them.
    fn warp_buffer() -> Option<ID3D12Resource> {
        // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let device = device?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64 << 10,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .ok()?;
            buffer
        }
    }

    /// The mixed landing the fetch inside flights must survive, on a real
    /// copy in the card's memory and its merge (`Shadow::card_merge_relay`):
    /// flights 5, 6, 7 in the air; 5 lands the old way with the queue's
    /// count at 7; the title wrote a byte that went up in send 7 into a
    /// piece flight 6's shaders write; 6 then lands from its own slot, which
    /// holds that byte as it was before send 7. The notes of sends are
    /// dropped as `card_dirty` drops them, below the mark the old-way fetch
    /// sets (`crate::host::fallback_fetched_mark`): with the mark at the
    /// landed plans' send the title's byte survives and the shader's write
    /// lands; with the mark at the fetch's count (as before the fix) the
    /// title's byte is put back to the card's older one.
    #[test]
    fn a_title_byte_sent_after_a_flight_survives_its_slot() {
        let _warp = crate::test_warp::hold();
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let (title_byte, shader_byte) = (100usize, 200usize);
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let land = |mark: u64| -> Vec<u8> {
            let mut title = content.clone();
            let mut side = content.clone();
            // The title's byte, refreshed into the CPU's side and sent up in send 7.
            title[title_byte] ^= 0x5a;
            side[title_byte] = title[title_byte];
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title.as_ptr() as u64, LEN as u64);
            shadow.card = Some(Card {
                staging: staging.clone(),
                before: Mutex::new(None),
                dirty: Mutex::default(),
                sent: Mutex::new(SentNotes(vec![(7, vec![(title_byte, title_byte + 1)])])),
                // 0: no card bytes counted (`Drop` takes them off again).
                size: 0,
                dense: Dense::default(),
            });
            // As `card_dirty` with the mark set by the old-way fetch.
            if let Some(card) = &shadow.card {
                card.sent.lock().unwrap().drop_up_to(mark);
            }
            // Flight 6's slot: the card's bytes behind its lists, before send 7.
            let mut slot = content.clone();
            slot[shader_byte] ^= 0xc3;
            let written = shadow.card_merge_relay(0, &slot, 6, &mut Vec::new());
            assert!(written > 0);
            drop(shadow);
            title
        };
        let fixed = land(crate::host::fallback_fetched_mark(true, 7, Some(5)));
        assert_eq!(fixed[title_byte], content[title_byte] ^ 0x5a, "the title's byte was lost");
        assert_eq!(fixed[shader_byte], content[shader_byte] ^ 0xc3, "the shader's write did not land");
        // The mark at the fetch's count: the note of send 7 is gone and the
        // older card byte is taken for a shader's write.
        let before = land(7);
        assert_eq!(before[title_byte], content[title_byte]);
    }

    /// VIcky (`crate::fence::sent`), on a real copy in the PC's memory and
    /// its relay merge (`Shadow::relay_merge_as`): flight F's shaders wrote
    /// a run of bytes and one more; the title, told F was done, rewrote one
    /// of F's bytes and one of its own; a byte it put into the copy while
    /// the value was ahead was written again by F afterwards. With the value
    /// ahead the title's bytes stay and F's others arrive, whether the
    /// whole stretch or the card's words only are stored; without it (the
    /// relay's rule) the bytes both changed are the card's.
    ///
    /// The bytes kept as the title's put up at the landing ("The bytes kept
    /// as the title's go up at the landing"): they go into the copy and the
    /// snapshot, those not noted yet are noted for the stretch, and the
    /// next preparing's compare (title memory against the snapshot) finds
    /// only the title's own byte, as after a merge under the relay's rule;
    /// left as they were, it finds them too. A later merge takes nothing
    /// back either way.
    #[test]
    fn a_pc_copy_keeps_the_title_bytes_while_a_value_is_ahead() {
        let _warp = crate::test_warp::hold();
        let Some(buffer) = warp_buffer() else {
            return;
        };
        const LEN: usize = 4096;
        let base: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let (both_byte, own_byte, put_byte, lone_byte) = (120usize, 2000usize, 500usize, 300usize);
        type Landed = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<(usize, usize, u64)>);
        let land = |both: Both, put_period: u64, exact: bool, put_up: usize| -> Landed {
            let mut title = base.clone();
            let mut copy = base.clone();
            let mut snapshot = base.clone();
            // F's shaders: 100..140 and one byte apart.
            for at in (100..140).chain([lone_byte]) {
                copy[at] ^= 0xc3;
            }
            // The title, after the value was published.
            title[both_byte] ^= 0x5a;
            title[own_byte] ^= 0x5a;
            // Put into the copy and the snapshot while ahead, then written
            // again by F's shader.
            title[put_byte] ^= 0x11;
            snapshot[put_byte] = title[put_byte];
            copy[put_byte] = title[put_byte] ^ 0xc3;
            let shadow = Shadow::new(buffer.clone(), copy.as_mut_ptr(), 0, title.as_ptr() as u64, LEN as u64);
            *shadow.before.lock().unwrap() = Some(snapshot);
            *shadow.put_ahead.lock().unwrap() = vec![(put_byte, put_byte + 1, put_period)];
            let period = (both != Both::Card).then_some(3);
            let (mut now, mut scratch) = (Vec::new(), Vec::new());
            let mut written = 0;
            for piece in (0..LEN).step_by(1024) {
                written += shadow.relay_merge_as(piece, 1024, &mut now, &mut scratch, || (both, period), exact, put_up);
            }
            assert!(written > 0);
            // A later flight's merge, the card having written nothing new:
            // nothing is taken back.
            let merged = title.clone();
            for piece in (0..LEN).step_by(1024) {
                written = shadow.relay_merge_as(piece, 1024, &mut now, &mut scratch, || (both, period), exact, put_up);
                assert_eq!(written, 0, "{both:?}, put up {put_up}");
            }
            assert_eq!(title, merged);
            let snapshot = shadow.before.lock().unwrap().take().unwrap();
            let notes = shadow.put_ahead.lock().unwrap().clone();
            drop(shadow);
            (title, copy, snapshot, notes)
        };
        for exact in [false, true] {
            for put_up in [0, 64] {
                let (title, ..) = land(Both::Title, 3, exact, put_up);
                for at in (100..140).chain([lone_byte]).filter(|&at| at != both_byte) {
                    assert_eq!(title[at], base[at] ^ 0xc3, "F's byte at {at} (exact {exact}, put up {put_up})");
                }
                assert_eq!(title[both_byte], base[both_byte] ^ 0x5a, "the title's rewrite of F's byte (exact {exact})");
                assert_eq!(title[own_byte], base[own_byte] ^ 0x5a, "the title's own byte (exact {exact})");
                assert_eq!(title[put_byte], base[put_byte] ^ 0x11, "the title's byte put in (exact {exact})");
            }
        }
        // The next preparing's compare after the relay's rule: the title's
        // own byte only.
        let (title, _, snapshot, _) = land(Both::Card, 3, false, 64);
        let after_card = super::changed_runs(&title, &snapshot);
        assert_eq!(after_card, vec![(own_byte, 1)]);
        // Kept as the title's and put up: the same, and the copy holds the
        // title's bytes; the byte put in before is not noted twice.
        let (title, copy, snapshot, notes) = land(Both::Title, 3, false, 64);
        assert_eq!(super::changed_runs(&title, &snapshot), after_card);
        for at in [both_byte, put_byte] {
            assert_eq!((copy[at], snapshot[at]), (title[at], title[at]), "the title's byte at {at}");
        }
        assert_eq!(copy[110], base[110] ^ 0xc3, "F's byte in the copy is left alone");
        assert_eq!(notes, vec![(put_byte, put_byte + 1, 3), (both_byte, both_byte + 1, 3)]);
        // Left as they were (VICTORY_FENCE_SENT_PUT_UP=0): found again.
        let (title, copy, snapshot, notes) = land(Both::Title, 3, false, 0);
        assert_eq!(super::changed_runs(&title, &snapshot), vec![(both_byte, 1), (put_byte, 1), (own_byte, 1)]);
        assert_eq!(copy[both_byte], base[both_byte] ^ 0xc3);
        assert_eq!(notes, vec![(put_byte, put_byte + 1, 3)]);
        // A note of an earlier stretch does not hold.
        let (title, ..) = land(Both::Title, 2, false, 64);
        assert_eq!(title[put_byte], base[put_byte] ^ 0x11 ^ 0xc3);
        // The relay's rule without a value ahead: the card's.
        let (title, ..) = land(Both::Card, 3, false, 64);
        assert_eq!(title[both_byte], base[both_byte] ^ 0xc3);
        assert_eq!(title[own_byte], base[own_byte] ^ 0x5a, "a byte only the title changed stays under any rule");
        assert_eq!(title[put_byte], base[put_byte] ^ 0x11 ^ 0xc3);
    }

    /// VIcky (`crate::fence::sent`), on a real copy in the card's memory and
    /// its relay merge (`Shadow::card_merge_relay_as`): a byte both a
    /// flight's shader and the title changed is the title's with a value
    /// published ahead, the card's without.
    ///
    /// The CPU's side takes the card's byte under the relay's rule (it
    /// mirrors the card's side). Under the title's, with the bytes kept as
    /// the title's put up ("The bytes kept as the title's go up at the
    /// landing"), it takes the title's and the runs are noted to go up, so
    /// the next preparing's compare (`merge_under_writes`: title memory
    /// against the CPU's side, [`super::under_runs`]) finds what it finds
    /// after the relay's rule; left as they were, or past the most runs a
    /// stretch puts up, it finds them too. A run the merge leaves out (still
    /// to go up, or sent after the fetch) is never put up.
    #[test]
    fn a_card_copy_keeps_the_title_bytes_while_a_value_is_ahead() {
        let _warp = crate::test_warp::hold();
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let content: Vec<u8> = (0..LEN).map(|i| (i * 5 + 1) as u8).collect();
        let (both_byte, both_too, card_byte, own_byte) = (100usize, 150usize, 200usize, 300usize);
        type Landed = (Vec<u8>, Vec<u8>, Vec<(usize, usize)>);
        let land = |both: Both, put_up: usize, skip: Vec<(usize, usize)>| -> Landed {
            let mut title = content.clone();
            let mut side = content.clone();
            title[both_byte] ^= 0x5a;
            title[both_too] ^= 0x5a;
            title[own_byte] ^= 0x5a;
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title.as_ptr() as u64, LEN as u64);
            shadow.card = Some(Card {
                staging: staging.clone(),
                before: Mutex::new(None),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                // 0: no card bytes counted (`Drop` takes them off again).
                size: 0,
                dense: Dense::default(),
            });
            let mut slot = content.clone();
            slot[both_byte] ^= 0xc3;
            slot[both_too] ^= 0xc3;
            slot[card_byte] ^= 0xc3;
            let (first, last) = (both_byte, card_byte);
            let mut scratch = vec![0u8; last + 1 - first];
            assert!(crate::host::read_into((title.as_ptr() as usize + first) as *const u8, &mut scratch));
            // SAFETY: inside `side`, which the shadow maps; nothing else
            // touches it meanwhile.
            let held = unsafe { std::slice::from_raw_parts_mut(side.as_mut_ptr().add(first), last + 1 - first) };
            let written = shadow.card_merge_relay_as(
                first,
                &slot[first..=last],
                held,
                skip,
                &mut scratch,
                true,
                || (both, Some(1)),
                false,
                put_up,
            );
            assert!(written > 0);
            let dirty = shadow.card.as_ref().map(|c| c.dirty.lock().unwrap().ranges.clone()).unwrap_or_default();
            drop(shadow);
            (title, side, dirty)
        };
        let (title, side, dirty) = land(Both::Card, 64, Vec::new());
        assert_eq!(title[both_byte], content[both_byte] ^ 0xc3, "the relay's rule: the card's");
        assert_eq!(title[own_byte], content[own_byte] ^ 0x5a);
        assert_eq!(side[both_byte], content[both_byte] ^ 0xc3);
        assert!(dirty.is_empty(), "nothing goes up under the relay's rule");
        let after_card = super::under_runs(&title, &side);
        assert_eq!(after_card, vec![(own_byte, 1)]);
        for put_up in [0, 1, 64] {
            let (title, side, dirty) = land(Both::Title, put_up, Vec::new());
            assert_eq!(title[both_byte], content[both_byte] ^ 0x5a, "the title's byte stays (put up {put_up})");
            assert_eq!(title[both_too], content[both_too] ^ 0x5a);
            assert_eq!(title[card_byte], content[card_byte] ^ 0xc3, "the card's byte arrives");
            assert_eq!(title[own_byte], content[own_byte] ^ 0x5a);
            assert_eq!(side[card_byte], content[card_byte] ^ 0xc3);
            if put_up >= 2 {
                assert_eq!((side[both_byte], side[both_too]), (title[both_byte], title[both_too]), "put up");
                assert_eq!(dirty, vec![(both_byte, both_byte + 1), (both_too, both_too + 1)]);
                assert_eq!(super::under_runs(&title, &side), after_card, "nothing more than under the relay's rule");
            } else {
                // Off, or two runs past the most: left as they were.
                assert_eq!(side[both_byte], content[both_byte] ^ 0xc3, "put up {put_up}");
                assert!(dirty.is_empty());
                assert_eq!(super::under_runs(&title, &side), vec![(both_byte, 1), (both_too, 1), (own_byte, 1)]);
            }
        }
        // The first byte is left out of the merge (still to go up): it is
        // neither merged nor put up; the other is.
        let (title, side, dirty) = land(Both::Title, 64, vec![(both_byte, both_byte + 1)]);
        assert_eq!((title[both_byte], side[both_byte]), (content[both_byte] ^ 0x5a, content[both_byte]));
        assert_eq!(side[both_too], title[both_too]);
        assert_eq!(dirty, vec![(both_too, both_too + 1)]);
    }

    #[test]
    fn unreadable_title_updates_only_unskipped_reference_bytes() {
        let Some(buffer) = warp_buffer() else { return };
        let mut title = [0x20; 8];
        let mut held = [0x40; 8];
        let mut scratch = [0xde; 8];
        let gpu = [1, 2, 3, 4, 5, 6, 7, 8];
        let shadow = Shadow::new(buffer, held.as_mut_ptr(), 0, title.as_mut_ptr() as u64, 8);
        let wrote = shadow.card_merge_relay_as(
            0,
            &gpu,
            &mut held,
            vec![(1, 3), (5, 6)],
            &mut scratch,
            false,
            || panic!("an unreadable title must not select a title merge rule"),
            false,
            64,
        );
        assert_eq!(wrote, 0);
        assert_eq!(title, [0x20; 8]);
        assert_eq!(held, [1, 0x40, 0x40, 4, 5, 0x40, 7, 8]);
    }

    /// VIcky (`VICTORY_DENSE_PAGE_WHOLE`), on a real copy in the card's
    /// memory: a dense page the title rewrote goes into the CPU's side
    /// whole, as title memory has it, and up as one range; it is noted as
    /// taken and as sent whole with its send; a landing of a flight sent
    /// before that send whose compare flagged the piece is counted as a
    /// whole page written by shaders, one sent with it or after is not.
    #[test]
    fn a_dense_page_goes_up_whole_and_a_flight_before_it_is_counted() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};
        let _warp = crate::test_warp::hold();
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 2 * PAGE;
        let content: Vec<u8> = (0..LEN).map(|i| (i * 11 + 5) as u8).collect();
        let mut title = content.clone();
        // A field of every 12-byte record rewritten, as the title's table.
        for i in (4..LEN).step_by(12) {
            title[i] ^= 0x3c;
        }
        let mut side = content.clone();
        let start = title.as_ptr() as usize;
        let mut shadow = Shadow::new(buffer, side.as_mut_ptr(), 0, start as u64, LEN as u64);
        let pieces = || (0..4).map(|_| AtomicU64::new(0)).collect();
        shadow.card = Some(Card {
            staging,
            before: Mutex::new(None),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            // 0: no card bytes counted (`Drop` takes them off again).
            size: 0,
            dense: Dense {
                made: 0,
                flagged: pieces(),
                whole: pieces(),
            },
        });
        let shadow = Arc::new(shadow);
        // The page that holds the copy's first byte, from that byte on.
        let page = start / PAGE;
        let hi = ((page + 1) * PAGE).min(start + LEN);
        let n = hi - start;
        let whole = WholePage {
            lo: start,
            hi,
            page,
            now: 77,
            all: true,
            first: false,
        };
        let order = 9;
        assert_eq!(shadow.card_put_whole(vec![whole], order), 1);
        assert_eq!(side[..n], title[..n], "the CPU's side takes the page whole");
        assert_eq!(side[n..], content[n..], "nothing past the page");
        let card = shadow.card.as_ref().unwrap();
        assert_eq!(card.dirty.lock().unwrap().ranges, [(0, n)], "one range goes up");
        assert_eq!(card.dense.whole[0].load(Ordering::Relaxed), order);
        assert_eq!(shadow.copied.lock().unwrap()[0], 77, "taken");
        // Flight 8 was in the air (sent before send 9); flights 9 and 10
        // were not.
        assert_eq!(whole_overwritten(&[(shadow.clone(), 0, 8)]), 1);
        assert_eq!(whole_overwritten(&[(shadow.clone(), 0, 9), (shadow.clone(), 0, 10), (shadow.clone(), 1, 3)]), 0);
    }

    /// VIcky (`VICTORY_DENSE_PAGE_PATCH`), on a real copy in the card's
    /// memory and write-watched title memory: a page with more changed runs
    /// than are left settles without the switch; with it,
    /// `merge_under_writes` asks for no settle, the CPU's side takes the
    /// title's bytes in the runs (and nothing else), the page is noted once
    /// to be patched with its runs (not as ranges; a page under the cap
    /// still is) and taken. Merges leave out exactly the runs: before the
    /// send (still to go up), and once sent for a fetch before that send
    /// (the sent note holds the runs); a byte between two runs the card
    /// wrote is merged, and a fetch after the send merges the runs too.
    #[test]
    fn a_dense_page_over_the_runs_left_is_patched_not_settled() {
        use super::{PatchPage, under_runs};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let _warp = crate::test_warp::hold();
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 2 * PAGE;
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let shadow_of = |title: *mut u8, side: &mut Vec<u8>| {
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title as u64, LEN as u64);
            shadow.card = Some(Card {
                staging: staging.clone(),
                before: Mutex::new(None),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                // 0: no card bytes counted (`Drop` takes them off again).
                size: 0,
                dense: Dense::default(),
            });
            *shadow.pending.lock().unwrap() = vec![(title as usize, title as usize + LEN)];
            shadow
        };
        // Title memory, write-watched as the title's is.
        // SAFETY: a plain allocation of our own.
        let title = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        // Page 0: a field of every 12-byte record (5,461 runs); page 1:
        // three bytes.
        let mut wanted = content.clone();
        for i in (4..PAGE).step_by(12).chain([PAGE + 10, PAGE + 500, PAGE + 9000]) {
            wanted[i] ^= 0x3c;
        }
        // SAFETY: inside the allocation, ours alone.
        unsafe { std::ptr::copy_nonoverlapping(wanted.as_ptr(), title, LEN) };
        // Title memory as the merges left it.
        // SAFETY: inside the allocation.
        let memory = |at: usize| unsafe { title.add(at).read_volatile() };
        // Without the switch: settled, page 0 left as it was.
        let mut side = content.clone();
        let shadow = shadow_of(title, &mut side);
        let mut left = 512;
        assert!(shadow.merge_under_writes_as(title as usize, LEN, &mut left, &mut Vec::new(), false, None));
        drop(shadow);
        assert_eq!(side, content);
        // With it: no settle.
        let mut side = content.clone();
        let shadow = shadow_of(title, &mut side);
        let mut left = 512;
        assert!(!shadow.merge_under_writes_as(title as usize, LEN, &mut left, &mut Vec::new(), true, None), "no settle");
        assert_eq!(left, 512 - 1 - 3);
        let card = shadow.card.as_ref().unwrap();
        let (runs, span) = {
            let dirty = card.dirty.lock().unwrap();
            assert_eq!(dirty.ranges, [(PAGE + 10, PAGE + 11), (PAGE + 500, PAGE + 501), (PAGE + 9000, PAGE + 9001)], "page 1: runs");
            assert_eq!(dirty.patches.len(), 1, "page 0: one note");
            (dirty.patches[0].runs().to_vec(), dirty.patches[0].span())
        };
        assert_eq!(span, (0, PAGE));
        assert_eq!(runs.len(), (PAGE - 4).div_ceil(12));
        assert_eq!(runs, under_runs(&wanted[..PAGE], &content[..PAGE]).iter().map(|&(r, m)| (r, r + m)).collect::<Vec<_>>());
        assert!(shadow.copied.lock().unwrap().iter().all(|&at| at > 0), "both pages taken");
        // The card's side, as a flight in the air left it: its shaders wrote
        // a byte of a run (both changed it), a byte between two runs, and a
        // byte of a run they write again later.
        let (both, beside, later) = (4 + 12 * 100, 4 + 12 * 200 + 5, 4 + 12 * 300);
        let mut slot = content.clone();
        for at in [both, beside, later] {
            slot[at] ^= 0xc3;
        }
        // SAFETY: inside `side`, which the shadow maps; nothing else
        // touches it meanwhile.
        let side_now = |at: usize| unsafe { *shadow.data.add(at) };
        // Before the send: the runs are left out, the byte between merged.
        assert!(shadow.card_merge_relay(0, &slot[..PAGE], 3, &mut Vec::new()) > 0);
        assert_eq!((memory(both), side_now(both)), (wanted[both], wanted[both]), "the title's byte stays");
        assert_eq!((memory(beside), side_now(beside)), (slot[beside], slot[beside]), "the shader's byte lands");
        // Sent with send 5: the sent note holds the runs and page 1's ranges.
        let (ranges, patches): (Vec<(usize, usize)>, Vec<PatchPage>) = {
            let mut dirty = card.dirty.lock().unwrap();
            let mut sent = card.sent.lock().unwrap();
            let taken = dirty.take_with(Some(&mut *sent), 5, 0);
            assert_eq!(sent.0.len(), 1);
            assert_eq!(sent.0[0].0, 5);
            assert_eq!(sent.0[0].1.len(), runs.len() + 3);
            assert_eq!(sent.0[0].1[..runs.len()], runs[..]);
            taken
        };
        assert_eq!((ranges.len(), patches.len()), (3, 1));
        assert!(card.dirty.lock().unwrap().patches.is_empty());
        // A fetch before the send: the runs are still left out, byte for
        // byte.
        let mut slot = slot.clone();
        slot[beside + 1] ^= 0xc3;
        assert!(shadow.card_merge_relay(0, &slot[..PAGE], 4, &mut Vec::new()) > 0);
        assert_eq!(memory(both), wanted[both]);
        assert_eq!(memory(later), wanted[later]);
        assert_eq!(memory(beside + 1), slot[beside + 1], "beside a run: merged");
        // A fetch after it: the card holds the patch, and a shader's write
        // over it lands.
        let mut after = wanted[..PAGE].to_vec();
        for at in [beside, beside + 1] {
            after[at] = slot[at];
        }
        after[later] ^= 0x81;
        assert!(shadow.card_merge_relay(0, &after, 5, &mut Vec::new()) > 0);
        assert_eq!(memory(later), after[later], "written after the patch: merged");
        assert_eq!(memory(both), wanted[both]);
        drop(shadow);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
    }

    /// VIcky (`VICTORY_DENSE_PAGE_FIRST`), on a real copy in the card's
    /// memory and write-watched title memory: three pages the title wrote
    /// (a field of every 12-byte record rewritten; one byte; the same bytes
    /// again). Without the switch, or with no piece quiet, the first page
    /// is over the runs left and settles, nothing put in. With every piece
    /// quiet, `merge_under_writes` asks for no settle and puts nothing in:
    /// the three pages are left to go up, a run of what is left each. Put
    /// in, the dense page goes up whole and is noted as sent whole, the
    /// one-byte page goes up as its run, the unchanged one not at all; all
    /// three are taken, and the CPU's side holds title memory.
    #[test]
    fn a_quiet_page_goes_up_whole_before_its_runs_are_counted() {
        use super::{FIRST, FIRST_FEW, FIRST_FEW_RUNS, FIRST_NONE, FIRST_RUNS, FIRST_WHOLE};
        use std::sync::atomic::{AtomicU64, Ordering};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let _warp = crate::test_warp::hold();
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 3 * PAGE;
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let shadow_of = |title: *mut u8, side: &mut Vec<u8>| {
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title as u64, LEN as u64);
            let pieces = || (0..5).map(|_| AtomicU64::new(0)).collect();
            shadow.card = Some(Card {
                staging: staging.clone(),
                before: Mutex::new(None),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                // 0: no card bytes counted (`Drop` takes them off again).
                size: 0,
                dense: Dense {
                    made: 0,
                    flagged: pieces(),
                    whole: pieces(),
                },
            });
            *shadow.pending.lock().unwrap() = vec![(title as usize, title as usize + LEN)];
            shadow
        };
        // Title memory, write-watched as the title's is (on a 64 KiB
        // boundary, as every allocation).
        // SAFETY: a plain allocation of our own.
        let title = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        let mut wanted = content.clone();
        let dense: Vec<usize> = (4..PAGE).step_by(12).collect();
        for &i in dense.iter().chain(&[PAGE + 500]) {
            wanted[i] ^= 0x3c;
        }
        // SAFETY: inside the allocation, ours alone (all three pages written).
        unsafe { std::ptr::copy_nonoverlapping(wanted.as_ptr(), title, LEN) };
        // Without the switch, and with it but no piece quiet: settled.
        for first in [None, Some(u64::MAX)] {
            let mut side = content.clone();
            let shadow = shadow_of(title, &mut side);
            let (mut left, mut whole) = (512, Vec::new());
            assert!(shadow.merge_under_writes_as(title as usize, LEN, &mut left, &mut whole, false, first), "{first:?}");
            assert!(whole.is_empty());
            drop(shadow);
            assert_eq!(side, content);
        }
        // Every piece quiet: no settle, and nothing put in yet.
        let mut side = content.clone();
        let shadow = shadow_of(title, &mut side);
        let (mut left, mut whole) = (512, Vec::new());
        assert!(!shadow.merge_under_writes_as(title as usize, LEN, &mut left, &mut whole, false, Some(0)), "no settle");
        assert_eq!(left, 512 - 3);
        let at = title as usize;
        let found: Vec<_> = whole.iter().map(|w| (w.lo - at, w.hi - at, w.page - at / PAGE, w.first, w.all)).collect();
        assert_eq!(found, [(0, PAGE, 0, true, true), (PAGE, 2 * PAGE, 1, true, true), (2 * PAGE, 3 * PAGE, 2, true, true)]);
        let card = shadow.card.as_ref().unwrap();
        assert!(card.dirty.lock().unwrap().ranges.is_empty(), "nothing noted yet");
        // SAFETY: inside `side`, which the shadow maps; nothing else
        // touches it meanwhile.
        let side_now = |at: usize| unsafe { *shadow.data.add(at) };
        assert_eq!(side_now(4), content[4], "nothing put in yet");
        // Put in with send 9.
        let counted = || FIRST.each_ref().map(|n| n.load(Ordering::Relaxed));
        let before = counted();
        assert_eq!(shadow.card_put_whole(whole, 9), 0, "none of them over the runs left");
        let after = counted();
        let added = |i: usize| after[i] - before[i];
        assert_eq!((added(FIRST_WHOLE), added(FIRST_RUNS)), (1, dense.len() as u64), "page 0 whole, holding its runs");
        assert_eq!((added(FIRST_FEW), added(FIRST_FEW_RUNS), added(FIRST_NONE)), (1, 1, 1));
        assert_eq!(card.dirty.lock().unwrap().ranges, [(0, PAGE), (PAGE + 500, PAGE + 501)], "page 0 whole, page 1 its run");
        let sent: Vec<u64> = card.dense.whole.iter().take(3).map(|w| w.load(Ordering::Relaxed)).collect();
        assert_eq!(sent, [9, 0, 0], "only page 0 noted as sent whole");
        assert!(shadow.copied.lock().unwrap().iter().all(|&at| at > 0), "all three taken");
        drop(shadow);
        assert_eq!(side, wanted, "the CPU's side holds title memory");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
    }

    /// VIcky (`VICTORY_DENSE_PAGE_PATCH`): what a patch reads, for a part of
    /// a page not on a 4-byte line: the window's words of title bytes (its
    /// own bytes, 0 around them), then the mask, 0xff on the runs' bytes
    /// only.
    #[test]
    fn a_patch_window_covers_its_part_in_words() {
        use super::PatchPage;
        let title: Vec<u8> = (0..10).map(|i| 0x10 + i as u8).collect();
        let page = PatchPage::new(6, title, vec![(6, 7), (9, 12), (15, 16)]);
        assert_eq!(page.window(), (4, 3));
        assert_eq!(page.span(), (6, 16));
        assert_eq!(page.masked(), 5);
        let mut out = vec![0x77u8; 24];
        page.fill(&mut out);
        assert_eq!(out[..12], [0, 0, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19]);
        assert_eq!(out[12..], [0, 0, 0xff, 0, 0, 0xff, 0xff, 0xff, 0, 0, 0, 0xff]);
    }

    /// VIcky (`VICTORY_DENSE_PAGE_WHOLE`): a piece counts as quiet once the
    /// compare has not flagged it for the frames asked, counted from the
    /// copy's making if it never did.
    #[test]
    fn a_piece_is_quiet_frames_after_its_last_flag() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let dense = Dense {
            made: 100,
            flagged: (0..2).map(|_| AtomicU64::new(0)).collect(),
            whole: Box::default(),
        };
        assert_eq!(dense.flagged_ago(0, 163), Some((63, false)));
        assert_eq!(dense.flagged_ago(0, 164), Some((64, false)));
        dense.flagged[1].store(150 + 1, Ordering::Relaxed);
        assert_eq!(dense.flagged_ago(1, 213), Some((63, true)));
        assert_eq!(dense.flagged_ago(1, 214), Some((64, true)));
        assert_eq!(dense.flagged_ago(2, 214), None, "past the copy");
        assert_eq!(Dense::default().flagged_ago(0, 214), None, "not kept");
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_alone()
        .values()
        .filter_map(|e| e.shadow.get().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read(false)
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

/// VIcky (`VICTORY_BUFFERS_STRIPES`, roadmap A1): the tables of host copies
/// read on stripes give what they give read alone, the copies made on first
/// use are made once, and lookups on stripes and alone, changes of the
/// tables and the rare walks over them run together without a deadlock.
#[cfg(test)]
mod stripes_tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// `f` with this thread reading on stripes (`striped`) or alone.
    fn reading<R>(striped: bool, f: impl FnOnce() -> R) -> R {
        let was = TEST_STRIPES.replace(Some(striped));
        let out = f();
        TEST_STRIPES.set(was);
        out
    }

    /// Asks over a table of nested and side by side buffers, and memory
    /// outside them (windows): read alone and on stripes, the same copy,
    /// whichever way made it first.
    #[test]
    fn lookups_on_stripes_give_what_they_give_alone() {
        if host().is_none() {
            return;
        }
        let base = 0x5c_0000_0000u64;
        // (resource, start, bytes): side by side, nested, overlapping.
        let buffers: Vec<(usize, u64, u64)> = vec![
            (0x7e57_a101, base, 0x10_0000),
            (0x7e57_a102, base + 0x1_0000, 0x1_0000),
            (0x7e57_a103, base + 0x1_8000, 0x4000),
            (0x7e57_a104, base + 0x10_0000, 0x2_0000),
            (0x7e57_a105, base + 0x11_0000, 0x4_0000),
            (0x7e57_a106, base + 0x40_0000, 0x1000),
        ];
        for &(resource, start, len) in &buffers {
            register(resource, start, len);
        }
        let asks: Vec<(u64, u64)> = vec![
            (base, 0x10),
            (base + 0x1_0000, 1),
            (base + 0x1_8100, 0x100),
            (base + 0x1_c000, 0x8000),
            (base + 0x10_8000, 0x1000),
            (base + 0x12_0000, 0x1_0000),
            (base + 0x14_f000, 0x2000),
            (base + 0x40_0800, 0x100),
            // Outside every buffer: windows.
            (base + 0x80_0000, 0x100),
            (base + 0x80_0000, 1),
            (base + 0x123_4560, 0x40),
        ];
        let id = |s: Option<Arc<Shadow>>| s.map(|s| (s.id(), s.start, s.len));
        for (n, &(address, len)) in asks.iter().enumerate() {
            // Made first on stripes for half the asks, alone for the others.
            let first = n % 2 == 0;
            let made = reading(first, || id(find(address, len)));
            assert!(made.is_some(), "ask {n}: a copy");
            for striped in [false, true, !first] {
                assert_eq!(reading(striped, || id(find(address, len))), made, "ask {n}, striped {striped}");
                assert_eq!(reading(striped, || id(find_any(address, len))), made, "ask {n}, any, striped {striped}");
            }
        }
        // The innermost buffer: the walk is the same on stripes.
        let inner = reading(true, || find(base + 0x1_8100, 0x100)).unwrap();
        assert_eq!((inner.start, inner.len), (base + 0x1_8000, 0x4000));
        // Copies made ahead: made once, whichever way.
        register(0x7e57_a107, base + 0x50_0000, 0x1000);
        assert_eq!(reading(true, || copy_ahead_of(0x7e57_a107, base + 0x50_0000)), Some((0x1000, true)));
        assert_eq!(reading(false, || copy_ahead_of(0x7e57_a107, base + 0x50_0000)), Some((0x1000, false)));
        assert_eq!(reading(true, || find(base + 0x50_0000, 0x10)).map(|s| s.start), Some(base + 0x50_0000));
        for &(resource, start, _) in &buffers {
            unregister(resource, start);
        }
        unregister(0x7e57_a107, base + 0x50_0000);
        // Gone from the table: the ask now takes a window.
        let after = reading(true, || find(base + 0x1_0000, 1)).unwrap();
        assert!(after.window);
    }

    /// A buffer asked for at once by twelve threads, on stripes and alone,
    /// before it has a copy: one copy is made, and every thread gets it.
    #[test]
    fn a_copy_asked_for_by_twelve_threads_at_once_is_made_once() {
        if host().is_none() {
            return;
        }
        let base = 0x5d_0000_0000u64;
        const BUFFERS: u64 = 16;
        for b in 0..BUFFERS {
            register(0x7e57_b100 + b as usize, base + b * 0x10_0000, 0x1_0000);
        }
        let start = Arc::new(std::sync::Barrier::new(12));
        let threads: Vec<_> = (0..12u64)
            .map(|t| {
                let start = start.clone();
                std::thread::spawn(move || {
                    TEST_STRIPES.set(Some(t % 4 != 0));
                    start.wait();
                    (0..BUFFERS)
                        .map(|i| {
                            let b = (i + t) % BUFFERS;
                            (b, find(base + b * 0x10_0000 + 0x100, 0x100).map(|s| s.id()))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut ids: Vec<Option<u64>> = vec![None; BUFFERS as usize];
        for t in threads {
            for (b, id) in t.join().unwrap() {
                let id = id.expect("a copy");
                match ids[b as usize] {
                    None => ids[b as usize] = Some(id),
                    Some(first) => assert_eq!(first, id, "buffer {b}: one copy for every thread"),
                }
            }
        }
        for b in 0..BUFFERS {
            unregister(0x7e57_b100 + b as usize, base + b * 0x10_0000);
        }
    }

    /// Twelve threads for a while: eight look buffers and windows up (half
    /// on stripes, half alone, changing ways as they go) and must get the
    /// copies found at the start; two register, look up and release
    /// buffers of their own; one walks the tables whole; one writes both
    /// tables. No deadlock (the test ends), and every answer right.
    #[test]
    fn twelve_threads_look_up_change_and_walk_together() {
        if host().is_none() {
            return;
        }
        let base = 0x5e_0000_0000u64;
        const STABLE: u64 = 64;
        for b in 0..STABLE {
            register(0x7e57_c000 + b as usize, base + b * 0x2_0000, 0x1_8000);
        }
        // The copies found at the start (held here, so no idle window goes).
        let asks: Vec<(u64, u64)> = (0..STABLE)
            .map(|b| (base + b * 0x2_0000 + 0x100, 0x100))
            .chain((0..8).map(|w| (base + 0x100_0000 + w * WINDOW + 0x40, 0x40)))
            .collect();
        let held: Arc<Vec<Arc<Shadow>>> = Arc::new(asks.iter().map(|&(a, l)| find(a, l).expect("a copy")).collect());
        let asks = Arc::new(asks);
        let stop = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();
        for t in 0..8u64 {
            let (held, asks, stop) = (held.clone(), asks.clone(), stop.clone());
            threads.push(std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    TEST_STRIPES.set(Some((n / 512 + t) % 2 == 0));
                    let i = ((n * 7 + t * 13) % asks.len() as u64) as usize;
                    let (address, len) = asks[i];
                    let got = if n % 3 == 0 { find_any(address, len) } else { find(address, len) };
                    assert!(got.is_some_and(|g| Arc::ptr_eq(&g, &held[i])), "thread {t}, ask {i}");
                    n += 1;
                }
                n
            }));
        }
        for c in 0..2u64 {
            let stop = stop.clone();
            threads.push(std::thread::spawn(move || {
                let mut n = 0u64;
                let at = base + 0x400_0000 + c * 0x100_0000;
                while !stop.load(Ordering::Relaxed) {
                    TEST_STRIPES.set(Some(n % 2 == 0));
                    let resource = 0x7e57_c800 + (c as usize) * 0x100 + (n % 4) as usize;
                    let start = at + (n % 4) * 0x4_0000;
                    register(resource, start, 0x2_0000);
                    let got = find(start + 0x10, 0x10).expect("a copy");
                    assert_eq!((got.start, got.len), (start, 0x2_0000), "churn {c}: its own buffer");
                    unregister(resource, start);
                    n += 1;
                }
                n
            }));
        }
        {
            let stop = stop.clone();
            threads.push(std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    assert!(lot4_copies().iter().any(|c| c.0 == base));
                    assert!(spans().iter().any(|s| s.0 == base));
                    n += 1;
                }
                n
            }));
        }
        {
            let stop = stop.clone();
            threads.push(std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    // Both tables written (nothing of ours is in place there).
                    assert_eq!(in_place_let_go(base + 0x700_0000, 0x10_0000), 0);
                    std::thread::yield_now();
                    n += 1;
                }
                n
            }));
        }
        std::thread::sleep(std::time::Duration::from_millis(1500));
        stop.store(true, Ordering::Relaxed);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        for (t, thread) in threads.into_iter().enumerate() {
            while !thread.is_finished() {
                assert!(std::time::Instant::now() < deadline, "thread {t} still running: a deadlock");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert!(thread.join().unwrap() > 0, "thread {t} did some work");
        }
        for b in 0..STABLE {
            unregister(0x7e57_c000 + b as usize, base + b * 0x2_0000);
        }
    }
}

/// VIcky (`crate::descriptor::left`'s line): window copies made again.
#[cfg(test)]
mod churn_tests {
    use super::*;

    /// A window made after the same window was let go is counted as made
    /// again, once; one never let go is not.
    #[test]
    fn windows_made_again_after_their_let_go_are_counted() {
        // (A window no other test makes.)
        let key = (0x7ff1_2340_0000, 0x40_0000);
        let gone = |key: (u64, u64)| GONE_WINDOWS.lock().unwrap().as_ref().is_some_and(|gone| gone.contains(&key));
        let before = window_churn()[1];
        window_made(key);
        assert!(!gone(key));
        GONE_WINDOWS.lock().unwrap().get_or_insert_with(Default::default).insert(key);
        window_made(key);
        assert!(!gone(key), "taken out once made again");
        assert!(window_churn()[1] > before, "counted");
    }

    /// Even with >64 smaller inner buffers after an outer buffer (where the old
    /// `.rev().take(64)` missed the outer buffer and fell through to `LOOSE`),
    /// both `find_walk` and `BufferIndex` find the exact innermost holder across
    /// 80,000 queries.
    #[test]
    fn the_index_finds_what_the_walk_finds() {
        let mut buffers = Buffers::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        // Outer 16 MiB buffer with 200 tiny inner buffers inside it (>64!).
        let base = 0x2_0000_0000u64;
        buffers.insert_entry(
            (base, 1),
            Entry {
                end: base + (16 << 20),
                shadow: std::sync::OnceLock::new(),
            },
        );
        for i in 0..200usize {
            let sub = base + ((i as u64 + 1) * 4096);
            buffers.insert_entry(
                (sub, 10 + i),
                Entry {
                    end: sub + 256,
                    shadow: std::sync::OnceLock::new(),
                },
            );
        }
        // Tail of outer buffer past all 200 inner buffers MUST resolve to (base, 1)!
        let tail_ask = base + (12 << 20);
        assert_eq!(
            buffers.find_covering(tail_ask, tail_ask + 64, true).map(|(k, _)| *k),
            Some((base, 1))
        );
        // Random nested/overlapping buffers + removals + 80,000 equivalence queries.
        let mut keys = Vec::new();
        for id in 1000..1600usize {
            let start = base + (next() % (64 << 20));
            let len = 64 + (next() % (2 << 20));
            buffers.insert_entry(
                (start, id),
                Entry {
                    end: start + len,
                    shadow: std::sync::OnceLock::new(),
                },
            );
            keys.push((start, id));
        }
        for k in keys.into_iter().step_by(5) {
            buffers.remove_entry(&k);
        }
        for _ in 0..80_000 {
            let addr = base.saturating_sub(1 << 20) + (next() % (70 << 20));
            let len = 1 + (next() % 8192);
            let end = addr + len;
            assert_eq!(
                buffers.find_covering(addr, end, true).map(|(k, e)| (*k, e.end)),
                buffers.find_covering(addr, end, false).map(|(k, e)| (*k, e.end)),
            );
        }
    }

    #[test]
    fn stream_len_bounds_to_next_texture_within_cell_with_64k_floor() {
        let cell = 0x4_0000_0000u64;
        // Next texture 12 KiB above stream start -> clamped up to 64 KiB floor.
        assert_eq!(stream_len(cell + 0x1000, |_, _| Some(cell + 0x4000)), Some(64 << 10));
        // Next texture 512 KiB above stream start -> exact 512 KiB bound.
        assert_eq!(
            stream_len(cell + 0x10_000, |_, _| Some(cell + 0x90_000)),
            Some(512 << 10)
        );
        // None in cell -> None (caller falls back to unsized lookup).
        assert_eq!(stream_len(cell + 0x10_000, |_, _| None), None);
    }

    #[test]
    fn copy_packed_slices_wide_matches_serial_and_splits_large_ranges() {
        let buf_a: Vec<u8> = (0..(3 << 20)).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let buf_b: Vec<u8> = (0..(2 << 20)).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        let ranges_a = vec![(0usize, 1800 << 10), (1900 << 10, 2900 << 10)];
        let ranges_b = (0..64usize).map(|k| (k * 16384, k * 16384 + 12288)).collect::<Vec<_>>();
        let total: usize = ranges_a.iter().chain(ranges_b.iter()).map(|&(a, b)| b - a).sum();
        let mut expected = Vec::with_capacity(total);
        for &(a, b) in &ranges_a {
            expected.extend_from_slice(&buf_a[a..b]);
        }
        for &(a, b) in &ranges_b {
            expected.extend_from_slice(&buf_b[a..b]);
        }
        let mut actual = vec![0u8; total];
        let slices = [
            (buf_a.as_ptr() as usize, ranges_a.as_slice()),
            (buf_b.as_ptr() as usize, ranges_b.as_slice()),
        ];
        // SAFETY: every `(base, ranges)` entry points into `buf_a` or `buf_b` with in-bounds `(a, b)` ranges, and `actual` has capacity `total` matching the sum of range lengths.
        let count = unsafe { copy_packed_slices_wide(&slices, actual.as_mut_ptr(), total as u64) };
        assert_eq!(count, (ranges_a.len() + ranges_b.len()) as u64);
        assert_eq!(actual, expected);
    }
}
