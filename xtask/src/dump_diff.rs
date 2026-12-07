//! `cargo xtask dump-diff <clean dump> <broken dump>`: two frame dumps
//! (VIcky's `VICTORY_FRAME_DUMP`, `draws.json` in each folder) compared along
//! the pixel's chain.
//!
//! The chains' draws (the passers) are matched by signature (shaders, target
//! formats and sizes, counts: nothing that differs from run to run), the
//! k-th of a signature with the k-th. Each matched pair is compared in this
//! order: the textures its slots name, as a multiset of (format, width,
//! height, levels, host hash); its constants with every word that names a
//! slot replaced by what the slot holds; then its targets' contents. The
//! verdicts (Fable's design):
//!
//! - **upload fault**: a texture with the same title memory on both sides
//!   but other host bytes, or title memory no longer what was last detiled;
//! - **slot/view fault**: another texture through the same constants, or a
//!   slot the slot audit did not find ok;
//! - **gpu-written input differs**: a texture the card wrote differs; its
//!   writers are compared in turn (a bake's sources, shaders, constants);
//! - **bake cleared**: such a texture is one value throughout on the broken
//!   side and not on the clean one.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};

use crate::json::{self, Json};

/// A texture a slot names.
#[derive(Debug, Clone, PartialEq)]
struct Slot {
    slot: u64,
    source: String,
    kind_record: String,
    kind_sync: String,
    format: u64,
    w: u64,
    h: u64,
    mips: u64,
    host: Option<String>,
    title: Option<String>,
    detiled: Option<String>,
    gpu: bool,
    uniform: Option<bool>,
    image: Option<String>,
    writers: Vec<Writer>,
}

impl Slot {
    /// The multiset key: format, size, levels, host hash.
    fn key(&self) -> (u64, u64, u64, u64, Option<String>) {
        (self.format, self.w, self.h, self.mips, self.host.clone())
    }

    fn shape(&self) -> (u64, u64, u64, u64) {
        (self.format, self.w, self.h, self.mips)
    }

    fn text(&self) -> String {
        format!(
            "slot {} ({}) {}/{} f{} {}x{} x{} host {} title {}{}{}",
            self.slot,
            self.source,
            self.kind_record,
            self.kind_sync,
            self.format,
            self.w,
            self.h,
            self.mips,
            self.host.as_deref().unwrap_or("-"),
            self.title.as_deref().unwrap_or("-"),
            if self.gpu { " gpu-written" } else { "" },
            self.image
                .as_ref()
                .map_or_else(String::new, |i| format!(" [{i}]"))
        )
    }

    /// Not ok at either look of the slot audit.
    fn bad_kind(&self) -> bool {
        (!self.kind_record.is_empty() && self.kind_record != "ok")
            || (!self.kind_sync.is_empty() && self.kind_sync != "ok")
    }

    /// Title memory no longer what its last detiling took.
    fn stale_upload(&self) -> bool {
        matches!((&self.title, &self.detiled), (Some(t), Some(d)) if t != d)
    }
}

/// A writer of a texture the card wrote.
#[derive(Debug, Clone, PartialEq)]
struct Writer {
    frame: u64,
    ps: String,
    bake: bool,
    constants: String,
    /// (format, width, height, kind, detiled hash) of each real source.
    sources: Vec<(u64, u64, u64, String, Option<String>)>,
}

/// A passer.
#[derive(Debug, Clone, PartialEq)]
struct Draw {
    order: u64,
    sig: String,
    kind: String,
    ps: String,
    bake: bool,
    slots: Vec<Slot>,
    constants: Option<String>,
    targets: Vec<(Option<String>, Option<String>)>,
}

#[derive(Debug, Clone)]
struct Dump {
    tag: String,
    frame: u64,
    passers: Vec<Draw>,
}

fn s(v: &Json) -> String {
    v.str().unwrap_or_default().to_owned()
}

fn os(v: &Json) -> Option<String> {
    v.str().map(str::to_owned)
}

fn writer(w: &Json) -> Writer {
    Writer {
        frame: w.get("frame").u64().unwrap_or(0),
        ps: s(w.get("ps")),
        bake: w.get("bake").bool().unwrap_or(false),
        constants: s(w.get("constants_hash")),
        sources: w
            .get("sources")
            .arr()
            .iter()
            .map(|x| {
                (
                    x.get("format").u64().unwrap_or(0),
                    x.get("w").u64().unwrap_or(0),
                    x.get("h").u64().unwrap_or(0),
                    s(x.get("kind")),
                    os(x.get("detiled_hash")),
                )
            })
            .collect(),
    }
}

/// The passers of a parsed `draws.json`, in chain order.
fn from_json(v: &Json) -> Dump {
    let passers = v
        .get("draws")
        .arr()
        .iter()
        .filter(|d| d.get("pick").str() == Some("passed"))
        .map(|d| Draw {
            order: d.get("order").u64().unwrap_or(0),
            sig: s(d.get("sig")),
            kind: s(d.get("kind")),
            ps: s(d.get("ps")),
            bake: d.get("bake").bool().unwrap_or(false),
            slots: d
                .get("slots")
                .arr()
                .iter()
                .filter(|x| x.get("real").bool().unwrap_or(false))
                .map(|x| Slot {
                    slot: x.get("slot").u64().unwrap_or(0),
                    source: s(x.get("source")),
                    kind_record: s(x.get("kind_record")),
                    kind_sync: s(x.get("kind_sync")),
                    format: x.get("format").u64().unwrap_or(0),
                    w: x.get("w").u64().unwrap_or(0),
                    h: x.get("h").u64().unwrap_or(0),
                    mips: x.get("mips").u64().unwrap_or(0),
                    host: os(x.get("host_hash")),
                    title: os(x.get("title_hash")),
                    detiled: os(x.get("detiled_hash")),
                    gpu: x.get("gpu_written").bool().unwrap_or(false),
                    uniform: x.get("uniform").bool(),
                    image: os(x.get("image")),
                    writers: x.get("writers").arr().iter().map(writer).collect(),
                })
                .collect(),
            constants: os(d.get("constants_norm")),
            targets: d
                .get("targets")
                .arr()
                .iter()
                .map(|t| (os(t.get("host_hash")), os(t.get("image"))))
                .collect(),
        })
        .collect();
    Dump {
        tag: s(v.get("tag")),
        frame: v.get("frame").u64().unwrap_or(0),
        passers,
    }
}

fn load(dir: &Path) -> Result<Dump> {
    let path = if dir.is_file() {
        dir.to_path_buf()
    } else {
        dir.join("draws.json")
    };
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let v = json::parse(&text).with_context(|| format!("parsing {}", path.display()))?;
    Ok(from_json(&v))
}

/// The two chains matched by signature, the k-th draw of a signature on one
/// side with the k-th on the other, in the clean chain's order: (clean,
/// broken) places; then the places only one side has. Pure, for testing.
fn pair_by_sig(clean: &[&str], broken: &[&str]) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    let mut by: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, s) in broken.iter().enumerate() {
        by.entry(s).or_default().push(i);
    }
    let mut taken: HashMap<&str, usize> = HashMap::new();
    let (mut pairs, mut only_clean) = (Vec::new(), Vec::new());
    for (i, s) in clean.iter().enumerate() {
        let k = taken.entry(s).or_insert(0);
        match by.get(s).and_then(|v| v.get(*k)) {
            Some(&j) => {
                pairs.push((i, j));
                *k += 1;
            }
            None => only_clean.push(i),
        }
    }
    let matched: std::collections::HashSet<usize> = pairs.iter().map(|p| p.1).collect();
    let only_broken = (0..broken.len()).filter(|j| !matched.contains(j)).collect();
    (pairs, only_clean, only_broken)
}

/// What a matched pair comes to.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Verdict {
    UploadFault,
    SlotViewFault,
    BakeCleared,
    GpuWrittenDiffers,
    ConstantsDiffer,
    OutputDiffers,
    Same,
}

impl Verdict {
    fn name(&self) -> &'static str {
        match self {
            Verdict::UploadFault => "upload fault",
            Verdict::SlotViewFault => "slot/view fault",
            Verdict::BakeCleared => "bake cleared",
            Verdict::GpuWrittenDiffers => "gpu-written input differs",
            Verdict::ConstantsDiffer => "constants differ (same textures)",
            Verdict::OutputDiffers => "same inputs, other output",
            Verdict::Same => "same",
        }
    }
}

/// The textures one side has and the other has not (as multisets).
fn multiset_diff<'a>(a: &'a [Slot], b: &'a [Slot]) -> (Vec<&'a Slot>, Vec<&'a Slot>) {
    let mut left: Vec<Option<&Slot>> = b.iter().map(Some).collect();
    let mut only_a = Vec::new();
    for x in a {
        match left
            .iter_mut()
            .find(|y| y.is_some_and(|y| y.key() == x.key()))
        {
            Some(y) => *y = None,
            None => only_a.push(x),
        }
    }
    (only_a, left.into_iter().flatten().collect())
}

/// A writer's comparison lines: the last writer on each side.
fn writers_lines(clean: &Slot, broken: &Slot, out: &mut Vec<String>) {
    let (Some(a), Some(b)) = (clean.writers.last(), broken.writers.last()) else {
        out.push(format!(
            "      writers: {} known on the clean side, {} on the broken (none: screen-sized, written by earlier passers of this chain, or before the registry's window)",
            clean.writers.len(),
            broken.writers.len()
        ));
        return;
    };
    out.push(format!(
        "      last writer: clean frame {} ps {}{} constants {}; broken frame {} ps {}{} constants {}",
        a.frame,
        a.ps,
        if a.bake { " (bake)" } else { "" },
        a.constants,
        b.frame,
        b.ps,
        if b.bake { " (bake)" } else { "" },
        b.constants
    ));
    if a.ps != b.ps {
        out.push("      the writers' pixel shaders differ".into());
    }
    let mut only_a: Vec<_> = a
        .sources
        .iter()
        .filter(|x| !b.sources.contains(x))
        .collect();
    let only_b: Vec<_> = b
        .sources
        .iter()
        .filter(|x| !a.sources.contains(x))
        .collect();
    for x in &only_b {
        let same_shape = only_a
            .iter()
            .position(|y| (y.0, y.1, y.2) == (x.0, x.1, x.2));
        let why = match same_shape {
            Some(i) => {
                let y = only_a.remove(i);
                if x.3 != "ok" {
                    format!("slot/view fault in the writer (kind {})", x.3)
                } else if y.4 != x.4 {
                    format!(
                        "the writer read other bytes (detiled {} vs {}): an upload fault upstream",
                        y.4.as_deref().unwrap_or("-"),
                        x.4.as_deref().unwrap_or("-")
                    )
                } else {
                    format!("kind {} vs {}", y.3, x.3)
                }
            }
            None => "no source of that shape on the clean side".into(),
        };
        out.push(format!(
            "      writer source f{} {}x{}: {why}",
            x.0, x.1, x.2
        ));
    }
    for y in only_a {
        out.push(format!(
            "      writer source f{} {}x{} only on the clean side",
            y.0, y.1, y.2
        ));
    }
    if a.sources == b.sources && a.constants == b.constants && a.ps == b.ps {
        out.push("      the writers' sources, shaders and constants are the same: look at the writer draw itself (its target, its array slice, a material buffer)".into());
    }
}

/// A matched pair: its verdict and lines.
fn compare(a: &Draw, b: &Draw) -> (Verdict, Vec<String>) {
    let mut lines = Vec::new();
    let mut verdicts = Vec::new();
    let (only_a, only_b) = multiset_diff(&a.slots, &b.slots);
    let constants_same = a.constants == b.constants;
    for x in b.slots.iter().filter(|x| x.stale_upload()) {
        lines.push(format!(
            "   broken {}: title memory differs from its last upload",
            x.text()
        ));
        verdicts.push(Verdict::UploadFault);
    }
    let mut unmatched_a: Vec<&Slot> = only_a.clone();
    for x in &only_b {
        let twin = unmatched_a
            .iter()
            .position(|y| y.shape() == x.shape() && y.title.is_some() && y.title == x.title);
        let same_shape = unmatched_a.iter().position(|y| y.shape() == x.shape());
        let y = twin.or(same_shape).map(|i| unmatched_a.remove(i));
        lines.push(format!("   broken {}", x.text()));
        if let Some(y) = y {
            lines.push(format!("    clean {}", y.text()));
        }
        let v = match y {
            Some(y) if y.title.is_some() && y.title == x.title && !x.gpu => Verdict::UploadFault,
            _ if x.bad_kind() => Verdict::SlotViewFault,
            Some(y) if x.gpu || y.gpu => {
                let cleared = x.uniform == Some(true) && y.uniform != Some(true);
                writers_lines(y, x, &mut lines);
                if cleared {
                    Verdict::BakeCleared
                } else {
                    Verdict::GpuWrittenDiffers
                }
            }
            None if x.gpu => {
                writers_lines(x, x, &mut lines);
                if x.uniform == Some(true) {
                    Verdict::BakeCleared
                } else {
                    Verdict::GpuWrittenDiffers
                }
            }
            _ if constants_same => Verdict::SlotViewFault,
            _ => Verdict::ConstantsDiffer,
        };
        lines.push(format!("      -> {}", v.name()));
        verdicts.push(v);
    }
    for y in unmatched_a {
        lines.push(format!("    clean only {}", y.text()));
    }
    if only_a.is_empty() && only_b.is_empty() {
        lines.push("   textures: the same".into());
    }
    lines.push(format!(
        "   constants (slot words as content): {}",
        match (&a.constants, &b.constants) {
            (Some(x), Some(y)) if x == y => "the same".to_owned(),
            (Some(x), Some(y)) => format!("differ ({x} vs {y})"),
            _ => "not known".to_owned(),
        }
    ));
    let mut output_differs = false;
    for (i, (ta, tb)) in a.targets.iter().zip(&b.targets).enumerate() {
        let same = ta.0.is_some() && ta.0 == tb.0;
        output_differs |= ta.0.is_some() && tb.0.is_some() && !same;
        lines.push(format!(
            "   target {i}: {} (clean {}, broken {})",
            if same {
                "the same"
            } else if ta.0.is_none() || tb.0.is_none() {
                "not read"
            } else {
                "differs"
            },
            ta.1.as_deref().unwrap_or("-"),
            tb.1.as_deref().unwrap_or("-")
        ));
    }
    let verdict = verdicts.into_iter().min().unwrap_or(
        if !constants_same && a.constants.is_some() && b.constants.is_some() {
            Verdict::ConstantsDiffer
        } else if output_differs {
            Verdict::OutputDiffers
        } else {
            Verdict::Same
        },
    );
    (verdict, lines)
}

/// The report.
fn diff(clean: &Dump, broken: &Dump, names: (&str, &str)) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "dump-diff: clean {} (tag {}, frame {}, {} passers) vs broken {} (tag {}, frame {}, {} passers)",
        names.0,
        clean.tag,
        clean.frame,
        clean.passers.len(),
        names.1,
        broken.tag,
        broken.frame,
        broken.passers.len()
    );
    let sa: Vec<&str> = clean.passers.iter().map(|d| d.sig.as_str()).collect();
    let sb: Vec<&str> = broken.passers.iter().map(|d| d.sig.as_str()).collect();
    let (pairs, only_a, only_b) = pair_by_sig(&sa, &sb);
    let _ = writeln!(
        out,
        "matched by signature: {}; only in the clean chain: {}; only in the broken chain: {}\n",
        pairs.len(),
        only_a.len(),
        only_b.len()
    );
    let mut first: Option<(usize, Verdict)> = None;
    for (n, &(i, j)) in pairs.iter().enumerate() {
        let (a, b) = (&clean.passers[i], &broken.passers[j]);
        let (v, lines) = compare(a, b);
        let _ = writeln!(
            out,
            "#{n} order {}/{} {} ps {}{} sig {}: verdict: {}",
            a.order,
            b.order,
            a.kind,
            a.ps,
            if a.bake { " (bake)" } else { "" },
            a.sig,
            v.name()
        );
        if v != Verdict::Same {
            for l in lines {
                let _ = writeln!(out, "{l}");
            }
            if first.is_none() && v != Verdict::OutputDiffers {
                first = Some((n, v));
            }
        }
    }
    for i in only_a {
        let d = &clean.passers[i];
        let _ = writeln!(
            out,
            "only in the clean chain: order {} {} ps {} sig {}",
            d.order, d.kind, d.ps, d.sig
        );
    }
    for j in only_b {
        let d = &broken.passers[j];
        let _ = writeln!(
            out,
            "only in the broken chain: order {} {} ps {} sig {}",
            d.order, d.kind, d.ps, d.sig
        );
    }
    match first {
        Some((n, v)) => {
            let _ = writeln!(out, "\nfirst difference in the chain: #{n}: {}", v.name());
        }
        None => {
            let _ = writeln!(out, "\nno input differs along the matched chain");
        }
    }
    out
}

pub fn run(clean: &Path, broken: &Path) -> Result<()> {
    let (a, b) = (load(clean)?, load(broken)?);
    print!(
        "{}",
        diff(
            &a,
            &b,
            (&clean.display().to_string(), &broken.display().to_string())
        )
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draws match by signature in order, the k-th of a signature with the
    /// k-th; the rest is listed per side.
    #[test]
    fn chains_match_by_signature_and_occurrence() {
        let clean = ["a", "b", "a", "c", "d"];
        let broken = ["b", "a", "x", "a", "a", "c"];
        let (pairs, only_a, only_b) = pair_by_sig(&clean, &broken);
        assert_eq!(pairs, [(0, 1), (1, 0), (2, 3), (3, 5)]);
        assert_eq!(only_a, [4]);
        assert_eq!(only_b, [2, 4]);
        let (pairs, a, b) = pair_by_sig(&[], &["a"]);
        assert!(pairs.is_empty() && a.is_empty() && b == [0]);
    }

    fn dump(slots: &str) -> Dump {
        let text = format!(
            r#"{{"tag":"t","frame":2400,"draws":[
              {{"order":7,"pick":"off","sig":"00","kind":"draw","ps":"p0","slots":[],"targets":[]}},
              {{"order":9,"pick":"passed","sig":"5151","kind":"indexed","ps":"4f2a","bake":false,"constants_norm":"cc",
                "targets":[{{"host_hash":"t1","image":"rt-9-1.png"}}],"slots":[{slots}]}}]}}"#
        );
        from_json(&json::parse(&text).unwrap())
    }

    fn slot(slot: u32, kind: &str, host: &str, title: &str, gpu: bool, uniform: bool) -> String {
        format!(
            r#"{{"slot":{slot},"source":"word s1+56+0x1c","kind_record":"ok","kind_sync":"{kind}","real":true,"format":71,"w":512,"h":512,"mips":10,
                "host_hash":"{host}","title_hash":"{title}","detiled_hash":"{title}","gpu_written":{gpu},"uniform":{uniform},"image":"tex-{host}.dds",
                "writers":[{{"frame":2100,"ps":"c0a7","bake":true,"constants_hash":"k","sources":[{{"format":71,"w":256,"h":256,"kind":"ok","detiled_hash":"d1"}}]}}]}}"#
        )
    }

    /// Only passers are read, with their real slots; the verdicts: the same
    /// title bytes with other host bytes are an upload fault, another
    /// texture through the same constants a slot/view fault, a texture the
    /// card wrote that differs is gpu-written (cleared when uniform), and a
    /// slot number alone changing is no difference.
    #[test]
    fn the_verdicts_follow_the_design() {
        let clean = dump(&slot(100, "ok", "aaaa", "1111", false, false));
        assert_eq!(clean.passers.len(), 1);
        assert_eq!(clean.passers[0].slots.len(), 1);
        let renumbered = dump(&slot(777, "ok", "aaaa", "1111", false, false));
        assert_eq!(
            compare(&clean.passers[0], &renumbered.passers[0]).0,
            Verdict::Same
        );
        let upload = dump(&slot(777, "ok", "bbbb", "1111", false, false));
        assert_eq!(
            compare(&clean.passers[0], &upload.passers[0]).0,
            Verdict::UploadFault
        );
        let view = dump(&slot(777, "ok", "bbbb", "2222", false, false));
        assert_eq!(
            compare(&clean.passers[0], &view.passers[0]).0,
            Verdict::SlotViewFault
        );
        let stale = dump(&slot(777, "stale-key", "bbbb", "2222", false, false));
        assert_eq!(
            compare(&clean.passers[0], &stale.passers[0]).0,
            Verdict::SlotViewFault
        );
        let gclean = dump(&slot(5, "ok", "aaaa", "", true, false));
        let gbroken = dump(&slot(5, "ok", "cccc", "", true, false));
        assert_eq!(
            compare(&gclean.passers[0], &gbroken.passers[0]).0,
            Verdict::GpuWrittenDiffers
        );
        let cleared = dump(&slot(5, "ok", "dddd", "", true, true));
        let (v, lines) = compare(&gclean.passers[0], &cleared.passers[0]);
        assert_eq!(v, Verdict::BakeCleared);
        assert!(
            lines.iter().any(|l| l.contains("last writer")),
            "the writers are compared: {lines:?}"
        );
        let report = diff(&clean, &view, ("clean", "broken"));
        assert!(
            report.contains("first difference in the chain: #0: slot/view fault"),
            "{report}"
        );
    }
}
