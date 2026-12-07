//! VIcky (`VICTORY_SLOT_AUDIT`, `crate::draw::slot_audit`; off by default):
//! what a title slot's host view comes to, under the heap's slot state
//! ([`HostHeap::slot_audit`]), as one kind ([`classify`], [`Kind`]).
//!
//! The texture audits compare a texture's memory with the bytes last
//! detiled; they never look at the slot a shader picks the texture through.
//! A slot can read the guard slot, a null view, or another texture's view
//! while those bytes are right (//! paths A to D). The kinds, in the order they are asked:
//!
//! - **torn**: the slot's 32 bytes, read twice in a row, differ (the title
//!   was copying a descriptor there);
//! - **no-view**: its record names no live view;
//! - **no-pool-slot**: past the heap map's identity window, it holds no pool
//!   slot (the shader reads the guard slot), or it lies past the host heap;
//! - **map**: the heap map entry the card reads is not the one the pool's
//!   bookkeeping holds;
//! - **unmade**: its host slot was made from no record (a null view: left
//!   for later by the heap sync, made null as stale or unmapped), or its
//!   making failed;
//! - **padding-only** / **stale-key**: its host slot was made from another
//!   record than the slot holds now; padding-only when the two views differ
//!   only in the filler words 1 and 13 of the resource description;
//! - **format** / **dims**: the host resource it shows has another format
//!   family, or another width, height or depth, than the title's texture;
//! - **other-resource**: it shows a host resource of the right shape that is
//!   not the one made for the texture it names (a recycled block's last
//!   texture: another colourway);
//! - **mip-clamp**: the view's first level or levels reach past the host
//!   resource's, or levels on demand show it from a later level;
//! - **swizzle**: the view's component mapping (word 2) is not the identity;
//! - **srgb-lost**: the view and the host resource differ in sRGB and the
//!   resource is typed (the host makes the view in the resource's format);
//! - **ok**.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{HostHeap, view_fixes};
use crate::descriptor::{VIEW_TAG, View, view_at};

/// What a slot comes to ([`classify`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Kind {
    Torn,
    NoView,
    NoPoolSlot,
    Map,
    Unmade,
    PaddingOnly,
    StaleKey,
    Format,
    Dims,
    OtherResource,
    MipClamp,
    Swizzle,
    SrgbLost,
    Ok,
}

impl Kind {
    /// Every kind, in the order of the lines.
    pub(crate) const ALL: [Kind; 14] = [
        Kind::Torn,
        Kind::NoView,
        Kind::NoPoolSlot,
        Kind::Map,
        Kind::Unmade,
        Kind::PaddingOnly,
        Kind::StaleKey,
        Kind::Format,
        Kind::Dims,
        Kind::OtherResource,
        Kind::MipClamp,
        Kind::Swizzle,
        Kind::SrgbLost,
        Kind::Ok,
    ];

    /// Its name on the lines.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Torn => "torn",
            Kind::NoView => "no-view",
            Kind::NoPoolSlot => "no-pool-slot",
            Kind::Map => "map",
            Kind::Unmade => "unmade",
            Kind::PaddingOnly => "padding-only",
            Kind::StaleKey => "stale-key",
            Kind::Format => "format",
            Kind::Dims => "dims",
            Kind::OtherResource => "other-resource",
            Kind::MipClamp => "mip-clamp",
            Kind::Swizzle => "swizzle",
            Kind::SrgbLost => "srgb-lost",
            Kind::Ok => "ok",
        }
    }
}

/// What [`classify`] asks of a slot, gathered by [`HostHeap::slot_audit`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Facts {
    pub(crate) torn: bool,
    /// Its record names a live view.
    pub(crate) view: bool,
    /// It has a host slot (its own, or a pool slot).
    pub(crate) host: bool,
    pub(crate) map_differs: bool,
    /// The record its host slot was made from (0: none), and its record now.
    pub(crate) key: u64,
    pub(crate) record_key: u64,
    /// The two views differ only in the filler words.
    pub(crate) padding_only: bool,
    /// Its host slot keeps a resource.
    pub(crate) shown: bool,
    pub(crate) format_differs: bool,
    pub(crate) dims_differ: bool,
    pub(crate) other_resource: bool,
    pub(crate) mip_clamp: bool,
    pub(crate) swizzle: bool,
    pub(crate) srgb_lost: bool,
}

/// The kind of a slot with `f`, the first that holds in the module's
/// order. Pure, for testing.
pub(crate) fn classify(f: &Facts) -> Kind {
    if f.torn {
        Kind::Torn
    } else if !f.view {
        Kind::NoView
    } else if !f.host {
        Kind::NoPoolSlot
    } else if f.map_differs {
        Kind::Map
    } else if f.key == 0 {
        Kind::Unmade
    } else if f.key != f.record_key {
        if f.padding_only { Kind::PaddingOnly } else { Kind::StaleKey }
    } else if !f.shown {
        Kind::Unmade
    } else if f.format_differs {
        Kind::Format
    } else if f.dims_differ {
        Kind::Dims
    } else if f.other_resource {
        Kind::OtherResource
    } else if f.mip_clamp {
        Kind::MipClamp
    } else if f.swizzle {
        Kind::Swizzle
    } else if f.srgb_lost {
        Kind::SrgbLost
    } else {
        Kind::Ok
    }
}

/// One slot as the audit saw it: its kind, and the title texture it names
/// (where, its format, width and height; zeros when it names none), with
/// the title texture object made for it (0: none yet).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seen {
    pub(crate) kind: Kind,
    pub(crate) address: u64,
    pub(crate) format: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) resource: usize,
}

impl Seen {
    /// Whether the slot names a title texture (else the scan's noise: a
    /// word that names a slot whose view is no texture of the title's, as
    /// the small words 1-4 do).
    pub(crate) fn real(&self) -> bool {
        self.address != 0
    }
}

/// Of a draw's candidate slots seen at record time and again after the
/// submission, which are real (a title texture at either look) and which
/// are noise (none at both): their places. Pure, for testing.
pub(crate) fn split_real(record: &[Seen], after: &[Seen]) -> (Vec<usize>, Vec<usize>) {
    (0..record.len()).partition(|&i| record[i].real() || after.get(i).is_some_and(Seen::real))
}

/// The title texture a texture view names: its description as words, where
/// its memory is, the view's words 0-9 (none: the texture's own), and the
/// host resource made for it, if one is.
struct Named {
    words: [u32; 14],
    address: u64,
    view: Option<[u32; 10]>,
    expected: Option<ID3D12Resource>,
    first_shown: u32,
    resource: usize,
}

/// The texture `view` names, if it is a texture view.
fn named(view: &View) -> Option<Named> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let this = crate::resource::placed_known(address, resource);
            let host = this.and_then(crate::resource::audit_texture);
            Some(Named {
                words: *resource,
                address,
                view: desc[..10].try_into().ok(),
                expected: host.and_then(|(_, _, h)| h),
                first_shown: this.and_then(crate::resource::first_shown).unwrap_or(0),
                resource: this.map_or(0, |t| t as usize),
            })
        }
        View::Shader(object, desc) => {
            let this = *object as crate::object::This;
            let (words, address, expected) = crate::resource::audit_texture(this)?;
            Some(Named {
                words,
                address,
                view: *desc,
                expected,
                first_shown: crate::resource::first_shown(this).unwrap_or(0),
                resource: this as usize,
            })
        }
        _ => None,
    }
}

/// D3D12's identity component mapping.
const IDENTITY: u32 = 0x1688;

/// Whether `format` is typeless (the first of its family, as `fits` asks).
fn typeless(format: u32) -> bool {
    use crate::resource::family;
    family(format) == format && family(format + 1) == format
}

fn srgb(format: u32) -> bool {
    crate::resource::SRGB.iter().any(|&(s, _)| s == format)
}

/// The facts about a texture view's host resource `shown` against the title
/// texture `n` it names: (format differs, dims differ, other resource, mip
/// clamp, swizzle, sRGB lost).
fn texture_facts(n: &Named, shown: &ID3D12Resource) -> [bool; 6] {
    use crate::resource::{family, pc_format, target_format};
    // SAFETY: a live resource (the slot holds it).
    let d = unsafe { shown.GetDesc() };
    let own = pc_format(n.words[8]);
    let stand_in = target_format(own);
    let host = d.Format.0 as u32;
    let format_differs = !(host == own
        || host == stand_in
        || family(host) == family(own)
        || family(host) == family(stand_in));
    let width = u64::from(n.words[4]) | u64::from(n.words[5]) << 32;
    let (height, depth) = (n.words[6], n.words[7] & 0xffff);
    let dims_differ = d.Width != width || d.Height != height.max(1) || u32::from(d.DepthOrArraySize) != depth.max(1);
    let other_resource = n.expected.as_ref().is_none_or(|e| e != shown);
    let host_levels = u32::from(d.MipLevels).max(1);
    let (mut mip_clamp, mut swizzle, mut srgb_lost) = (false, false, false);
    if let Some(v) = n.view {
        // Dimensions with a first level and levels in words 4 and 5: 1D,
        // 1D array, 2D, 2D array, 3D, cube, cube array.
        if matches!(v[1], 2..=5 | 8..=10) {
            let (first, count) = (v[4], v[5]);
            mip_clamp = first >= host_levels
                || (count != u32::MAX && count != 0 && first.saturating_add(count) > host_levels)
                || n.first_shown > first;
        }
        swizzle = v[2] != IDENTITY;
        let view_format = pc_format(v[0]);
        srgb_lost = view_format != 0 && !typeless(host) && family(view_format) == family(host) && srgb(view_format) != srgb(host);
    } else {
        mip_clamp = n.first_shown > 0;
    }
    [format_differs, dims_differ, other_resource, mip_clamp, swizzle, srgb_lost]
}

impl HostHeap {
    /// VIcky (`VICTORY_SLOT_AUDIT`): each of `slots` (title slot, its
    /// descriptor handle) as it is now, under the slot state (its read
    /// lock, once for all of them). Nothing is made or counted as a use.
    pub(crate) fn slot_audit(&self, slots: &[(u32, u64)]) -> Vec<Seen> {
        // The descriptors first, each read twice in a row.
        let reads: Vec<([u32; 8], [u32; 8])> = slots
            .iter()
            .map(|&(_, handle)| (view_fixes::words_now::<8>(handle), view_fixes::words_now::<8>(handle)))
            .collect();
        let made = self.made.read().unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .zip(reads)
            .map(|(&(index, _), (first, second))| {
                let [tag, i, generation] = [first[0], first[1], first[2]];
                let record_key = if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 };
                let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
                let n = view.as_ref().and_then(named);
                let mut f = Facts { torn: first != second, view: view.is_some(), record_key, ..Facts::default() };
                let host = (index < self.mirrored()).then(|| made.host(index)).flatten();
                if let Some(host) = host {
                    f.host = true;
                    if let (Some(map), Some(m)) = (made.map.as_ref(), &self.map)
                        && let Some(at) = index.checked_sub(map.window()).filter(|&at| at < map.len())
                    {
                        // SAFETY: entry `at` of the mapped heap map.
                        let published = unsafe { (m.at as *const u32).add(at as usize).read_volatile() };
                        f.map_differs = published != map.entry(index);
                    }
                    f.key = made.key_of(host).unwrap_or(0);
                    if f.key != 0 && f.key != record_key {
                        let old = view_at(f.key as u32, (f.key >> 32) as u32);
                        f.padding_only = matches!(
                            (&old, &view),
                            (Some(View::Placed(u, r, d)), Some(View::Placed(u2, r2, d2)))
                                if u == u2 && d == d2 && r != r2 && view_fixes::same_resource_with(r, r2, true)
                        );
                    }
                    let shown: Option<ID3D12Resource> = self.kept.with(host, |slot| slot.and_then(|kept| kept.clone()));
                    f.shown = shown.is_some();
                    if let (Some(n), Some(shown)) = (&n, &shown) {
                        [f.format_differs, f.dims_differ, f.other_resource, f.mip_clamp, f.swizzle, f.srgb_lost] =
                            texture_facts(n, shown);
                    }
                }
                let (address, format, width, height, resource) = n.as_ref().map_or((0, 0, 0, 0, 0), |n| {
                    (n.address, n.words[8], u64::from(n.words[4]) | u64::from(n.words[5]) << 32, n.words[6], n.resource)
                });
                Seen { kind: classify(&f), address, format, width, height, resource }
            })
            .collect()
    }

    /// VIcky (`VICTORY_DUMP_RECORD=card`, `crate::draw::frame_dump::records`):
    /// of title slot `index` (descriptor handle `handle`; a sampler heap's
    /// too): whether it has a host slot, the record its host slot was made
    /// from (0: none) and the record the slot holds now (0: none). Nothing
    /// is made.
    pub(crate) fn slot_keys(&self, index: u32, handle: u64) -> (bool, u64, u64) {
        let [tag, i, generation] = view_fixes::words_now::<3>(handle);
        let record_key = if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 };
        let made = self.made.read().unwrap_or_else(|e| e.into_inner());
        match (index < self.mirrored()).then(|| made.host(index)).flatten() {
            Some(host) => (true, made.key_of(host).unwrap_or(0), record_key),
            None => (false, 0, record_key),
        }
    }

    /// VIcky (`VICTORY_FRAME_DUMP`, `crate::draw::frame_dump`): the host
    /// resource title slot `index`'s host view shows now, if it has a host
    /// slot that keeps one. Nothing is made or counted as a use.
    pub(crate) fn slot_shown(&self, index: u32) -> Option<ID3D12Resource> {
        let made = self.made.read().unwrap_or_else(|e| e.into_inner());
        let host = (index < self.mirrored()).then(|| made.host(index)).flatten()?;
        self.kept.with(host, |slot| slot.and_then(|kept| kept.clone()))
    }

    /// VIcky (`VICTORY_DUMP_RECORD=gpu`, `crate::draw::frame_dump::records`):
    /// the host slot title slot `index` is made in now (`None`: it has none,
    /// and a shader reading it by index reads the guard slot), and past the
    /// heap map's identity window its map entry as the pool's bookkeeping
    /// holds it and as the mapped buffer the card reads holds it. Nothing is
    /// made.
    pub(crate) fn probe_slot(&self, index: u32) -> (Option<u32>, Option<(u32, u32)>) {
        let made = self.made.read().unwrap_or_else(|e| e.into_inner());
        let host = (index < self.mirrored()).then(|| made.host(index)).flatten();
        let entries = match (made.map.as_ref(), &self.map) {
            (Some(map), Some(m)) => index.checked_sub(map.window()).filter(|&at| at < map.len()).map(|at| {
                // SAFETY: entry `at` of the mapped heap map.
                let published = unsafe { (m.at as *const u32).add(at as usize).read_volatile() };
                (map.entry(index), published)
            }),
            _ => None,
        };
        (host, entries)
    }

    /// VIcky (`VICTORY_DUMP_RECORD=gpu`): makes slot `at` (a dynamic one) a
    /// shader view of `shown` as the host makes title view `view` in a slot
    /// (`make`: the title's description in the host's format, fitted to the
    /// resource, the level rules applied, levels on demand shown from their
    /// first level), kept while the slot is. The descriptions it was made
    /// with, or why none was made (the slot is then a null view).
    pub(crate) fn probe_view_at(&self, at: u32, view: &View, shown: &ID3D12Resource) -> Result<ProbeView, &'static str> {
        use windows::Win32::Graphics::Direct3D12::*;
        let made = (|| {
            let host = crate::host::host().ok_or("no host device")?;
            let placed = super::placed_texture(view);
            let View::Shader(resource, words) = placed.as_ref().unwrap_or(view) else {
                return Err("not a shader view of a texture");
            };
            let resource = *resource as crate::object::This;
            let mut desc = words.as_ref().map(super::srv_desc);
            if !super::fits(shown, desc.as_mut().map(|d| &mut d.Format), false) {
                return Err("the title's view does not fit the resource");
            }
            crate::miplevels::view(resource, shown, &mut desc);
            // SAFETY: a live resource.
            let own = unsafe { shown.GetDesc() };
            if let Some(first) = crate::resource::first_shown(resource)
                && first > 0
            {
                let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: own.Format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                    },
                };
                crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
            }
            let dimension = desc.as_ref().map_or(D3D12_SRV_DIMENSION_TEXTURE2D, |d| d.ViewDimension);
            if dimension != D3D12_SRV_DIMENSION_TEXTURE2D || own.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
                return Err("not a 2D view of a 2D texture (the probe reads 2D textures)");
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe { host.device.CreateShaderResourceView(shown, desc.as_ref().map(std::ptr::from_ref), self.cpu(at)) };
            Ok(ProbeView::of(&own, desc.as_ref()))
        })();
        match made {
            Ok(_) => self.keep(at, Some(shown.clone())),
            Err(_) => self.make_null(at),
        }
        made
    }

    /// VIcky (`VICTORY_POOL_PIN`): of `slots` (title slot, handle), those
    /// that name a title texture now, each with its texture object (0: none
    /// made yet). No lock is taken; nothing is made.
    pub(crate) fn slot_textures(&self, slots: &[(u32, u64)]) -> Vec<(u32, usize)> {
        slots
            .iter()
            .filter_map(|&(index, handle)| {
                let [tag, i, generation] = view_fixes::words_now::<3>(handle);
                let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()?;
                named(&view).filter(|n| n.address != 0).map(|n| (index, n.resource))
            })
            .collect()
    }

    /// VIcky (`VICTORY_SLOT_AUDIT`, `VICTORY_POOL_PIN`): what the queue of
    /// textures picked by index holds for title slot `index` now.
    pub(crate) fn queued_upload(&self, index: u32) -> Queued {
        let textures = crate::lot4::locks::mutex(crate::lot4::locks::Lock::Textures, &self.textures);
        match textures.slots.get(&index) {
            None => Queued::default(),
            Some(w) => Queued {
                queued: true,
                pending: w.checked.2 == 0 && w.mapped == 0,
                checked: (w.checked.2 != 0).then_some((w.checked.0, w.checked.1)),
                exact: w.exact,
            },
        }
    }

    /// VIcky (`VICTORY_DUMP_RECORD`, `crate::draw::frame_dump::records`): the
    /// queue's entry for title slot `index` now, if it has one: the frames
    /// (`crate::frame::current`'s) it is due from and was written in, its
    /// looks in a row that found nothing, the bytes mapped at an upload in
    /// part (0: none), the frame of a whole upload looked at again (0: none),
    /// and whether it is held back for room on the card.
    pub(crate) fn queue_entry(&self, index: u32) -> Option<QueueEntry> {
        let textures = crate::lot4::locks::mutex(crate::lot4::locks::Lock::Textures, &self.textures);
        let w = textures.slots.get(&index)?;
        Some(QueueEntry {
            due: w.due,
            written: w.written,
            looks: w.looks,
            mapped: w.mapped,
            checked_at: if w.checked.2 != 0 { w.checked.4.max(1) } else { 0 },
            held: textures.held.contains_key(&index),
        })
    }
}

/// What [`HostHeap::probe_view_at`] made a view with: the resource
/// (dimension, format, width, height, depth or slices, levels) and the view
/// (format, first level, levels, `ResourceMinLODClamp`; none: the
/// resource's own, all of it).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ProbeView {
    pub(crate) dimension: i32,
    pub(crate) format: i32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) depth: u16,
    pub(crate) levels: u16,
    pub(crate) view: Option<(i32, u32, u32, f32)>,
}

impl ProbeView {
    fn of(
        own: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
        desc: Option<&windows::Win32::Graphics::Direct3D12::D3D12_SHADER_RESOURCE_VIEW_DESC>,
    ) -> Self {
        use windows::Win32::Graphics::Direct3D12::D3D12_SRV_DIMENSION_TEXTURE2D;
        ProbeView {
            dimension: own.Dimension.0,
            format: own.Format.0,
            width: own.Width,
            height: own.Height,
            depth: own.DepthOrArraySize,
            levels: own.MipLevels,
            view: desc.map(|d| {
                // SAFETY: `ViewDimension` selects `Texture2D` (the only kind
                // `probe_view_at` makes).
                let t = (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D).then(|| unsafe { d.Anonymous.Texture2D });
                t.map_or((d.Format.0, 0, 0, 0.0), |t| (d.Format.0, t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp))
            }),
        }
    }
}

/// A slot's entry in the queue of textures picked by index
/// ([`HostHeap::queue_entry`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QueueEntry {
    pub(crate) due: u64,
    pub(crate) written: u64,
    pub(crate) looks: u8,
    pub(crate) mapped: u64,
    pub(crate) checked_at: u64,
    pub(crate) held: bool,
}

/// What the queue of textures picked by index holds for a slot
/// ([`HostHeap::queued_upload`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Queued {
    /// In the queue (due, waiting for its memory, or for a later look).
    pub(crate) queued: bool,
    /// Its current write has had no upload yet, whole or in part.
    pub(crate) pending: bool,
    /// Uploaded and looked at again: its memory (address, bytes).
    pub(crate) checked: Option<(u64, u64)>,
    /// Part B (`VICTORY_TEXTURE_EXACT`): the full hash of the bytes its
    /// upload's detiling took (0: not known).
    pub(crate) exact: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(address: u64) -> Seen {
        Seen { kind: Kind::Unmade, address, format: 0, width: 0, height: 0, resource: 0 }
    }

    /// The noise filter: a candidate that names no title texture at either
    /// look (the small words 1-4 of the bake's constants) is noise; one that
    /// names a texture at record time, or only after the submission, is
    /// real.
    #[test]
    fn candidates_without_a_texture_at_both_looks_are_noise() {
        let record = [seen(0), seen(0x1000), seen(0), seen(0x3000)];
        let after = [seen(0), seen(0x1000), seen(0x2000), seen(0)];
        let (real, noise) = split_real(&record, &after);
        assert_eq!(real, [1, 2, 3]);
        assert_eq!(noise, [0]);
        // No look after (a frame window's slot not submitted yet): record time alone.
        let (real, noise) = split_real(&record, &[]);
        assert_eq!((real, noise), (vec![1, 3], vec![0, 2]));
        assert!(!seen(0).real());
    }

    /// A slot that is right is ok; each fault gives its kind, and when
    /// several hold, the first in the module's order wins.
    #[test]
    fn the_audit_classifies_a_slot_by_its_first_fault() {
        let ok = Facts { view: true, host: true, key: 5, record_key: 5, shown: true, ..Facts::default() };
        assert_eq!(classify(&ok), Kind::Ok);
        let with = |change: fn(&mut Facts)| {
            let mut f = ok;
            change(&mut f);
            classify(&f)
        };
        assert_eq!(with(|f| f.torn = true), Kind::Torn);
        assert_eq!(with(|f| f.view = false), Kind::NoView);
        assert_eq!(with(|f| f.host = false), Kind::NoPoolSlot);
        assert_eq!(with(|f| f.map_differs = true), Kind::Map);
        assert_eq!(with(|f| f.key = 0), Kind::Unmade);
        assert_eq!(with(|f| f.shown = false), Kind::Unmade);
        assert_eq!(with(|f| f.key = 6), Kind::StaleKey);
        assert_eq!(
            with(|f| {
                f.key = 6;
                f.padding_only = true;
            }),
            Kind::PaddingOnly
        );
        assert_eq!(with(|f| f.format_differs = true), Kind::Format);
        assert_eq!(with(|f| f.dims_differ = true), Kind::Dims);
        assert_eq!(with(|f| f.other_resource = true), Kind::OtherResource);
        assert_eq!(with(|f| f.mip_clamp = true), Kind::MipClamp);
        assert_eq!(with(|f| f.swizzle = true), Kind::Swizzle);
        assert_eq!(with(|f| f.srgb_lost = true), Kind::SrgbLost);
        // The order: a torn slot with no pool slot is torn; a slot with no
        // pool slot that would also be stale says no-pool-slot; padding
        // only counts for a stale key.
        assert_eq!(
            with(|f| {
                f.torn = true;
                f.host = false;
            }),
            Kind::Torn
        );
        assert_eq!(
            with(|f| {
                f.host = false;
                f.key = 6;
            }),
            Kind::NoPoolSlot
        );
        assert_eq!(with(|f| f.padding_only = true), Kind::Ok);
        assert_eq!(
            with(|f| {
                f.format_differs = true;
                f.other_resource = true;
            }),
            Kind::Format
        );
        // Every kind has a name of its own.
        let mut names: Vec<&str> = Kind::ALL.iter().map(|k| k.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Kind::ALL.len());
    }
}
