//! VIcky (`VICTORY_ALIAS_COPY_AFTER_CPU=1`, `crate::texalias`; off by
//! default): the list's side of the alias copies by source. Port of
//! Biskwit/VIctory-reloaded `d59b637cbb` (`HostList::alias_source_changed`).
//!
//! `crate::texture::alias` copies a texture the host writes into the texture
//! of a view the title placed in its memory, the first time the list reads
//! the view (`HostList::first_use`) and after a use of the source in another
//! way. But `first_use` is the same question the upload from title memory
//! asks (`crate::texture::upload`): a list that uploaded the view from title
//! memory first never copied the host's texels over it, and the view kept the
//! CPU's bytes ("another colourway"). With the switch the list keeps, for
//! each such view, the source it was last copied from, and a view not copied
//! from that source in this list is copied.

use super::HostList;

impl HostList {
    /// Notes the list brings `view` up to date (as `first_use` does), and
    /// says whether it has not been copied from `source` in this list yet
    /// (the last source it was copied from is another, or none).
    pub(crate) fn alias_source_changed(&self, view: usize, source: usize) -> bool {
        let mut deferred = self.deferred();
        deferred.textures.insert(view);
        alias_source_new(&mut deferred.texture_aliases, view, source)
    }
}

/// Notes in `sources` that `view` is copied from `source`, and says whether
/// it was not copied from it before. Pure, for testing.
pub(crate) fn alias_source_new(sources: &mut std::collections::HashMap<usize, usize>, view: usize, source: usize) -> bool {
    sources.insert(view, source) != Some(source)
}

#[cfg(test)]
mod tests {
    use super::alias_source_new;

    /// A view is copied the first time from a source, again from another
    /// source, and not twice from the same one; views apart.
    #[test]
    fn an_alias_copy_comes_for_a_new_source_only() {
        let mut sources = std::collections::HashMap::new();
        assert!(alias_source_new(&mut sources, 1, 10));
        assert!(!alias_source_new(&mut sources, 1, 10));
        assert!(alias_source_new(&mut sources, 1, 11));
        assert!(alias_source_new(&mut sources, 2, 10));
        assert!(!alias_source_new(&mut sources, 2, 10));
    }
}
