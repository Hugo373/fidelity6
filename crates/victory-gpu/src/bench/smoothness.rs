//! Present pacing definitions from VIctory-NVIDIA #4376, scoped to a bench window.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SmoothnessReport {
    pub present_samples: u64,
    pub gap_samples: u64,
    pub hitches: u64,
    pub pauses: u64,
    pub longest_gap_ms: f64,
    pub variability_ms: f64,
    pub visual: Option<VisualReport>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisualReport {
    pub sampled_frames: u64,
    pub tested_triplets: u64,
    pub flickers: u64,
    pub black_flashes: u64,
    pub frozen_frames: u64,
}

impl std::fmt::Display for VisualReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, concat!(
            "{{\"sampled_frames\": {}, \"tested_triplets\": {}, \"flickers\": {}, ",
            "\"black_flashes\": {}, \"frozen_frames\": {}}}"
        ), self.sampled_frames, self.tested_triplets, self.flickers, self.black_flashes, self.frozen_frames)
    }
}

#[cfg(any(windows, test))]
mod tracking {
    use super::{SmoothnessReport, VisualReport};
    use std::time::Instant;

    const RECENT: usize = 120;

    pub(in crate::bench) struct Tracker {
        report: SmoothnessReport,
        last_present: Option<Instant>,
        recent: [f64; RECENT],
        recent_len: usize,
        next: usize,
        previous_measured_gap: Option<f64>,
        delta_sum: f64,
        deltas: u64,
    }

    impl Tracker {
        pub(in crate::bench) fn new(visual: bool) -> Self {
            Self {
                report: SmoothnessReport {
                    visual: visual.then(VisualReport::default),
                    ..SmoothnessReport::default()
                },
                last_present: None,
                recent: [0.0; RECENT],
                recent_len: 0,
                next: 0,
                previous_measured_gap: None,
                delta_sum: 0.0,
                deltas: 0,
            }
        }

        pub(in crate::bench) fn present(&mut self, at: Instant, measured: bool) {
            self.report.present_samples += u64::from(measured);
            let Some(last) = self.last_present.replace(at) else { return };
            let gap = at.duration_since(last).as_secs_f64() * 1_000.0;
            if measured {
                self.report.gap_samples += 1;
                self.report.longest_gap_ms = self.report.longest_gap_ms.max(gap);
                self.report.pauses += u64::from(gap > 150.0);
                if gap > 50.0 && self.recent_len > 0 {
                    let mut scratch = self.recent;
                    let (_, median, _) = scratch[..self.recent_len]
                        .select_nth_unstable_by(self.recent_len / 2, f64::total_cmp);
                    self.report.hitches += u64::from(gap > 2.0 * *median);
                }
                if let Some(previous) = self.previous_measured_gap.replace(gap) {
                    self.delta_sum += (gap - previous).abs();
                    self.deltas += 1;
                }
            } else {
                self.previous_measured_gap = None;
            }
            self.recent[self.next] = gap;
            self.next = (self.next + 1) % RECENT;
            self.recent_len = (self.recent_len + 1).min(RECENT);
        }

        #[cfg(any(feature = "diagnostics", test))]
        pub(in crate::bench) fn visual(
            &mut self,
            in_window: impl Fn(u64) -> bool,
            frame: u64,
            middle: Option<(u64, bool, bool)>,
            double_black_at: Option<u64>,
            frozen_at: Option<u64>,
        ) {
            let Some(report) = self.report.visual.as_mut() else { return };
            if in_window(frame) {
                report.sampled_frames += 1;
            }
            if let Some((middle_frame, flicker, black_flash)) = middle
                && in_window(middle_frame)
            {
                report.tested_triplets += 1;
                report.flickers += u64::from(flicker);
                report.black_flashes += u64::from(black_flash);
            }
            report.black_flashes += u64::from(double_black_at.is_some_and(&in_window));
            report.frozen_frames += u64::from(frozen_at.is_some_and(in_window));
        }

        pub(in crate::bench) fn report(&self) -> SmoothnessReport {
            SmoothnessReport {
                variability_ms: if self.deltas == 0 { 0.0 } else { self.delta_sum / self.deltas as f64 },
                ..self.report
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Duration;

        fn run(warmup: &[u64], measured: &[u64]) -> SmoothnessReport {
            let mut tracker = Tracker::new(false);
            let mut at = Instant::now();
            tracker.present(at, false);
            for (gaps, measure) in [(warmup, false), (measured, true)] {
                for &gap in gaps {
                    at += Duration::from_millis(gap);
                    tracker.present(at, measure);
                }
            }
            tracker.report()
        }

        #[test]
        fn hitch_thresholds_are_strict_and_pauses_are_independent() {
            assert_eq!(run(&[20; 120], &[50, 51]).hitches, 1);
            assert_eq!(run(&[40; 120], &[80, 81]).hitches, 1);
            let report = run(&[100; 120], &[150, 151, 201]);
            assert_eq!((report.hitches, report.pauses, report.longest_gap_ms), (1, 2, 201.0));
        }

        #[test]
        fn pacing_uses_only_the_last_120_gaps_and_excludes_warmup_from_totals() {
            let warmup = [[100; 120], [20; 120]].concat();
            let report = run(&warmup, &[60, 20, 60]);
            assert_eq!((report.present_samples, report.gap_samples, report.hitches), (3, 3, 2));
            assert_eq!(report.variability_ms, 40.0);
            assert_eq!(run(&[], &[250]).hitches, 0); // no prior baseline
        }

        #[test]
        fn delayed_visual_events_are_attributed_to_the_frame_that_showed_them() {
            let mut tracker = Tracker::new(true);
            let window = |frame| (3..=5).contains(&frame);
            tracker.visual(window, 3, Some((2, true, true)), None, None);
            tracker.visual(window, 4, Some((3, false, true)), Some(2), None);
            tracker.visual(window, 5, Some((4, true, false)), Some(3), Some(4));
            assert_eq!(tracker.report().visual, Some(VisualReport {
                sampled_frames: 3,
                tested_triplets: 2,
                flickers: 1,
                black_flashes: 2,
                frozen_frames: 1,
            }));
        }
    }
}

#[cfg(windows)]
pub(super) use tracking::Tracker;
