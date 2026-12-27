use crate::filter::NUM_KEYPOINTS;

const TARGET_ASPECT: f32 = 192.0 / 256.0; // 3:4 width / height
const MIN_VALID_KPTS: usize = 4;
const SCORE_THRESHOLD: f32 = 0.35;
const BBOX_EXPAND: f32 = 1.35;
const MIN_ROI_HEIGHT: f32 = 0.30;
const TRACK_SMOOTH_ALPHA: f32 = 0.50;
const FALLBACK_SMOOTH_ALPHA: f32 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roi {
    pub x0: f32,
    pub y0: f32,
    pub w: f32,
    pub h: f32,
}

impl Roi {
    pub const fn unit() -> Self {
        Self {
            x0: 0.0,
            y0: 0.0,
            w: 1.0,
            h: 1.0,
        }
    }

    /// Computes an aspect-preserving crop centered on the full frame for a given aspect ratio.
    pub fn full_frame_aspect(video_w: u32, video_h: u32, target_aspect: f32) -> Self {
        if video_w == 0 || video_h == 0 || target_aspect <= 0.0 {
            return Self::unit();
        }
        let vw = video_w as f32;
        let vh = video_h as f32;
        let video_aspect = vw / vh;

        if video_aspect >= target_aspect {
            let crop_h = video_aspect / target_aspect;
            Self {
                x0: 0.0,
                y0: 0.5 - 0.5 * crop_h,
                w: 1.0,
                h: crop_h,
            }
        } else {
            let crop_w = target_aspect / video_aspect;
            Self {
                x0: 0.5 - 0.5 * crop_w,
                y0: 0.0,
                w: crop_w,
                h: 1.0,
            }
        }
    }

    /// Computes an aspect-preserving 3:4 (192:256) crop centered on the full frame
    /// so the entire frame fits inside without distortion (excess region zero-padded in shader).
    pub fn full_frame(video_w: u32, video_h: u32) -> Self {
        Self::full_frame_aspect(video_w, video_h, TARGET_ASPECT)
    }

    /// Computes an aspect-preserving expanded RoI from a normalized xyxy person box.
    #[allow(clippy::too_many_arguments)]
    pub fn from_person_box(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        video_w: u32,
        video_h: u32,
        target_aspect: f32,
        expand: f32,
    ) -> Self {
        if video_w == 0 || video_h == 0 {
            return Self::unit();
        }
        let vw = video_w as f32;
        let vh = video_h as f32;
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let bw_px = (x1 - x0).max(0.04) * vw * expand;
        let bh_px = (y1 - y0).max(0.04) * vh * expand;
        let crop_h_px = bh_px.max(bw_px / target_aspect);
        let crop_w_px = crop_h_px * target_aspect;
        let w = crop_w_px / vw;
        let h = crop_h_px / vh;
        Self {
            x0: cx - 0.5 * w,
            y0: cy - 0.5 * h,
            w,
            h,
        }
    }

    fn lerp(self, target: Self, alpha: f32) -> Self {
        Self {
            x0: self.x0 + alpha * (target.x0 - self.x0),
            y0: self.y0 + alpha * (target.y0 - self.y0),
            w: self.w + alpha * (target.w - self.w),
            h: self.h + alpha * (target.h - self.h),
        }
    }
}

pub struct RoiTracker {
    pub current: Roi,
    pub enabled: bool,
    pub target_aspect: f32,
    initialized: bool,
}

impl Default for RoiTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl RoiTracker {
    pub const fn new() -> Self {
        Self::with_aspect(TARGET_ASPECT)
    }

    pub const fn with_aspect(target_aspect: f32) -> Self {
        Self {
            current: Roi::unit(),
            enabled: true,
            target_aspect,
            initialized: false,
        }
    }

    pub fn set_from_box(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, video_w: u32, video_h: u32) {
        self.current = Roi::from_person_box(x0, y0, x1, y1, video_w, video_h, self.target_aspect, 1.25);
        self.initialized = true;
    }

    pub fn reset(&mut self) {
        self.current = Roi::unit();
        self.initialized = false;
    }

    /// Ensures `current` is initialized to the full-frame aspect-preserving RoI before frame 0.
    pub fn ensure_initialized(&mut self, video_w: u32, video_h: u32) {
        if !self.initialized {
            self.current = Roi::full_frame_aspect(video_w, video_h, self.target_aspect);
            self.initialized = true;
        }
    }

    /// Transforms normalized crop coordinates [0, 1] into normalized video coordinates.
    pub fn map_crop_to_video(&self, kpts: &mut [f32; NUM_KEYPOINTS * 3]) {
        for i in 0..NUM_KEYPOINTS {
            kpts[i * 3] = self.current.x0 + kpts[i * 3] * self.current.w;
            kpts[i * 3 + 1] = self.current.y0 + kpts[i * 3 + 1] * self.current.h;
        }
    }

    /// Updates the tracked RoI from video-space keypoints, smoothly falling back to
    /// the full-frame aspect-preserving crop when confidence drops or tracking is disabled.
    pub fn update(&mut self, kpts_video: &[f32; NUM_KEYPOINTS * 3], video_w: u32, video_h: u32) {
        let full = Roi::full_frame_aspect(video_w, video_h, self.target_aspect);
        if !self.enabled {
            if !self.initialized {
                self.current = full;
                self.initialized = true;
            }
            return;
        }
        if video_w == 0 || video_h == 0 {
            self.current = if self.initialized {
                self.current.lerp(full, FALLBACK_SMOOTH_ALPHA)
            } else {
                full
            };
            self.initialized = true;
            return;
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut valid_count = 0usize;

        for i in 0..NUM_KEYPOINTS {
            let x = kpts_video[i * 3];
            let y = kpts_video[i * 3 + 1];
            let score = kpts_video[i * 3 + 2];
            if score >= SCORE_THRESHOLD && x.is_finite() && y.is_finite() {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                valid_count += 1;
            }
        }

        if valid_count < MIN_VALID_KPTS {
            self.current = self.current.lerp(full, FALLBACK_SMOOTH_ALPHA);
            return;
        }

        let vw = video_w as f32;
        let vh = video_h as f32;
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);

        // Work in pixel space to enforce exact 3:4 aspect ratio
        let box_w_px = (max_x - min_x).max(0.05) * vw * BBOX_EXPAND;
        let box_h_px = (max_y - min_y).max(0.05) * vh * BBOX_EXPAND;

        let mut crop_h_px = box_h_px.max(box_w_px / self.target_aspect);
        crop_h_px = crop_h_px.max(MIN_ROI_HEIGHT * vh);
        let crop_w_px = crop_h_px * self.target_aspect;

        let target_w = (crop_w_px / vw).min(full.w);
        let target_h = (crop_h_px / vh).min(full.h);

        let target = Roi {
            x0: cx - 0.5 * target_w,
            y0: cy - 0.5 * target_h,
            w: target_w,
            h: target_h,
        };

        self.current = self.current.lerp(target, TRACK_SMOOTH_ALPHA);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_frame_preserves_3_to_4_aspect_landscape() {
        let roi = Roi::full_frame(1280, 720);
        let px_w = roi.w * 1280.0;
        let px_h = roi.h * 720.0;
        assert!((px_w / px_h - TARGET_ASPECT).abs() < 1e-4);
        assert_eq!(roi.x0, 0.0);
        assert_eq!(roi.w, 1.0);
        assert!(roi.y0 < 0.0 && roi.h > 1.0);
    }

    #[test]
    fn full_frame_preserves_3_to_4_aspect_portrait() {
        let roi = Roi::full_frame(720, 1280);
        let px_w = roi.w * 720.0;
        let px_h = roi.h * 1280.0;
        assert!((px_w / px_h - TARGET_ASPECT).abs() < 1e-4);
        assert_eq!(roi.y0, 0.0);
        assert_eq!(roi.h, 1.0);
        assert!(roi.x0 < 0.0 && roi.w > 1.0);
    }

    #[test]
    fn map_crop_to_video_round_trip() {
        let mut tracker = RoiTracker::new();
        tracker.current = Roi {
            x0: 0.2,
            y0: 0.1,
            w: 0.5,
            h: 0.8,
        };
        let mut kpts = [0.0f32; NUM_KEYPOINTS * 3];
        kpts[0] = 0.4;
        kpts[1] = 0.5;
        kpts[2] = 0.9;
        tracker.map_crop_to_video(&mut kpts);
        assert!((kpts[0] - 0.4).abs() < 1e-5);
        assert!((kpts[1] - 0.5).abs() < 1e-5);
        assert_eq!(kpts[2], 0.9);
    }

    #[test]
    fn update_tracks_high_confidence_person_and_falls_back() {
        let mut tracker = RoiTracker::new();
        tracker.ensure_initialized(640, 480);
        let initial_h = tracker.current.h;

        let mut kpts = [0.0f32; NUM_KEYPOINTS * 3];
        for i in 0..6 {
            kpts[i * 3] = 0.45 + (i as f32) * 0.02;
            kpts[i * 3 + 1] = 0.30 + (i as f32) * 0.04;
            kpts[i * 3 + 2] = 0.9;
        }
        tracker.update(&kpts, 640, 480);
        assert!(tracker.current.h < initial_h);

        // Low confidence fallback moves back toward full frame height
        let tracked_h = tracker.current.h;
        let low_conf = [0.0f32; NUM_KEYPOINTS * 3];
        tracker.update(&low_conf, 640, 480);
        assert!(tracker.current.h > tracked_h);
    }

    #[test]
    fn from_person_box_and_with_aspect() {
        let mut tracker = RoiTracker::with_aspect(256.0 / 320.0);
        tracker.set_from_box(0.2, 0.2, 0.5, 0.8, 1280, 720);
        let px_w = tracker.current.w * 1280.0;
        let px_h = tracker.current.h * 720.0;
        assert!((px_w / px_h - (256.0 / 320.0)).abs() < 1e-4);
        assert!((tracker.current.x0 + 0.5 * tracker.current.w - 0.35).abs() < 1e-4);
        assert!((tracker.current.y0 + 0.5 * tracker.current.h - 0.50).abs() < 1e-4);
    }
}
