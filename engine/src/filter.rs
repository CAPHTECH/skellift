use std::f32::consts::PI;

const MIN_CONFIDENCE_UPDATE: f32 = 0.15;

#[derive(Clone, Copy)]
struct ScalarOneEuro {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
    t_prev: Option<f64>,
}

impl ScalarOneEuro {
    const fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
            t_prev: None,
        }
    }

    fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
        self.t_prev = None;
    }

    #[inline]
    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * PI * cutoff);
        1.0 / (1.0 + tau / dt)
    }

    #[inline]
    fn filter(&mut self, x: f32, t_sec: f64, score: f32) -> f32 {
        if !x.is_finite() {
            return self.x_prev.unwrap_or(0.0);
        }
        let (Some(x_prev), Some(t_prev)) = (self.x_prev, self.t_prev) else {
            self.x_prev = Some(x);
            self.t_prev = Some(t_sec);
            return x;
        };

        // Hold previous filtered coordinate when confidence is very low to suppress jumps.
        if score < MIN_CONFIDENCE_UPDATE {
            return x_prev;
        }

        let dt = (t_sec - t_prev) as f32;
        if !dt.is_finite() || dt <= 1e-5 {
            return x_prev;
        }
        self.t_prev = Some(t_sec);

        let dx = (x - x_prev) / dt;
        let a_d = Self::alpha(self.d_cutoff, dt);
        let ed_x = a_d * dx + (1.0 - a_d) * self.dx_prev;
        self.dx_prev = ed_x;

        let beta_scaled = self.beta * score.clamp(MIN_CONFIDENCE_UPDATE, 1.0);
        let cutoff = self.min_cutoff + beta_scaled * ed_x.abs();
        let a = Self::alpha(cutoff, dt);
        let x_hat = a * x + (1.0 - a) * x_prev;
        self.x_prev = Some(x_hat);
        x_hat
    }
}

pub const NUM_KEYPOINTS: usize = 17;

pub struct PoseFilterBank {
    fx: [ScalarOneEuro; NUM_KEYPOINTS],
    fy: [ScalarOneEuro; NUM_KEYPOINTS],
    enabled: bool,
}

impl PoseFilterBank {
    pub const fn new(min_cutoff: f32, beta: f32) -> Self {
        let f = ScalarOneEuro::new(min_cutoff, beta, 2.0);
        Self {
            fx: [f; NUM_KEYPOINTS],
            fy: [f; NUM_KEYPOINTS],
            enabled: true,
        }
    }

    pub fn set_params(&mut self, enabled: bool, min_cutoff: f32, beta: f32) {
        let re_enabled = enabled && !self.enabled;
        self.enabled = enabled;
        for i in 0..NUM_KEYPOINTS {
            self.fx[i].min_cutoff = min_cutoff;
            self.fx[i].beta = beta;
            self.fy[i].min_cutoff = min_cutoff;
            self.fy[i].beta = beta;
        }
        if re_enabled {
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        for i in 0..NUM_KEYPOINTS {
            self.fx[i].reset();
            self.fy[i].reset();
        }
    }

    pub fn apply(&mut self, raw: &mut [f32; NUM_KEYPOINTS * 3], timestamp_ms: f64) {
        if !self.enabled {
            return;
        }
        let t_sec = timestamp_ms * 0.001;
        for i in 0..NUM_KEYPOINTS {
            let score = raw[i * 3 + 2];
            raw[i * 3] = self.fx[i].filter(raw[i * 3], t_sec, score);
            raw[i * 3 + 1] = self.fy[i].filter(raw[i * 3 + 1], t_sec, score);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_smooths_jitter() {
        let mut bank = PoseFilterBank::new(1.5, 0.02);
        let mut pts = [0.0f32; NUM_KEYPOINTS * 3];
        pts[0] = 0.5;
        pts[2] = 0.9;
        bank.apply(&mut pts, 0.0);
        pts[0] = 0.52;
        pts[2] = 0.9;
        bank.apply(&mut pts, 16.6);
        assert!(pts[0] > 0.5 && pts[0] < 0.52);
    }

    #[test]
    fn filter_holds_position_on_low_confidence() {
        let mut bank = PoseFilterBank::new(1.5, 0.02);
        let mut pts = [0.0f32; NUM_KEYPOINTS * 3];
        pts[0] = 0.4;
        pts[1] = 0.6;
        pts[2] = 0.95;
        bank.apply(&mut pts, 0.0);

        pts[0] = 0.99;
        pts[1] = 0.01;
        pts[2] = 0.05; // below MIN_CONFIDENCE_UPDATE
        bank.apply(&mut pts, 33.3);
        assert!((pts[0] - 0.4).abs() < 1e-6);
        assert!((pts[1] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn filter_reset_clears_state() {
        let mut bank = PoseFilterBank::new(1.5, 0.02);
        let mut pts = [0.0f32; NUM_KEYPOINTS * 3];
        pts[0] = 0.3;
        pts[2] = 0.9;
        bank.apply(&mut pts, 0.0);
        bank.reset();
        pts[0] = 0.8;
        pts[2] = 0.05; // after reset, should re-initialize cleanly
        bank.apply(&mut pts, 16.6);
        assert!((pts[0] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn filter_tracks_fast_normalized_motion_with_low_lag() {
        let mut bank = PoseFilterBank::new(3.0, 25.0);
        let mut pts = [0.0f32; NUM_KEYPOINTS * 3];
        pts[0] = 0.3;
        pts[2] = 0.9;
        bank.apply(&mut pts, 0.0);

        pts[0] = 0.5;
        pts[2] = 0.9;
        bank.apply(&mut pts, 33.3);
        pts[0] = 0.5;
        pts[2] = 0.9;
        bank.apply(&mut pts, 66.6);
        assert!(
            (0.5 - pts[0]).abs() < 0.04,
            "expected low lag on normalized step, got {}",
            pts[0]
        );
    }
}
