use crate::hand::{Hand, Pt};
use crate::pose_model;

/// Jumlah gestur (ukuran semua array per-gestur).
pub const N: usize = 9;

/// Probabilitas tiap kelas dari classifier terlatih (fitur invarian rotasi & skala).
pub fn pose_probs(h: &Hand) -> [f32; pose_model::CLASSES.len()] {
    let lm = &h.lm;
    let (mut cx, mut cy) = (0.0, 0.0);
    for p in lm {
        cx += p[0] / 21.0;
        cy += p[1] / 21.0;
    }
    let s = lm.iter().map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()).sum::<f32>() / 21.0 + 1e-6;
    let mut feat = [0f32; 210];
    let mut k = 0;
    for i in 0..21 {
        for j in (i + 1)..21 {
            feat[k] = dist(lm[i], lm[j]) / s;
            k += 1;
        }
    }
    let mut z = pose_model::B;
    for (c, row) in pose_model::W.iter().enumerate() {
        z[c] += row.iter().zip(&feat).map(|(w, f)| w * f).sum::<f32>();
    }
    let m = z.iter().cloned().fold(f32::MIN, f32::max);
    let mut e = z.map(|v| (v - m).exp());
    let sum: f32 = e.iter().sum();
    for v in e.iter_mut() {
        *v /= sum;
    }
    e
}

/// Kelas classifier yang menang (selain "none") bila yakin; `None` bila ragu / netral.
fn learned_pose(h: &Hand) -> Option<Gesture> {
    let p = pose_probs(h);
    let (best, &prob) = p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    if prob < 0.6 {
        return None;
    }
    match pose_model::CLASSES[best] {
        // NONAKTIF sementara (saranghae): "fingerheart" => Some(Gesture::FingerHeart),
        "kpop" => Some(Gesture::Lngshot),
        "peace" => Some(Gesture::Peace),
        // NONAKTIF sementara (unggul): "unggul" => Some(Gesture::Unggul),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Gesture {
    FingerHeart,
    MiddleFinger,
    ThumbsUp,
    ThumbsDown,
    Metal,
    Peace,
    Lngshot,
    Unggul,
    ChessDespair,
}

impl Gesture {
    pub const ALL: [Gesture; N] = [
        Gesture::FingerHeart,
        Gesture::MiddleFinger,
        Gesture::ThumbsUp,
        Gesture::ThumbsDown,
        Gesture::Metal,
        Gesture::Peace,
        Gesture::Lngshot,
        Gesture::Unggul,
        Gesture::ChessDespair,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Gesture::FingerHeart => "SARANGHAE <3",
            Gesture::MiddleFinger => "PANAS BRO!!",
            Gesture::ThumbsUp => "MANTAP JIWA!",
            Gesture::ThumbsDown => "BOOOO!",
            Gesture::Metal => "ROCK N ROLL!",
            Gesture::Peace => "PEACE YO",
            Gesture::Lngshot => "YOO SHOTTIES!",
            Gesture::Unggul => "UNGGUL!",
            Gesture::ChessDespair => "I HATE CHESS",
        }
    }

    pub fn index(self) -> usize {
        Gesture::ALL.iter().position(|g| *g == self).unwrap()
    }
}

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}
fn dist(a: Pt, b: Pt) -> f32 {
    let d = sub(a, b);
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}
fn cos_angle(a: Pt, b: Pt) -> f32 {
    let n = (a[0].hypot(a[1]) * b[0].hypot(b[1])).max(1e-6);
    (a[0] * b[0] + a[1] * b[1]) / n
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Fingers {
    pub thumb: bool,
    pub index: bool,
    pub middle: bool,
    pub ring: bool,
    pub pinky: bool,
}

pub fn fingers(h: &Hand) -> Fingers {
    let lm = &h.lm;
    let wrist = lm[0];
    let palm = dist(lm[0], lm[9]).max(1.0);

    let finger = |mcp: usize, pip: usize, tip: usize| {
        let far = dist(lm[tip], wrist) > dist(lm[pip], wrist) * 1.12;
        let straight = cos_angle(sub(lm[pip], lm[mcp]), sub(lm[tip], lm[pip])) > 0.5;
        far && straight && dist(lm[tip], lm[mcp]) > 0.45 * palm
    };

    let thumb_straight = cos_angle(sub(lm[3], lm[2]), sub(lm[4], lm[3])) > 0.6;
    let thumb_out = dist(lm[4], lm[5]) > 0.55 * palm && dist(lm[4], lm[9]) > 0.7 * palm;

    Fingers {
        thumb: thumb_straight && thumb_out,
        index: finger(5, 6, 8),
        middle: finger(9, 10, 12),
        ring: finger(13, 14, 16),
        pinky: finger(17, 18, 20),
    }
}

pub fn classify(h: &Hand) -> Option<Gesture> {
    let lm = &h.lm;
    let f = fingers(h);

    // Pose yang sulit buat aturan jari (bersilang / jari dempet) dikenali classifier terlatih.
    if let Some(g) = learned_pose(h) {
        return Some(g);
    }

    if f.middle && !f.index && !f.ring && !f.pinky {
        return Some(Gesture::MiddleFinger);
    }
    if f.index && f.pinky && !f.middle && !f.ring {
        return Some(Gesture::Metal);
    }

    let others_folded = !f.middle && !f.ring && !f.pinky;

    if f.thumb && !f.index && others_folded {
        let d = sub(lm[4], lm[2]);
        let n = d[0].hypot(d[1]).max(1e-6);
        // NONAKTIF sementara (mantap jiwa / thumbs up):
        // if d[1] / n < -0.6 && lm[4][1] < lm[6][1] {
        //     return Some(Gesture::ThumbsUp);
        // }
        if d[1] / n > 0.6 && lm[4][1] > lm[6][1] {
            return Some(Gesture::ThumbsDown);
        }
    }
    None
}

/// Requires a gesture to be held for a few frames before it fires, and keeps it alive briefly
/// after it drops so jittery landmarks don't flicker the effect.
pub struct Debouncer {
    hold: [u32; N],
    grace: [u32; N],
}

impl Debouncer {
    pub fn new() -> Self {
        Self { hold: [0; N], grace: [0; N] }
    }

    pub fn update(&mut self, seen: &[Gesture]) -> [bool; N] {
        let mut active = [false; N];
        for g in Gesture::ALL {
            let i = g.index();
            if seen.contains(&g) {
                self.hold[i] += 1;
                if self.hold[i] >= 3 {
                    self.grace[i] = 6;
                }
            } else {
                self.hold[i] = 0;
                self.grace[i] = self.grace[i].saturating_sub(1);
            }
            active[i] = self.grace[i] > 0;
        }
        active
    }
}
