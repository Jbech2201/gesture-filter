//! A two-hand pose, relative to the most recently visible face. No ML retraining needed.
use crate::{face::Face, hand::{Hand, Pt}};
use std::time::{Duration, Instant};

const HOLD: Duration = Duration::from_millis(450);
const RELEASE: Duration = Duration::from_millis(220);
const FACE_TTL: Duration = Duration::from_millis(1600);

fn palm(h: &Hand) -> Pt {
    let mut p = [0.0; 2];
    for i in [0, 5, 9, 13, 17] {
        p[0] += h.lm[i][0] / 5.0;
        p[1] += h.lm[i][1] / 5.0;
    }
    p
}

/// Both hands must cover different halves of the same face, with fingers reaching the
/// eye/cheek region and wrists below the fingers. Coordinates are in frame pixels.
pub fn matches(hands: &[Hand], face: &Face) -> bool {
    if hands.len() != 2 {
        return false;
    }
    let [x, y, w, h] = face.bbox;
    if ![x, y, w, h].iter().all(|v| v.is_finite()) || w < 20.0 || h < 20.0 {
        return false;
    }
    let norm = |p: Pt| [(p[0] - x) / w, (p[1] - y) / h];
    let mut palms = [norm(palm(&hands[0])), norm(palm(&hands[1]))];
    palms.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let [left, right] = palms;
    // Avoid a prayer gesture or duplicated hand detections on the same side.
    if left[0] > 0.48 || right[0] < 0.52
        || right[0] - left[0] < 0.20 || right[0] - left[0] > 1.25
        || (right[1] - left[1]).abs() > 0.48
    {
        return false;
    }
    hands.iter().all(|hand| {
        if hand.score < 0.5 || !hand.lm.iter().flatten().all(|v| v.is_finite()) {
            return false;
        }
        let p = norm(palm(hand));
        let wrist = norm(hand.lm[0]);
        if p[0] < -0.18 || p[0] > 1.18 || p[1] < 0.30 || p[1] > 1.10
            || wrist[1] < 0.45 || wrist[1] > 1.65
        {
            return false;
        }
        // Bent fingers are allowed: at least three fingertips or middle joints must
        // reach the face above the wrist, rather than a strict open-palm classifier.
        let touching = [(6, 8), (10, 12), (14, 16), (18, 20)]
            .iter()
            .filter(|&&(joint, tip)| {
                [joint, tip].iter().any(|&i| {
                    let q = norm(hand.lm[i]);
                    q[0] >= -0.10 && q[0] <= 1.10
                        && q[1] >= -0.08 && q[1] <= 0.78
                        && wrist[1] - q[1] >= 0.23
                })
            })
            .count();
        touching >= 3
    })
}

/// Time-based detection (independent of camera FPS). YuNet may lose the face when
/// both hands cover it, so keep a recent face while the hand geometry still matches.
pub struct ChessPose {
    face: Option<(Face, Instant)>,
    held_since: Option<Instant>,
    last_match: Option<Instant>,
    active: bool,
}

impl ChessPose {
    pub fn new() -> Self {
        Self { face: None, held_since: None, last_match: None, active: false }
    }

    pub fn update(&mut self, hands: &[Hand], fresh: Option<&Face>, now: Instant) -> bool {
        let cached_matches = self.face.as_ref().is_some_and(|(face, time)| {
            now.duration_since(*time) <= FACE_TTL && matches(hands, face)
        });
        // Keep the reliable pre-occlusion box if YuNet produces a shifted box
        // while the hands still fit the previous face.
        if let Some(face) = fresh {
            if !cached_matches || matches(hands, face) {
                self.face = Some((face.clone(), now));
            }
        }
        let matched = self.face.as_ref().is_some_and(|(face, time)| {
            now.duration_since(*time) <= FACE_TTL && matches(hands, face)
        });
        if matched {
            if self.last_match.is_none_or(|t| now.duration_since(t) > RELEASE) {
                self.held_since = Some(now);
            }
            self.last_match = Some(now);
            if self.held_since.is_some_and(|t| now.duration_since(t) >= HOLD) {
                self.active = true;
            }
            if let Some((_, time)) = self.face.as_mut() {
                *time = now;
            }
        } else if self.last_match.is_none_or(|t| now.duration_since(t) > RELEASE) {
            self.active = false;
            self.held_since = None;
            self.last_match = None;
        }
        self.active
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face() -> Face {
        Face { bbox: [100.0, 100.0, 100.0, 120.0], kps: [[0.0; 2]; 5], score: 0.9 }
    }

    fn hand(cx: f32) -> Hand {
        let mut lm = [[cx, 167.0]; 21];
        lm[0] = [cx, 222.0];
        for (i, (base, joint, tip)) in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)].iter().copied().enumerate() {
            let x = cx + (i as f32 - 1.5) * 5.0;
            lm[base] = [x, 167.0];
            lm[joint] = [x, 149.0];
            lm[tip] = [x, 131.0];
        }
        Hand { lm, score: 0.9 }
    }

    #[test]
    fn detects_two_hands_but_not_one_or_hands_on_same_side() {
        let f = face();
        assert!(matches(&[hand(124.0), hand(176.0)], &f));
        assert!(matches(&[hand(176.0), hand(124.0)], &f));
        assert!(!matches(&[hand(124.0)], &f));
        assert!(!matches(&[hand(124.0), hand(140.0)], &f));
        assert!(!matches(&[hand(148.0), hand(152.0)], &f));
        let mut low = hand(176.0);
        for p in &mut low.lm { p[1] += 130.0; }
        assert!(!matches(&[hand(124.0), low], &f));
    }

    #[test]
    fn holds_through_face_occlusion_and_releases_after_hands_drop() {
        let mut detector = ChessPose::new();
        let f = face();
        let hands = [hand(124.0), hand(176.0)];
        let start = Instant::now();
        assert!(!detector.update(&[], Some(&f), start));
        for i in 1..=5 {
            assert!(!detector.update(&hands, None, start + Duration::from_millis(i * 100)));
        }
        assert!(detector.update(&hands, None, start + Duration::from_millis(600)));
        for i in 7..=40 {
            assert!(detector.update(&hands, None, start + Duration::from_millis(i * 100)));
        }
        assert!(detector.update(&[], None, start + Duration::from_millis(4100)));
        assert!(!detector.update(&[], None, start + Duration::from_millis(4300)));
        assert!(!detector.update(&hands, None, start + Duration::from_secs(7)));
    }
}
