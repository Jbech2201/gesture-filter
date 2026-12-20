use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use std::f32::consts::PI;

const PALM_SIZE: usize = 192;
const LMK_SIZE: usize = 224;
const PALM_SCORE_TH: f32 = 0.55;
const HAND_SCORE_TH: f32 = 0.5;
const MAX_HANDS: usize = 2;

pub type Pt = [f32; 2];

static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();

/// ort hanya mengizinkan satu environment per proses; semua model berbagi yang ini.
pub fn shared_env() -> Result<ort::environment::Environment> {
    if let Some(e) = ENV.get() {
        return Ok(e.clone());
    }
    let e = ort::environment::init().with_name("gesture-filter").build()?;
    let _ = ENV.set(e.clone());
    Ok(e)
}

#[derive(Clone, Debug)]
pub struct Hand {
    /// 21 MediaPipe landmarks in frame pixel coordinates.
    pub lm: [Pt; 21],
    pub score: f32,
}

struct Roi {
    cx: f32,
    cy: f32,
    side: f32,
    rot: f32,
}

impl Roi {
    /// Maps a point in crop space (0..LMK_SIZE) back to frame pixels.
    fn to_frame(&self, u: f32, v: f32) -> Pt {
        let lx = (u / LMK_SIZE as f32 - 0.5) * self.side;
        let ly = (v / LMK_SIZE as f32 - 0.5) * self.side;
        let (s, c) = self.rot.sin_cos();
        [self.cx + c * lx - s * ly, self.cy + s * lx + c * ly]
    }
}

pub struct HandTracker {
    palm: Session,
    lmk: Session,
    palm_input: String,
    lmk_input: String,
}

fn load(env: &ort::environment::Environment, path: &str) -> Result<Session> {
    let s = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(4)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(path)
        .with_context(|| format!("gagal memuat model {path}"))?;
    Ok(s)
}

#[inline]
fn sample(frame: &[u32], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return [0.0; 3];
    }
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let px = |xx: usize, yy: usize| {
        let p = frame[yy * w + xx];
        [((p >> 16) & 255) as f32, ((p >> 8) & 255) as f32, (p & 255) as f32]
    };
    let (a, b, c, d) = (px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1));
    let mut o = [0.0; 3];
    for i in 0..3 {
        let top = a[i] + (b[i] - a[i]) * fx;
        let bot = c[i] + (d[i] - c[i]) * fx;
        o[i] = (top + (bot - top) * fy) / 255.0;
    }
    o
}

impl HandTracker {
    pub fn new(palm_path: &str, lmk_path: &str) -> Result<Self> {
        let env = shared_env()?;
        let palm = load(&env, palm_path)?;
        let lmk = load(&env, lmk_path)?;
        let palm_input = palm.inputs()[0].name().to_string();
        let lmk_input = lmk.inputs()[0].name().to_string();
        Ok(Self { palm, lmk, palm_input, lmk_input })
    }

    pub fn detect(&mut self, frame: &[u32], w: usize, h: usize) -> Result<Vec<Hand>> {
        let rois = self.detect_palms(frame, w, h)?;
        if rois.is_empty() {
            return Ok(Vec::new());
        }

        let n = rois.len();
        let plane = LMK_SIZE * LMK_SIZE;
        let mut data = vec![0f32; n * 3 * plane];
        for (k, roi) in rois.iter().enumerate() {
            let base = k * 3 * plane;
            for v in 0..LMK_SIZE {
                for u in 0..LMK_SIZE {
                    let [x, y] = roi.to_frame(u as f32 + 0.5, v as f32 + 0.5);
                    let c = sample(frame, w, h, x, y);
                    let i = v * LMK_SIZE + u;
                    data[base + i] = c[0];
                    data[base + plane + i] = c[1];
                    data[base + 2 * plane + i] = c[2];
                }
            }
        }

        let input = Tensor::from_array(([n, 3, LMK_SIZE, LMK_SIZE], data))?;
        let outputs = self.lmk.run(ort::inputs![self.lmk_input.as_str() => input])?;
        let (_, xyz) = outputs[0].try_extract_tensor::<f32>()?;
        let (_, scores) = outputs[1].try_extract_tensor::<f32>()?;

        let mut hands = Vec::new();
        for (k, roi) in rois.iter().enumerate() {
            let score = scores[k];
            if score < HAND_SCORE_TH {
                continue;
            }
            let mut lm = [[0f32; 2]; 21];
            for (j, p) in lm.iter_mut().enumerate() {
                let o = k * 63 + j * 3;
                *p = roi.to_frame(xyz[o], xyz[o + 1]);
            }
            hands.push(Hand { lm, score });
        }
        Ok(hands)
    }

    fn detect_palms(&mut self, frame: &[u32], w: usize, h: usize) -> Result<Vec<Roi>> {
        let s = w.max(h) as f32;
        let pad_x = (s - w as f32) / 2.0;
        let pad_y = (s - h as f32) / 2.0;
        let scale = s / PALM_SIZE as f32;

        let plane = PALM_SIZE * PALM_SIZE;
        let mut data = vec![0f32; 3 * plane];
        for v in 0..PALM_SIZE {
            for u in 0..PALM_SIZE {
                let x = (u as f32 + 0.5) * scale - pad_x;
                let y = (v as f32 + 0.5) * scale - pad_y;
                let c = sample(frame, w, h, x, y);
                let i = v * PALM_SIZE + u;
                data[i] = c[0];
                data[plane + i] = c[1];
                data[2 * plane + i] = c[2];
            }
        }

        let input = Tensor::from_array(([1, 3, PALM_SIZE, PALM_SIZE], data))?;
        let outputs = self.palm.run(ort::inputs![self.palm_input.as_str() => input])?;
        let (shape, boxes) = outputs[0].try_extract_tensor::<f32>()?;
        let cols = *shape.last().unwrap_or(&8) as usize;
        if cols < 8 {
            return Ok(Vec::new());
        }

        let mut found: Vec<(f32, Roi)> = Vec::new();
        for b in boxes.chunks_exact(cols) {
            let (score, bx, by, bs) = (b[0], b[1], b[2], b[3]);
            if score < PALM_SCORE_TH || bs <= 0.0 {
                continue;
            }
            let (dx, dy) = (b[6] - b[4], b[7] - b[5]);
            let mut rot = 0.5 * PI - (-dy).atan2(dx);
            rot -= 2.0 * PI * ((rot + PI) / (2.0 * PI)).floor();

            let bx = bx * s - pad_x;
            let by = by * s - pad_y;
            let bs = bs * s;
            let cx = bx + 0.5 * bs * rot.sin();
            let cy = by - 0.5 * bs * rot.cos();
            found.push((score, Roi { cx, cy, side: 2.9 * bs, rot }));
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut rois: Vec<Roi> = Vec::new();
        for (_, r) in found {
            let dup = rois
                .iter()
                .any(|o| ((o.cx - r.cx).powi(2) + (o.cy - r.cy).powi(2)).sqrt() < 0.3 * o.side);
            if !dup {
                rois.push(r);
            }
            if rois.len() == MAX_HANDS {
                break;
            }
        }
        Ok(rois)
    }
}
