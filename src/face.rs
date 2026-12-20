//! Deteksi wajah (YuNet, OpenCV zoo): kotak + 5 titik (mata, hidung, sudut mulut).
use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

const SIZE: usize = 640;
const SCORE_TH: f32 = 0.6;

pub type Pt = [f32; 2];

#[derive(Clone, Debug)]
pub struct Face {
    /// x, y, lebar, tinggi (piksel frame)
    pub bbox: [f32; 4],
    /// mata kiri-layar, mata kanan-layar, hidung, mulut kiri-layar, mulut kanan-layar
    pub kps: [Pt; 5],
    pub score: f32,
}

pub struct FaceDetector {
    sess: Session,
    input: String,
}

impl FaceDetector {
    pub fn new(path: &str) -> Result<Self> {
        let env = crate::hand::shared_env()?;
        let sess = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .with_context(|| format!("gagal memuat model {path}"))?;
        let input = sess.inputs()[0].name().to_string();
        Ok(Self { sess, input })
    }

    pub fn detect(&mut self, frame: &[u32], w: usize, h: usize) -> Result<Vec<Face>> {
        let scale = w.max(h) as f32 / SIZE as f32; // frame px per model px
        let plane = SIZE * SIZE;
        let mut data = vec![0f32; 3 * plane];
        for v in 0..SIZE {
            let y = (v as f32 * scale) as usize;
            if y >= h {
                break;
            }
            for u in 0..SIZE {
                let x = (u as f32 * scale) as usize;
                if x >= w {
                    break;
                }
                let p = frame[y * w + x];
                let i = v * SIZE + u;
                data[i] = (p & 255) as f32; // B
                data[plane + i] = ((p >> 8) & 255) as f32; // G
                data[2 * plane + i] = ((p >> 16) & 255) as f32; // R
            }
        }
        let input = Tensor::from_array(([1, 3, SIZE, SIZE], data))?;
        let out = self.sess.run(ort::inputs![self.input.as_str() => input])?;

        let mut found: Vec<Face> = Vec::new();
        for (k, stride) in [8usize, 16, 32].into_iter().enumerate() {
            let (_, cls) = out[k].try_extract_tensor::<f32>()?;
            let (_, obj) = out[3 + k].try_extract_tensor::<f32>()?;
            let (_, bb) = out[6 + k].try_extract_tensor::<f32>()?;
            let (_, kp) = out[9 + k].try_extract_tensor::<f32>()?;
            let cols = SIZE / stride;
            let s = stride as f32;
            for i in 0..cls.len() {
                let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
                if score < SCORE_TH {
                    continue;
                }
                let (r, c) = ((i / cols) as f32, (i % cols) as f32);
                let b = &bb[i * 4..i * 4 + 4];
                let (cx, cy) = ((c + b[0]) * s, (r + b[1]) * s);
                let (bw, bh) = (b[2].exp() * s, b[3].exp() * s);
                let mut kps = [[0f32; 2]; 5];
                for (n, p) in kps.iter_mut().enumerate() {
                    *p = [((kp[i * 10 + 2 * n] + c) * s) * scale, ((kp[i * 10 + 2 * n + 1] + r) * s) * scale];
                }
                // Urutkan kiri/kanan berdasarkan posisi layar (frame sudah dicerminkan).
                if kps[0][0] > kps[1][0] {
                    kps.swap(0, 1);
                }
                if kps[3][0] > kps[4][0] {
                    kps.swap(3, 4);
                }
                found.push(Face {
                    bbox: [(cx - bw / 2.0) * scale, (cy - bh / 2.0) * scale, bw * scale, bh * scale],
                    kps,
                    score,
                });
            }
        }
        found.sort_by(|a, b| b.score.total_cmp(&a.score));

        let mut keep: Vec<Face> = Vec::new();
        for f in found {
            if keep.iter().all(|k| iou(&k.bbox, &f.bbox) < 0.3) {
                keep.push(f);
            }
            if keep.len() == 2 {
                break;
            }
        }
        Ok(keep)
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let (x0, y0) = (a[0].max(b[0]), a[1].max(b[1]));
    let (x1, y1) = ((a[0] + a[2]).min(b[0] + b[2]), (a[1] + a[3]).min(b[1] + b[3]));
    let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    inter / (a[2] * a[3] + b[2] * b[3] - inter).max(1e-6)
}
