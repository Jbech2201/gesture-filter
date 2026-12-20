//! Aksesori hip-hop yang ditempel ke wajah: topi snapback, kacamata, anting + tindik, kalung hati.
//! Semua bentuk digambar di koordinat lokal wajah (satuan = jarak antar-mata), jadi ikut
//! miring dan membesar/mengecil mengikuti wajah.
use crate::draw::Canvas;
use crate::face::{Face, Pt};

type Rgb = [f32; 3];

struct Frame {
    o: Pt,
    r: Pt,
    u: Pt,
    s: f32,
}

impl Frame {
    fn new(f: &Face) -> Self {
        let (l, r) = (f.kps[0], f.kps[1]);
        let o = [(l[0] + r[0]) / 2.0, (l[1] + r[1]) / 2.0];
        let s = (r[0] - l[0]).hypot(r[1] - l[1]).max(8.0);
        let th = (r[1] - l[1]).atan2(r[0] - l[0]).clamp(-0.8, 0.8);
        Self { o, r: [th.cos(), th.sin()], u: [th.sin(), -th.cos()], s }
    }
    fn at(&self, a: f32, b: f32) -> Pt {
        [self.o[0] + (self.r[0] * a + self.u[0] * b) * self.s, self.o[1] + (self.r[1] * a + self.u[1] * b) * self.s]
    }
}

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

const GOLD_HI: Rgb = [255.0, 236.0, 150.0];
const GOLD: Rgb = [235.0, 178.0, 40.0];
const GOLD_LO: Rgb = [150.0, 96.0, 10.0];

fn gold(shade: f32) -> Rgb {
    // shade 0 = terang, 1 = gelap
    if shade < 0.5 {
        mix(GOLD_HI, GOLD, shade * 2.0)
    } else {
        mix(GOLD, GOLD_LO, shade * 2.0 - 1.0)
    }
}

/// Isi area dengan fungsi jarak-bertanda `f(a,b) -> (sd, warna)` di koordinat lokal wajah.
fn paint<F: Fn(f32, f32) -> (f32, Rgb)>(cv: &mut Canvas, fr: &Frame, c: (f32, f32), ext: (f32, f32), alpha: f32, f: F) {
    let corners = [
        fr.at(c.0 - ext.0, c.1 - ext.1),
        fr.at(c.0 + ext.0, c.1 - ext.1),
        fr.at(c.0 - ext.0, c.1 + ext.1),
        fr.at(c.0 + ext.0, c.1 + ext.1),
    ];
    let x0 = corners.iter().map(|p| p[0]).fold(f32::MAX, f32::min).floor() as i32;
    let x1 = corners.iter().map(|p| p[0]).fold(f32::MIN, f32::max).ceil() as i32;
    let y0 = corners.iter().map(|p| p[1]).fold(f32::MAX, f32::min).floor() as i32;
    let y1 = corners.iter().map(|p| p[1]).fold(f32::MIN, f32::max).ceil() as i32;
    for y in y0.max(0)..=y1.min(cv.h as i32 - 1) {
        for x in x0.max(0)..=x1.min(cv.w as i32 - 1) {
            let d = [x as f32 - fr.o[0], y as f32 - fr.o[1]];
            let a = (d[0] * fr.r[0] + d[1] * fr.r[1]) / fr.s;
            let b = (d[0] * fr.u[0] + d[1] * fr.u[1]) / fr.s;
            let (sd, col) = f(a, b);
            let cov = (0.5 - sd * fr.s).clamp(0.0, 1.0);
            if cov > 0.0 {
                cv.blend(x, y, col, cov * alpha);
            }
        }
    }
}

fn ellipse_sd(a: f32, b: f32, rx: f32, ry: f32) -> f32 {
    (((a / rx).powi(2) + (b / ry).powi(2)).sqrt() - 1.0) * rx.min(ry)
}

fn ring_sd(a: f32, b: f32, r: f32, thick: f32) -> f32 {
    ((a * a + b * b).sqrt() - r).abs() - thick
}

fn sparkle(cv: &mut Canvas, p: Pt, size: f32, t: f32, phase: f32, a: f32) {
    let tw = (0.5 + 0.5 * (t * 7.0 + phase).sin()).powi(2) * a;
    if tw < 0.05 {
        return;
    }
    cv.line_add(p[0] - size, p[1], p[0] + size, p[1], [255.0, 255.0, 235.0], tw);
    cv.line_add(p[0], p[1] - size, p[0], p[1] + size, [255.0, 255.0, 235.0], tw);
    cv.glow(p[0], p[1], size * 0.55, [255.0, 250.0, 220.0], tw);
}

/// `a` = 0..1 seberapa kelihatan (fade/pop-in), `t` = waktu untuk kilau.
pub fn draw_hiphop(cv: &mut Canvas, face: &Face, a: f32, t: f32) {
    if a <= 0.01 {
        return;
    }
    let fr = Frame::new(face);
    let pop = (a * 1.4).min(1.0);

    // ---- Kalung rantai emas + liontin hati ----
    let n = 26;
    let chain = |k: f32, depth: f32, width: f32, top: f32| -> Pt {
        let tt = k * 2.0 - 1.0;
        fr.at(width * tt, top - depth * (1.0 - tt * tt))
    };
    for (depth, width, top, sz) in [(1.9f32, 1.25f32, -2.15f32, 0.085f32), (1.1, 1.0, -2.25, 0.06)] {
        for i in 0..=n {
            let p = chain(i as f32 / n as f32, depth * pop, width, top);
            let shade = 0.5 + 0.5 * (i as f32 * 1.7).sin();
            let r = (sz * fr.s).max(2.0);
            cv.disc(p[0], p[1] + 1.5, r, [60.0, 38.0, 4.0], 0.45 * a);
            cv.disc(p[0], p[1], r, gold(shade), 0.95 * a);
            cv.disc(p[0] - r * 0.3, p[1] - r * 0.3, r * 0.35, GOLD_HI, 0.8 * a);
        }
    }
    let pend = chain(0.5, 1.9 * pop, 1.25, -2.15);
    let hs = 0.42 * fr.s * pop;
    cv.glow(pend[0], pend[1] + hs * 0.5, hs * 2.2, [255.0, 190.0, 60.0], 0.35 * a);
    cv.heart(pend[0], pend[1] + hs * 0.9, hs * 1.12, GOLD_LO, a);
    cv.heart(pend[0], pend[1] + hs * 0.9, hs, GOLD, a);
    cv.heart(pend[0] - hs * 0.05, pend[1] + hs * 0.8, hs * 0.55, [255.0, 70.0, 100.0], 0.9 * a);
    sparkle(cv, [pend[0] - hs * 0.5, pend[1] + hs * 0.4], hs * 0.9, t, 0.0, a);

    // ---- Anting: hoop emas + tindik bertingkat di kedua telinga ----
    for side in [-1.0f32, 1.0] {
        let ear = |b: f32| fr.at(side * 1.22, b);
        // tindik (stud) di tulang rawan atas
        for (i, b) in [0.05f32, -0.22, -0.48].into_iter().enumerate() {
            let p = ear(b);
            let r = (0.075 * fr.s).max(2.0) * pop;
            cv.glow(p[0], p[1], r * 3.0, [200.0, 230.0, 255.0], 0.35 * a);
            cv.disc(p[0], p[1], r, [235.0, 245.0, 255.0], 0.95 * a);
            cv.disc(p[0] - r * 0.3, p[1] - r * 0.3, r * 0.4, [255.0; 3], a);
            sparkle(cv, p, r * 3.2, t, i as f32 * 2.1 + side, a);
        }
        // hoop di cuping
        let c = ear(-0.78);
        let rad = 0.26;
        paint(cv, &fr, (side * 1.22, -0.78 - rad), (rad + 0.1, rad + 0.45), a, |x, y| {
            let (px, py) = (x - side * 1.22, y - (-0.78 - rad));
            let sd = ring_sd(px, py, rad * pop, 0.05);
            (sd, gold(0.5 + 0.5 * (px * 6.0 - py * 4.0).sin().abs() * 0.0 + (0.5 - py) * 0.5))
        });
        let _ = c;
    }

    // ---- Kacamata hitam ----
    for side in [-1.0f32, 1.0] {
        let (cx, cy) = (side * 0.52, -0.1f32);
        paint(cv, &fr, (cx, cy), (0.75, 0.55), a, |x, y| {
            let (px, py) = (x - cx, y - cy);
            // superellipse agak lebar
            let n = ((px / 0.62).abs().powi(4) + (py / 0.42).abs().powi(4)).powf(0.25);
            let sd = (n - 1.0) * 0.36;
            let rim = sd > -0.035;
            let base = mix([14.0, 14.0, 22.0], [55.0, 60.0, 90.0], ((-py + 0.3) * 1.2).clamp(0.0, 1.0));
            let glint = ((px - py * 0.9 + 0.12).abs() < 0.05 && py > -0.2) as i32 as f32 * 0.5;
            let col = if rim { [20.0, 20.0, 20.0] } else { mix(base, [255.0; 3], glint) };
            (sd, col)
        });
    }
    // jembatan + gagang
    let (b0, b1) = (fr.at(-0.1, 0.05), fr.at(0.1, 0.05));
    cv.line_add(b0[0], b0[1], b1[0], b1[1], [10.0; 3], 0.0);
    for side in [-1.0f32, 1.0] {
        let (p, q) = (fr.at(side * 1.0, 0.1), fr.at(side * 1.3, 0.05));
        cv.thick_line_add(p[0], p[1], q[0], q[1], (0.035 * fr.s).max(1.5), [10.0; 3], -0.0);
        cv.disc(p[0], p[1], 2.0, [12.0; 3], 0.9 * a);
    }
    let bridge = fr.at(0.0, 0.08);
    cv.disc(bridge[0], bridge[1], (0.05 * fr.s).max(2.0), [14.0; 3], 0.95 * a);

    // ---- Topi snapback ----
    let drop = (1.0 - pop) * 0.8; // jatuh dari atas saat muncul
    let base_b = 0.9 + drop;
    // mahkota (setengah elips atas)
    paint(cv, &fr, (0.0, base_b + 0.5), (1.5, 1.3), a, |x, y| {
        let (px, py) = (x, y - base_b);
        let sd = ellipse_sd(px, py, 1.3, 1.0).max(-py);
        let panel = ((px * 3.2).sin().abs() < 0.04) as i32 as f32;
        let shade = ((py + 0.2) / 1.2).clamp(0.0, 1.0);
        let mut col = mix([32.0, 32.0, 44.0], [10.0, 10.0, 16.0], 1.0 - shade * 0.8);
        if panel > 0.0 {
            col = mix(col, [90.0, 90.0, 110.0], 0.6);
        }
        // sorot di bagian atas-kiri
        let hl = (-(px + 0.55).powi(2) - (py - 0.85).powi(2) * 2.0).exp();
        (sd, mix(col, [120.0, 125.0, 170.0], hl * 0.6))
    });
    // logo emas di depan
    let lg = fr.at(0.0, base_b + 0.45);
    cv.glow(lg[0], lg[1], 0.3 * fr.s, [255.0, 200.0, 70.0], 0.5 * a);
    cv.heart(lg[0], lg[1], 0.17 * fr.s, GOLD, a);
    // kancing di puncak
    let bt = fr.at(0.0, base_b + 1.0);
    cv.disc(bt[0], bt[1], (0.09 * fr.s).max(2.0), gold(0.4), a);
    // pinggiran + visor datar
    paint(cv, &fr, (0.0, base_b - 0.2), (1.9, 0.6), a, |x, y| {
        let (px, py) = (x, y - (base_b - 0.12));
        let sd = ellipse_sd(px, py, 1.5, 0.4).max(py - 0.18 - 0.1 * (px * px));
        let band = ellipse_sd(px, py + 0.04, 1.5, 0.3);
        let col = if band < 0.0 && py > -0.05 { mix([200.0, 40.0, 60.0], [120.0, 10.0, 30.0], (py * 3.0).clamp(0.0, 1.0)) } else { [18.0, 18.0, 26.0] };
        (sd, col)
    });
    let edge_l = fr.at(-1.6, base_b - 0.12);
    let edge_r = fr.at(1.6, base_b - 0.12);
    cv.line_add(edge_l[0], edge_l[1], edge_r[0], edge_r[1], [200.0, 40.0, 60.0], 0.0);
    sparkle(cv, fr.at(-0.9, base_b + 0.7), 0.22 * fr.s, t, 1.3, a);
}
