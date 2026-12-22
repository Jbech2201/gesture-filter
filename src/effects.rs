use crate::draw::{hsv, Canvas, Rgb};
use crate::accessories;
use crate::face::Face;
use crate::gesture::{Gesture, N};
use crate::hand::{Hand, Pt};
use std::f32::consts::TAU;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Heart,
    Fire,
    Smoke,
    Rocket,
    Spark,
    Star,
    Rain,
}

#[derive(Clone)]
struct Particle {
    kind: Kind,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    life: f32,
    max: f32,
    size: f32,
    color: Rgb,
    gravity: f32,
    drag: f32,
    phase: f32,
}

impl Particle {
    fn new(kind: Kind, x: f32, y: f32, vx: f32, vy: f32, life: f32, size: f32, color: Rgb) -> Self {
        Self { kind, x, y, vx, vy, life, max: life, size, color, gravity: 0.0, drag: 0.0, phase: rnd(0.0, TAU) }
    }
    fn frac(&self) -> f32 {
        (self.life / self.max).clamp(0.0, 1.0)
    }
}

fn rnd(a: f32, b: f32) -> f32 {
    a + fastrand::f32() * (b - a)
}

fn count(rate: f32, dt: f32) -> usize {
    let n = rate * dt;
    n.floor() as usize + (fastrand::f32() < n.fract()) as usize
}

struct Bolt {
    pts: Vec<Pt>,
    life: f32,
}

pub struct Effects {
    ps: Vec<Particle>,
    t: f32,
    /// Smoothed 0..1 intensity per gesture, drives screen-wide looks.
    level: [f32; N],
    was_active: [bool; N],
    banner: [f32; N],
    face: Option<Face>,
    face_age: f32,
    rocket_cd: f32,
    flash: f32,
    bolts: Vec<Bolt>,
}

const HEART_COLORS: [Rgb; 5] = [
    [255.0, 40.0, 90.0],
    [255.0, 90.0, 160.0],
    [230.0, 20.0, 60.0],
    [255.0, 140.0, 190.0],
    [200.0, 60.0, 220.0],
];

impl Effects {
    pub fn new() -> Self {
        Self {
            ps: Vec::with_capacity(4096),
            t: 0.0,
            level: [0.0; N],
            was_active: [false; N],
            banner: [0.0; N],
            face: None,
            face_age: 9.0,
            rocket_cd: 0.0,
            flash: 0.0,
            bolts: Vec::new(),
        }
    }

    /// `anchors[i]` holds the hands currently making gesture i (empty when it's forced by key).
    pub fn update(&mut self, dt: f32, active: [bool; N], hands: &[Vec<Hand>; N], w: f32, h: f32) {
        self.t += dt;
        self.face_age += dt;
        let chess = Gesture::ChessDespair.index();
        // Prevent particles, banners and accessories from the previous effect
        // leaking into the monochrome chess shot.
        if active[chess] && !self.was_active[chess] {
            self.ps.clear();
            self.bolts.clear();
            self.flash = 0.0;
            self.banner = [0.0; N];
            self.level = [0.0; N];
            self.was_active = [false; N];
            self.rocket_cd = 0.0;
        }
        let center = [w / 2.0, h / 2.0];

        for g in Gesture::ALL {
            let i = g.index();
            let target = if active[i] { 1.0 } else { 0.0 };
            let speed = if g == Gesture::ChessDespair { 12.0 } else if active[i] { 4.0 } else { 1.5 };
            self.level[i] += (target - self.level[i]) * (speed * dt).min(1.0);

            let rising = active[i] && !self.was_active[i];
            self.was_active[i] = active[i];
            if rising {
                self.banner[i] = 2.0;
            }
            self.banner[i] = (self.banner[i] - dt).max(0.0);
            if !active[i] {
                continue;
            }

            let hs = &hands[i];
            match g {
                Gesture::FingerHeart => {
                    let anchors: Vec<Pt> = if hs.is_empty() {
                        vec![center]
                    } else {
                        hs.iter().map(|h| mid(h.lm[4], h.lm[8])).collect()
                    };
                    for a in &anchors {
                        if rising {
                            for _ in 0..30 {
                                let ang = rnd(0.0, TAU);
                                let sp = rnd(120.0, 320.0);
                                self.heart(a[0], a[1], ang.cos() * sp, ang.sin() * sp - 60.0, rnd(10.0, 22.0));
                            }
                        }
                        for _ in 0..count(14.0, dt) {
                            self.heart(a[0] + rnd(-10.0, 10.0), a[1], rnd(-40.0, 40.0), rnd(-160.0, -70.0), rnd(12.0, 30.0));
                        }
                    }
                    for _ in 0..count(6.0, dt) {
                        self.heart(rnd(0.0, w), h + 30.0, rnd(-20.0, 20.0), rnd(-140.0, -60.0), rnd(15.0, 40.0));
                    }
                }
                Gesture::MiddleFinger => {
                    for hand in hs {
                        let (base, tip) = (hand.lm[9], hand.lm[12]);
                        for _ in 0..count(260.0, dt) {
                            let t = rnd(0.3, 1.1);
                            let x = base[0] + (tip[0] - base[0]) * t + rnd(-8.0, 8.0);
                            let y = base[1] + (tip[1] - base[1]) * t + rnd(-8.0, 8.0);
                            self.fire(x, y, rnd(9.0, 18.0), rnd(0.4, 0.8));
                        }
                    }
                    for _ in 0..count(320.0 * self.level[i], dt) {
                        self.fire(rnd(-20.0, w + 20.0), h + rnd(0.0, 20.0), rnd(18.0, 38.0), rnd(0.6, 1.3));
                    }
                    for _ in 0..count(25.0 * self.level[i], dt) {
                        let mut p = Particle::new(Kind::Smoke, rnd(0.0, w), h - rnd(40.0, 110.0), rnd(-15.0, 15.0), rnd(-90.0, -50.0), rnd(1.2, 2.0), rnd(20.0, 40.0), [40.0, 35.0, 30.0]);
                        p.drag = 0.3;
                        self.ps.push(p);
                    }
                }
                Gesture::ThumbsUp => {
                    if rising {
                        let a = hs.first().map(|h| h.lm[4]).unwrap_or(center);
                        self.explode(a[0], a[1], 70, rnd(0.0, 1.0));
                    }
                    self.rocket_cd -= dt;
                    if self.rocket_cd <= 0.0 {
                        self.rocket_cd = rnd(0.18, 0.4);
                        let mut p = Particle::new(Kind::Rocket, rnd(w * 0.1, w * 0.9), h + 5.0, rnd(-40.0, 40.0), rnd(-620.0, -470.0), 3.0, 3.0, [255.0, 220.0, 160.0]);
                        p.gravity = 380.0;
                        p.phase = rnd(0.0, 1.0);
                        self.ps.push(p);
                    }
                    for hand in hs {
                        let a = hand.lm[4];
                        for _ in 0..count(40.0, dt) {
                            let ang = rnd(0.0, TAU);
                            let sp = rnd(30.0, 120.0);
                            let mut p = Particle::new(Kind::Spark, a[0], a[1], ang.cos() * sp, ang.sin() * sp - 40.0, rnd(0.4, 0.8), 3.0, [255.0, 220.0, 90.0]);
                            p.gravity = 90.0;
                            self.ps.push(p);
                        }
                    }
                }
                Gesture::ThumbsDown => {
                    for _ in 0..count(900.0 * self.level[i], dt) {
                        let mut p = Particle::new(Kind::Rain, rnd(-50.0, w + 50.0), rnd(-40.0, 0.0), -90.0, rnd(850.0, 1100.0), 1.0, 1.0, [170.0, 190.0, 230.0]);
                        p.max = 1.0;
                        self.ps.push(p);
                    }
                    if fastrand::f32() < 0.9 * dt && self.level[i] > 0.5 {
                        self.lightning(w, h);
                    }
                    for hand in hs {
                        let a = hand.lm[4];
                        for _ in 0..count(20.0, dt) {
                            let mut p = Particle::new(Kind::Smoke, a[0] + rnd(-10.0, 10.0), a[1], rnd(-20.0, 20.0), rnd(30.0, 80.0), rnd(0.8, 1.4), rnd(10.0, 20.0), [30.0, 30.0, 45.0]);
                            p.drag = 0.5;
                            self.ps.push(p);
                        }
                    }
                }
                Gesture::Metal => {
                    for hand in hs {
                        for tip in [hand.lm[8], hand.lm[20]] {
                            for _ in 0..count(60.0, dt) {
                                let ang = rnd(0.0, TAU);
                                let sp = rnd(60.0, 220.0);
                                let mut p = Particle::new(Kind::Spark, tip[0], tip[1], ang.cos() * sp, ang.sin() * sp, rnd(0.3, 0.7), 3.0, hsv(self.t * 0.8 + rnd(0.0, 0.3), 0.8, 1.0));
                                p.drag = 1.5;
                                self.ps.push(p);
                            }
                        }
                    }
                }
                Gesture::Peace => {
                    let anchors: Vec<Pt> = if hs.is_empty() {
                        vec![center]
                    } else {
                        hs.iter().map(|h| mid(h.lm[8], h.lm[12])).collect()
                    };
                    for a in anchors {
                        for _ in 0..count(60.0, dt) {
                            let ang = rnd(0.0, TAU);
                            let r = rnd(10.0, 140.0);
                            let col = if fastrand::bool() { [255.0, 230.0, 120.0] } else { [140.0, 230.0, 255.0] };
                            let p = Particle::new(Kind::Star, a[0] + ang.cos() * r, a[1] + ang.sin() * r, 0.0, rnd(-30.0, -5.0), rnd(0.5, 1.1), rnd(8.0, 20.0), col);
                            self.ps.push(p);
                        }
                    }
                }
                Gesture::Lngshot => {
                    let anchors: Vec<Pt> = if hs.is_empty() {
                        vec![center]
                    } else {
                        hs.iter().map(|h| mid(h.lm[8], h.lm[12])).collect()
                    };
                    for a in anchors {
                        let n = if rising { 50 } else { count(45.0, dt) };
                        for _ in 0..n {
                            let col = if fastrand::f32() < 0.7 { [255.0, 205.0, 70.0] } else { [190.0, 110.0, 255.0] };
                            let mut p = Particle::new(Kind::Spark, a[0], a[1], rnd(-260.0, 260.0), rnd(-340.0, -60.0), rnd(0.5, 1.1), rnd(2.0, 4.0), col);
                            p.gravity = 520.0;
                            self.ps.push(p);
                        }
                    }
                    for _ in 0..count(12.0, dt) {
                        let col = if fastrand::bool() { [255.0, 215.0, 90.0] } else { [200.0, 130.0, 255.0] };
                        let p = Particle::new(Kind::Star, rnd(0.0, w), -10.0, rnd(-20.0, 20.0), rnd(110.0, 210.0), rnd(2.2, 3.4), rnd(9.0, 18.0), col);
                        self.ps.push(p);
                    }
                }
                Gesture::ChessDespair => {
                    // Screen-wide film effect; no hand-attached particles.
                }
                Gesture::Unggul => {
                    let anchors: Vec<Pt> = if hs.is_empty() {
                        vec![center]
                    } else {
                        hs.iter().map(|h| mid(h.lm[0], h.lm[9])).collect()
                    };
                    for a in anchors {
                        for _ in 0..count(70.0, dt) {
                            let ang = rnd(0.0, TAU);
                            let r = rnd(10.0, 150.0);
                            let col = if fastrand::bool() { [255.0, 225.0, 110.0] } else { [255.0, 255.0, 220.0] };
                            let p = Particle::new(Kind::Star, a[0] + ang.cos() * r, a[1] + ang.sin() * r, rnd(-15.0, 15.0), rnd(-140.0, -50.0), rnd(0.7, 1.5), rnd(8.0, 22.0), col);
                            self.ps.push(p);
                        }
                    }
                }
            }
        }

        let mut spawned = Vec::new();
        for p in self.ps.iter_mut() {
            p.life -= dt;
            p.vy += p.gravity * dt;
            let d = (1.0 - p.drag * dt).max(0.0);
            p.vx *= d;
            p.vy *= d;
            if p.kind == Kind::Heart {
                p.x += (self.t * 3.0 + p.phase).sin() * 25.0 * dt;
            }
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            if p.kind == Kind::Rocket && (p.vy > -60.0 || p.y < h * 0.12) {
                p.life = 0.0;
                spawned.push((p.x, p.y, p.phase));
            }
            if p.kind == Kind::Rain && p.y > h + 20.0 {
                p.life = 0.0;
            }
        }
        self.ps.retain(|p| p.life > 0.0);
        for (x, y, hue) in spawned {
            self.explode(x, y, 90, hue);
            self.flash = self.flash.max(0.12);
        }
        if self.ps.len() > 6000 {
            let extra = self.ps.len() - 6000;
            self.ps.drain(0..extra);
        }

        self.flash = (self.flash - dt * 3.0).max(0.0);
        for b in self.bolts.iter_mut() {
            b.life -= dt;
        }
        self.bolts.retain(|b| b.life > 0.0);
    }

    /// Wajah terbaru (dihaluskan supaya aksesori tidak bergetar). `None` = tidak terlihat frame ini.
    pub fn set_face(&mut self, f: Option<Face>) {
        match (f, self.face.as_mut()) {
            (Some(n), Some(o)) if self.face_age < 0.6 => {
                let k = 0.55;
                for i in 0..4 {
                    o.bbox[i] += (n.bbox[i] - o.bbox[i]) * k;
                }
                for i in 0..5 {
                    for j in 0..2 {
                        o.kps[i][j] += (n.kps[i][j] - o.kps[i][j]) * k;
                    }
                }
                self.face_age = 0.0;
            }
            (Some(n), _) => {
                self.face = Some(n);
                self.face_age = 0.0;
            }
            (None, _) => {}
        }
    }

    fn heart(&mut self, x: f32, y: f32, vx: f32, vy: f32, size: f32) {
        let c = HEART_COLORS[fastrand::usize(..HEART_COLORS.len())];
        let mut p = Particle::new(Kind::Heart, x, y, vx, vy, rnd(1.6, 2.6), size, c);
        p.drag = 1.2;
        p.gravity = -30.0;
        self.ps.push(p);
    }

    fn fire(&mut self, x: f32, y: f32, size: f32, life: f32) {
        let mut p = Particle::new(Kind::Fire, x, y, rnd(-30.0, 30.0), rnd(-220.0, -90.0), life, size, [0.0; 3]);
        p.gravity = -120.0;
        p.drag = 0.8;
        self.ps.push(p);
    }

    fn explode(&mut self, x: f32, y: f32, n: usize, hue: f32) {
        let two_tone = fastrand::bool();
        for k in 0..n {
            let ang = rnd(0.0, TAU);
            let sp = rnd(80.0, 300.0) * (0.85 + 0.15 * (ang * 5.0).sin());
            let hh = if two_tone && k % 2 == 0 { hue + 0.5 } else { hue + rnd(-0.04, 0.04) };
            let mut p = Particle::new(Kind::Spark, x, y, ang.cos() * sp, ang.sin() * sp, rnd(0.9, 1.7), 3.5, hsv(hh, 0.75, 1.0));
            p.gravity = 140.0;
            p.drag = 1.1;
            self.ps.push(p);
        }
    }

    fn lightning(&mut self, w: f32, h: f32) {
        let mut x = rnd(w * 0.15, w * 0.85);
        let mut y = 0.0;
        let mut pts = vec![[x, y]];
        while y < h * rnd(0.5, 0.9) {
            x += rnd(-35.0, 35.0);
            y += rnd(20.0, 45.0);
            pts.push([x, y]);
        }
        self.bolts.push(Bolt { pts, life: 0.25 });
        self.flash = 0.7;
    }

    pub fn render(&self, cv: &mut Canvas) {
        let (w, h) = (cv.w as f32, cv.h as f32);
        let [love, fire, _, storm, disco, _, lng, ung, chess] = self.level;

        if chess > 0.025 {
            cv.film_noir(chess, (self.t * 24.0) as u64);
            let size = ((cv.h as i32) / 65).clamp(1, 8);
            cv.text_centered((h * 0.80) as i32, size, Gesture::ChessDespair.label(), [245.0; 3], (chess * 1.7).min(1.0));
            return;
        }

        if storm > 0.01 {
            let k = storm * 0.55;
            cv.grade([1.0 - k, 1.0 - k, 1.0 - k * 0.6], [0.0, 0.0, 10.0 * storm], storm * 0.8);
        }
        if fire > 0.01 {
            cv.grade([1.0 + 0.15 * fire, 1.0 - 0.05 * fire, 1.0 - 0.25 * fire], [25.0 * fire, 5.0 * fire, 0.0], 0.0);
        }
        if love > 0.01 {
            cv.grade([1.0, 1.0 - 0.06 * love, 1.0], [18.0 * love, 0.0, 12.0 * love], 0.0);
            cv.vignette([255.0, 60.0, 140.0], 1.1 * love);
        }
        if disco > 0.01 {
            self.render_disco(cv, disco);
        }
        if lng > 0.01 {
            cv.grade([1.0, 1.0 - 0.05 * lng, 1.0 + 0.04 * lng], [8.0 * lng, 0.0, 16.0 * lng], 0.12 * lng);
            cv.vignette([150.0, 70.0, 255.0], 0.9 * lng);
        }
        if ung > 0.01 {
            cv.grade([1.0 + 0.08 * ung, 1.0 + 0.03 * ung, 1.0 - 0.12 * ung], [22.0 * ung, 14.0 * ung, 0.0], 0.0);
            cv.vignette([255.0, 200.0, 60.0], 1.0 * ung);
        }

        for p in &self.ps {
            let f = p.frac();
            match p.kind {
                Kind::Heart => {
                    let pop = ((1.0 - f) * 8.0).min(1.0);
                    let pulse = 1.0 + 0.08 * (self.t * 10.0 + p.phase).sin();
                    cv.glow(p.x, p.y, p.size * 1.8 * pop, p.color, 0.25 * f);
                    cv.heart(p.x, p.y, p.size * pop * pulse, p.color, (f * 2.0).min(1.0));
                }
                Kind::Fire => {
                    let col = fire_color(f);
                    let r = p.size * (0.4 + 0.6 * f);
                    cv.glow(p.x, p.y, r, col, 0.55);
                }
                Kind::Smoke => {
                    let r = p.size * (2.2 - 1.0 * f);
                    cv.puff(p.x, p.y, r, p.color, 0.35 * f);
                }
                Kind::Rocket => {
                    cv.glow(p.x, p.y, 6.0, p.color, 1.0);
                    cv.line_add(p.x, p.y, p.x - p.vx * 0.05, p.y - p.vy * 0.05, [255.0, 160.0, 60.0], 0.8);
                }
                Kind::Spark => {
                    let k = f.powf(0.7);
                    cv.line_add(p.x - p.vx * 0.04, p.y - p.vy * 0.04, p.x, p.y, p.color, 0.9 * k);
                    cv.glow(p.x, p.y, p.size * 1.6, p.color, 0.8 * k);
                    if f < 0.3 && fastrand::f32() < 0.5 {
                        cv.glow(p.x, p.y, 2.0, [255.0; 3], 1.0);
                    }
                }
                Kind::Star => {
                    let tw = (1.0 - (2.0 * f - 1.0).abs()) * (0.7 + 0.3 * (self.t * 20.0 + p.phase).sin());
                    let s = p.size * tw;
                    cv.line_add(p.x - s, p.y, p.x + s, p.y, p.color, 1.0);
                    cv.line_add(p.x, p.y - s, p.x, p.y + s, p.color, 1.0);
                    cv.glow(p.x, p.y, s * 0.6, p.color, 0.9);
                }
                Kind::Rain => {
                    cv.line_add(p.x, p.y, p.x - p.vx * 0.02, p.y - p.vy * 0.02, p.color, 0.35);
                }
            }
        }

        if let Some(face) = &self.face {
            let seen = (1.0 - (self.face_age - 0.4) / 0.4).clamp(0.0, 1.0);
            accessories::draw_hiphop(cv, face, lng * seen, self.t);
        }

        for b in &self.bolts {
            let k = (b.life / 0.25).min(1.0);
            for s in b.pts.windows(2) {
                cv.thick_line_add(s[0][0], s[0][1], s[1][0], s[1][1], 7.0, [140.0, 160.0, 255.0], 0.5 * k);
                cv.line_add(s[0][0], s[0][1], s[1][0], s[1][1], [255.0; 3], 1.5 * k);
            }
        }

        if self.flash > 0.0 {
            let a = self.flash * 90.0;
            cv.grade([1.0; 3], [a, a, a * 1.1], 0.0);
        }

        let banner_colors: [Rgb; N] = [
            [255.0, 120.0, 180.0],
            [255.0, 150.0, 40.0],
            [120.0, 255.0, 140.0],
            [160.0, 170.0, 255.0],
            hsv(self.t * 1.5, 0.7, 1.0),
            [140.0, 230.0, 255.0],
            [200.0, 130.0, 255.0],
            [255.0, 215.0, 90.0],
            [245.0; 3],
        ];
        let mut row = 0;
        for g in Gesture::ALL {
            if g == Gesture::ChessDespair { continue; }
            let i = g.index();
            let b = self.banner[i];
            if b > 0.0 {
                let a = (b / 0.4).min(1.0);
                let pop = if b > 1.7 { 6 } else { 5 };
                let y = (h * 0.08) as i32 + row * 56;
                cv.text_centered(y, pop, g.label(), banner_colors[i], a);
                row += 1;
            }
        }
        let _ = w;
    }

    fn render_disco(&self, cv: &mut Canvas, k: f32) {
        let (w, h) = (cv.w as f32, cv.h as f32);
        let beat = (self.t * 2.13).fract();
        let pulse = (1.0 - beat).powi(3);
        let tint = hsv((self.t * 2.13).floor() * 0.17, 0.9, 1.0);
        cv.grade(
            [1.0 - 0.35 * k, 1.0 - 0.35 * k, 1.0 - 0.35 * k],
            [tint[0] * 0.18 * pulse * k, tint[1] * 0.18 * pulse * k, tint[2] * 0.18 * pulse * k],
            0.3 * k,
        );

        let (bx, by) = (w / 2.0, h * 0.06);
        const BEAMS: usize = 8;
        let half = 0.07;
        let beams: Vec<(f32, Rgb)> = (0..BEAMS)
            .map(|j| {
                let base = j as f32 / BEAMS as f32;
                let ang = std::f32::consts::FRAC_PI_2 + (self.t * 0.9 + base * TAU).sin() * 1.1;
                (ang, hsv(base + self.t * 0.2, 0.85, 1.0))
            })
            .collect();
        for y in 0..cv.h {
            let dy = y as f32 - by;
            if dy <= 0.0 {
                continue;
            }
            for x in 0..cv.w {
                let dx = x as f32 - bx;
                let a = dy.atan2(dx);
                for (ang, col) in &beams {
                    let d = (a - ang).abs();
                    if d < half {
                        let f = (1.0 - d / half) * 0.35 * k;
                        cv.add(x as i32, y as i32, *col, f);
                    }
                }
            }
        }

        for j in 0..6 {
            let jt = self.t * (0.6 + j as f32 * 0.13) + j as f32 * 1.7;
            let x = w * (0.5 + 0.42 * (jt * 1.3).sin());
            let y = h * (0.55 + 0.38 * (jt * 0.9).cos());
            cv.glow(x, y, 60.0, hsv(j as f32 / 6.0 + self.t * 0.3, 0.8, 1.0), 0.45 * k);
        }

        let r = 26.0;
        cv.line_add(bx, 0.0, bx, by - r, [180.0; 3], 1.0);
        cv.disc(bx, by, r, [150.0, 150.0, 165.0], k);
        for ty in -3..=3 {
            for tx in -3..=3 {
                let (px, py) = (bx + tx as f32 * 7.0, by + ty as f32 * 7.0);
                if (px - bx).hypot(py - by) < r - 3.0 {
                    let sparkle = ((self.t * 6.0 + (tx * 7 + ty * 13) as f32).sin() * 0.5 + 0.5).powi(4);
                    cv.glow(px, py, 4.0, [255.0; 3], sparkle * k);
                }
            }
        }
        cv.glow(bx, by, 70.0, tint, 0.35 * k * (0.5 + pulse));
    }
}

fn mid(a: Pt, b: Pt) -> Pt {
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]
}

fn fire_color(f: f32) -> Rgb {
    if f > 0.75 {
        [255.0, 240.0, 180.0]
    } else if f > 0.45 {
        [255.0, 150.0, 30.0]
    } else if f > 0.2 {
        [230.0, 60.0, 10.0]
    } else {
        [90.0, 20.0, 5.0]
    }
}
