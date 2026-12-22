pub type Rgb = [f32; 3];

pub struct Canvas<'a> {
    pub buf: &'a mut [u32],
    pub w: usize,
    pub h: usize,
}

#[inline]
fn unpack(p: u32) -> Rgb {
    [((p >> 16) & 255) as f32, ((p >> 8) & 255) as f32, (p & 255) as f32]
}
#[inline]
fn pack(c: Rgb) -> u32 {
    let q = |v: f32| v.clamp(0.0, 255.0) as u32;
    (q(c[0]) << 16) | (q(c[1]) << 8) | q(c[2])
}

pub fn hsv(h: f32, s: f32, v: f32) -> Rgb {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor();
    let f = h - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let c = match i as i32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    };
    [c[0] * 255.0, c[1] * 255.0, c[2] * 255.0]
}

impl<'a> Canvas<'a> {
    #[inline]
    pub fn add(&mut self, x: i32, y: i32, c: Rgb, k: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let i = y as usize * self.w + x as usize;
        let p = unpack(self.buf[i]);
        self.buf[i] = pack([p[0] + c[0] * k, p[1] + c[1] * k, p[2] + c[2] * k]);
    }

    #[inline]
    pub fn blend(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || a <= 0.0 {
            return;
        }
        let i = y as usize * self.w + x as usize;
        let p = unpack(self.buf[i]);
        let a = a.min(1.0);
        self.buf[i] = pack([
            p[0] + (c[0] - p[0]) * a,
            p[1] + (c[1] - p[1]) * a,
            p[2] + (c[2] - p[2]) * a,
        ]);
    }

    /// Additive soft light blob.
    pub fn glow(&mut self, cx: f32, cy: f32, r: f32, c: Rgb, k: f32) {
        if r < 0.5 {
            return;
        }
        let (x0, x1) = ((cx - r) as i32, (cx + r) as i32 + 1);
        let (y0, y1) = ((cy - r) as i32, (cy + r) as i32 + 1);
        let inv = 1.0 / (r * r);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d2 = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) * inv;
                if d2 < 1.0 {
                    let f = (1.0 - d2) * (1.0 - d2);
                    self.add(x, y, c, f * k);
                }
            }
        }
    }

    pub fn disc(&mut self, cx: f32, cy: f32, r: f32, c: Rgb, a: f32) {
        let (x0, x1) = ((cx - r - 1.0) as i32, (cx + r + 1.0) as i32);
        let (y0, y1) = ((cy - r - 1.0) as i32, (cy + r + 1.0) as i32);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                self.blend(x, y, c, a * (r - d + 0.5).clamp(0.0, 1.0));
            }
        }
    }

    /// Soft-edged alpha puff, for smoke.
    pub fn puff(&mut self, cx: f32, cy: f32, r: f32, c: Rgb, a: f32) {
        let (x0, x1) = ((cx - r) as i32, (cx + r) as i32 + 1);
        let (y0, y1) = ((cy - r) as i32, (cy + r) as i32 + 1);
        let inv = 1.0 / (r * r).max(1.0);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d2 = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) * inv;
                if d2 < 1.0 {
                    self.blend(x, y, c, a * (1.0 - d2) * (1.0 - d2));
                }
            }
        }
    }

    /// Filled heart shape centred on (cx, cy), `s` is roughly the half width.
    pub fn heart(&mut self, cx: f32, cy: f32, s: f32, c: Rgb, a: f32) {
        if s < 1.0 {
            return;
        }
        let (x0, x1) = ((cx - s * 1.3) as i32, (cx + s * 1.3) as i32);
        let (y0, y1) = ((cy - s * 1.3) as i32, (cy + s * 1.3) as i32);
        let hi = [
            (c[0] + 120.0).min(255.0),
            (c[1] + 120.0).min(255.0),
            (c[2] + 120.0).min(255.0),
        ];
        for y in y0..=y1 {
            for x in x0..=x1 {
                let u = (x as f32 - cx) / s;
                let v = -(y as f32 - cy) / s + 0.15;
                let q = u * u + v * v - 1.0;
                let f = q * q * q - u * u * v * v * v;
                if f <= 0.0 {
                    let edge = (-f * 25.0).min(1.0);
                    let shine = ((u + 0.45).powi(2) + (v - 0.35).powi(2) < 0.06) as i32 as f32;
                    let col = if shine > 0.0 { hi } else { c };
                    self.blend(x, y, col, a * edge);
                }
            }
        }
    }

    pub fn line_add(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, c: Rgb, k: f32) {
        let n = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as i32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            let x = x0 + (x1 - x0) * t;
            let y = y0 + (y1 - y0) * t;
            self.add(x as i32, y as i32, c, k * (0.3 + 0.7 * t));
        }
    }

    pub fn thick_line_add(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r: f32, c: Rgb, k: f32) {
        let n = ((x1 - x0).hypot(y1 - y0) / (r * 0.7).max(1.0)).ceil().max(1.0) as i32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            self.glow(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, c, k);
        }
    }

    /// Per-pixel colour grade: out = in * mul + add.
    pub fn grade(&mut self, mul: Rgb, add: Rgb, desat: f32) {
        for p in self.buf.iter_mut() {
            let c = unpack(*p);
            let l = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
            let mut o = [0.0; 3];
            for i in 0..3 {
                let v = c[i] + (l - c[i]) * desat;
                o[i] = v * mul[i] + add[i];
            }
            *p = pack(o);
        }
    }

    /// Vintage high-contrast monochrome, fine grain and soft corner darkening.
    pub fn film_noir(&mut self, strength: f32, seed: u64) {
        let strength = strength.clamp(0.0, 1.0);
        let mut rng = fastrand::Rng::with_seed(seed);
        let cx = (self.w as f32 * 0.5).max(1.0);
        let cy = (self.h as f32 * 0.5).max(1.0);
        for (i, p) in self.buf.iter_mut().enumerate() {
            let c = unpack(*p);
            let lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
            let x = (i % self.w) as f32 / cx - 1.0;
            let y = (i / self.w) as f32 / cy - 1.0;
            let vignette = 1.0 - 0.34 * ((x * x + y * y) * 0.5).powi(2);
            let grain = (rng.f32() - 0.5) * 16.0;
            let gray = (((lum - 128.0) * 1.24 + 122.0) * vignette + grain).clamp(0.0, 255.0);
            *p = pack(c.map(|v| v + (gray - v) * strength));
        }
    }

    pub fn vignette(&mut self, c: Rgb, strength: f32) {
        let (cx, cy) = (self.w as f32 / 2.0, self.h as f32 / 2.0);
        let inv = 1.0 / (cx * cx + cy * cy);
        for y in 0..self.h {
            for x in 0..self.w {
                let d2 = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) * inv;
                let a = (d2 * d2 * strength).min(0.85);
                self.blend(x as i32, y as i32, c, a);
            }
        }
    }

    pub fn text(&mut self, x: i32, y: i32, scale: i32, s: &str, c: Rgb, a: f32) {
        let mut cx = x;
        for ch in s.chars() {
            let glyph = font8x8::legacy::BASIC_LEGACY
                .get(ch as usize)
                .copied()
                .unwrap_or([0; 8]);
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..8 {
                    if bits & (1 << col) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let px = cx + col * scale + dx;
                                let py = y + row as i32 * scale + dy;
                                for (ox, oy) in [(-2, 0), (2, 0), (0, -2), (0, 2), (2, 2)] {
                                    self.blend(px + ox, py + oy, [0.0; 3], a * 0.8);
                                }
                            }
                        }
                    }
                }
            }
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..8 {
                    if bits & (1 << col) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                self.blend(cx + col * scale + dx, y + row as i32 * scale + dy, c, a);
                            }
                        }
                    }
                }
            }
            cx += 8 * scale;
        }
    }

    pub fn text_centered(&mut self, cy: i32, scale: i32, s: &str, c: Rgb, a: f32) {
        let chars = s.chars().count().max(1) as i32;
        let scale = scale.min((self.w as i32 - 16) / (chars * 8)).max(1);
        let width = chars * 8 * scale;
        self.text((self.w as i32 - width) / 2, cy, scale, s, c, a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chess_grade_is_monochrome_and_zero_strength_preserves_color() {
        let original = vec![0x00ff0080, 0x0000ff40, 0x003040ef, 0x00dd8800];
        let mut pixels = original.clone();
        let mut cv = Canvas { buf: &mut pixels, w: 2, h: 2 };
        cv.film_noir(0.0, 42);
        assert_eq!(cv.buf, original.as_slice());
        cv.film_noir(1.0, 42);
        for &px in cv.buf.iter() {
            assert_eq!((px >> 16) & 255, (px >> 8) & 255);
            assert_eq!((px >> 8) & 255, px & 255);
        }
    }
}
