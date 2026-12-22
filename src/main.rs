mod accessories;
mod camera;
mod chess;
mod draw;
mod effects;
mod face;
mod gesture;
mod hand;
mod pose_model;

use anyhow::{Context, Result};
use draw::Canvas;
use face::FaceDetector;
use gesture::{classify, fingers, Debouncer, Gesture, N};
use hand::{Hand, HandTracker};
use minifb::{Key, KeyRepeat, Scale, ScaleMode, Window, WindowOptions};
use std::time::{Duration, Instant};

const BONES: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
];

const KEYS: [Key; N] = [Key::Key1, Key::Key2, Key::Key3, Key::Key4, Key::Key5, Key::Key6, Key::Key7, Key::Key8, Key::Key9];

struct Args {
    device: String,
    width: u32,
    height: u32,
    image: Option<String>,
    out: String,
    fx: Option<usize>,
    seconds: Option<f32>,
    capture: Option<String>,
}

fn parse_args() -> Args {
    let mut a = Args {
        device: "/dev/video0".into(),
        width: 640,
        height: 480,
        image: None,
        out: "debug.ppm".into(),
        fx: None,
        seconds: None,
        capture: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--device" | "-d" => a.device = it.next().unwrap_or(a.device),
            "--width" => a.width = it.next().and_then(|v| v.parse().ok()).unwrap_or(a.width),
            "--height" => a.height = it.next().and_then(|v| v.parse().ok()).unwrap_or(a.height),
            "--image" => a.image = it.next(),
            "--out" => a.out = it.next().unwrap_or(a.out),
            "--capture" => a.capture = Some(it.next().unwrap_or_else(|| "capture".into())),
            "--seconds" => a.seconds = it.next().and_then(|v| v.parse().ok()),
            "--fx" => a.fx = it.next().and_then(|v| v.parse::<usize>().ok()).map(|v| v.clamp(1, N) - 1),
            "-h" | "--help" => {
                println!(
                    "gesture-filter [--device /dev/video0] [--width 640] [--height 480]\n\
                     gesture-filter --image foto.jpg [--out debug.ppm] [--fx 1-9]   (tes deteksi/efek dari foto)"
                );
                std::process::exit(0);
            }
            _ => eprintln!("argumen tidak dikenal: {k}"),
        }
    }
    a
}

fn model_path(name: &str) -> String {
    let local = format!("models/{name}");
    if std::path::Path::new(&local).exists() {
        return local;
    }
    format!("{}/models/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn new_tracker() -> Result<HandTracker> {
    HandTracker::new(
        &model_path("palm_detection_full_inf_post_192x192.onnx"),
        &model_path("hand_landmark_sparse_Nx3x224x224.onnx"),
    )
}

fn draw_skeleton(cv: &mut Canvas, h: &Hand, g: Option<Gesture>) {
    let col = if g.is_some() { [80.0, 255.0, 120.0] } else { [255.0, 255.0, 255.0] };
    for (a, b) in BONES {
        let (p, q) = (h.lm[a], h.lm[b]);
        cv.line_add(p[0], p[1], q[0], q[1], col, 0.8);
    }
    for p in &h.lm {
        cv.disc(p[0], p[1], 3.0, [255.0, 80.0, 40.0], 1.0);
    }
    let f = fingers(h);
    let s: String = [f.thumb, f.index, f.middle, f.ring, f.pinky]
        .iter()
        .map(|&b| if b { '1' } else { '0' })
        .collect();
    let label = format!("{} {}", s, g.map(|g| format!("{g:?}")).unwrap_or_default());
    let w = h.lm[0];
    cv.text(w[0] as i32 - 40, w[1] as i32 + 12, 2, &label, col, 1.0);
}

fn run_image(args: &Args, path: &str) -> Result<()> {
    let data = std::fs::read(path).with_context(|| format!("gagal membaca {path}"))?;
    let mut dec = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(&data[..]));
    let px = dec.decode().map_err(|e| anyhow::anyhow!("jpeg: {e:?}"))?;
    let (w, h) = dec.dimensions().context("dimensi jpeg")?;
    let mut frame: Vec<u32> = px
        .chunks_exact(3)
        .map(|c| ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32)
        .collect();

    let mut tracker = new_tracker()?;
    let hands = tracker.detect(&frame, w, h)?;
    println!("{path}: {} tangan", hands.len());
    let faces = FaceDetector::new(&model_path("face_detection_yunet_2023mar.onnx"))?.detect(&frame, w, h)?;
    println!("{path}: {} wajah", faces.len());
    let is_chess = faces.iter().any(|face| chess::matches(&hands, face));
    println!("  ChessDespair: {is_chess}");
    let mut sim = frame.clone();
    let applied_fx = args.fx;
    if let Some(i) = applied_fx {
        let mut fx = effects::Effects::new();
        fx.set_face(faces.first().cloned());
        let mut active = [false; N];
        active[i] = true;
        let mut by_gesture: [Vec<Hand>; N] = Default::default();
        by_gesture[i] = hands.clone();
        for _ in 0..45 {
            fx.set_face(faces.first().cloned());
            fx.update(1.0 / 30.0, active, &by_gesture, w as f32, h as f32);
        }
        sim.copy_from_slice(&frame);
        fx.render(&mut Canvas { buf: &mut sim, w, h });
        frame.copy_from_slice(&sim);
    }

    let mut cv = Canvas { buf: &mut frame, w, h };
    for hd in hands.iter().filter(|_| applied_fx.is_none()) {
        let g = classify(hd);
        let f = fingers(hd);
        println!("  score {:.2} jari {:?} -> {:?}", hd.score, f, g);
        draw_skeleton(&mut cv, hd, g);
    }

    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    for p in &frame {
        out.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, *p as u8]);
    }
    std::fs::write(&args.out, out)?;
    Ok(())
}

const LABELS: [&str; 9] = ["fingerheart", "middle", "thumbsup", "thumbsdown", "metal", "peace", "none", "kpop", "unggul"];

struct Capture {
    dir: std::path::PathBuf,
    csv: std::fs::File,
    label: usize,
    rec: bool,
    count: usize,
    last_save: Instant,
}

impl Capture {
    fn new(dir: &str) -> Result<Self> {
        use std::io::Write;
        std::fs::create_dir_all(dir)?;
        let path = std::path::Path::new(dir).join("samples.csv");
        let fresh = !path.exists();
        let mut csv = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        if fresh {
            let mut hdr = String::from("file,label,hand,score,pred,fingers");
            for i in 0..21 {
                hdr += &format!(",x{i},y{i}");
            }
            writeln!(csv, "{hdr}")?;
        }
        let count = std::fs::read_dir(dir)?.count();
        Ok(Self { dir: dir.into(), csv, label: 0, rec: false, count, last_save: Instant::now() })
    }

    fn save(&mut self, frame: &[u32], w: usize, h: usize, hands: &[Hand]) -> Result<()> {
        use std::io::Write;
        let name = format!("{}_{:05}.ppm", LABELS[self.label], self.count);
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for p in frame {
            out.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, *p as u8]);
        }
        std::fs::write(self.dir.join(&name), out)?;
        for (i, hd) in hands.iter().enumerate() {
            let f = fingers(hd);
            let code: String = [f.thumb, f.index, f.middle, f.ring, f.pinky]
                .iter()
                .map(|&b| if b { '1' } else { '0' })
                .collect();
            let pred = classify(hd).map(|g| format!("{g:?}")).unwrap_or_else(|| "None".into());
            let mut line = format!("{name},{},{i},{:.3},{pred},{code}", LABELS[self.label], hd.score);
            for p in &hd.lm {
                line += &format!(",{:.1},{:.1}", p[0], p[1]);
            }
            writeln!(self.csv, "{line}")?;
        }
        self.csv.flush()?;
        self.count += 1;
        self.last_save = Instant::now();
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = parse_args();
    if let Some(img) = args.image.clone() {
        return run_image(&args, &img);
    }

    // minifb's Wayland backend draws no title bar on GNOME; XWayland gives a normal window.
    if std::env::var_os("DISPLAY").is_some() {
        std::env::remove_var("WAYLAND_DISPLAY");
    }

    let mut cam = camera::Camera::open(&args.device, args.width, args.height)?;
    let (w, h) = (cam.width, cam.height);
    let mut tracker = new_tracker()?;
    let mut face_det = FaceDetector::new(&model_path("face_detection_yunet_2023mar.onnx"))?;

    let mut window = Window::new(
        "Gesture Filter  |  Esc keluar  D debug  1-9 tes efek",
        w,
        h,
        WindowOptions {
            resize: true,
            scale: Scale::X2,
            scale_mode: ScaleMode::AspectRatioStretch,
            ..Default::default()
        },
    )?;
    window.set_target_fps(0);

    let mut frame = Vec::new();
    let mut screen = vec![0u32; w * h];
    let mut fx = effects::Effects::new();
    let mut debounce = Debouncer::new();
    let mut chess_pose = chess::ChessPose::new();
    let mut last_face_scan: Option<Instant> = None;
    let mut last_hands: [Vec<Hand>; N] = Default::default();
    let mut debug = false;
    let mut last = Instant::now();
    let mut fps = 0.0f32;

    let mut cap = match &args.capture {
        Some(d) => Some(Capture::new(d)?),
        None => None,
    };
    let started = Instant::now();
    while window.is_open() && !window.is_key_down(Key::Escape) {
        if args.seconds.is_some_and(|s| started.elapsed().as_secs_f32() > s) {
            break;
        }
        cam.capture(&mut frame)?;
        let hands = tracker.detect(&frame, w, h)?;
        let classes: Vec<Option<Gesture>> = hands.iter().map(classify).collect();
        let seen: Vec<Gesture> = classes.iter().flatten().copied().collect();
        let mut active = debounce.update(&seen);

        if window.is_key_pressed(Key::D, KeyRepeat::No) {
            debug = !debug;
        }
        if let Some(c) = cap.as_mut() {
            active = [false; N];
            const NK: [Key; 9] = [Key::Key1, Key::Key2, Key::Key3, Key::Key4, Key::Key5, Key::Key6, Key::Key7, Key::Key8, Key::Key9];
            for (i, k) in NK.iter().enumerate() {
                if window.is_key_pressed(*k, KeyRepeat::No) {
                    c.label = i;
                    c.rec = true;
                }
            }
            if window.is_key_pressed(Key::Space, KeyRepeat::No) {
                c.rec = !c.rec;
            }
            if c.rec && !hands.is_empty() && c.last_save.elapsed().as_secs_f32() > 0.3 {
                c.save(&frame, w, h, &hands)?;
            }
        } else {
            for (i, k) in KEYS.iter().enumerate() {
                if window.is_key_down(*k) {
                    active[i] = true;
                }
            }
        }

        if cap.is_none() {
            let scan_time = Instant::now();
            // Periodic face detection while neutral, so a face box is available
            // before the user covers their eyes. Keep Lngshot tracking responsive.
            let scan = active[Gesture::Lngshot.index()]
                || last_face_scan.is_none_or(|t| scan_time.duration_since(t) >= Duration::from_millis(160));
            let fresh = if scan {
                last_face_scan = Some(scan_time);
                face_det.detect(&frame, w, h)?.into_iter()
                    .max_by(|a, b| (a.bbox[2] * a.bbox[3]).total_cmp(&(b.bbox[2] * b.bbox[3])))
            } else {
                None
            };
            if active[Gesture::Lngshot.index()] {
                fx.set_face(fresh.clone());
            }
            if chess_pose.update(&hands, fresh.as_ref(), Instant::now())
                || active[Gesture::ChessDespair.index()]
            {
                // This is a whole-person pose: it takes priority over individual hands.
                active = [false; N];
                active[Gesture::ChessDespair.index()] = true;
            }
        }

        for g in Gesture::ALL {
            let i = g.index();
            let now: Vec<Hand> = hands
                .iter()
                .zip(&classes)
                .filter(|(_, c)| **c == Some(g))
                .map(|(hd, _)| hd.clone())
                .collect();
            if !now.is_empty() {
                last_hands[i] = now;
            } else if !active[i] {
                last_hands[i].clear();
            }
        }

        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f32().min(0.1);
        last = now;
        fps = fps * 0.9 + 0.1 / dt.max(1e-3);

        fx.update(dt, active, &last_hands, w as f32, h as f32);

        screen.copy_from_slice(&frame);
        let mut cv = Canvas { buf: &mut screen, w, h };
        fx.render(&mut cv);
        if let Some(c) = &cap {
            for (hd, g) in hands.iter().zip(&classes) {
                draw_skeleton(&mut cv, hd, *g);
            }
            let col = if c.rec { [255.0, 60.0, 60.0] } else { [255.0, 255.0, 0.0] };
            let msg = format!("{} {}  n={}", if c.rec { "REC" } else { "PAUSE" }, LABELS[c.label].to_uppercase(), c.count);
            cv.text(8, 8, 3, &msg, col, 1.0);
        } else if debug {
            for (hd, g) in hands.iter().zip(&classes) {
                draw_skeleton(&mut cv, hd, *g);
            }
            let pose = if active[Gesture::ChessDespair.index()] { "  ChessDespair" } else { "" };
            cv.text(8, h as i32 - 20, 2, &format!("{fps:.0} fps  {} tangan{pose}", hands.len()), [255.0; 3], 1.0);
        }

        window.update_with_buffer(&screen, w, h)?;
    }
    eprintln!("rata-rata {fps:.1} fps");
    Ok(())
}
