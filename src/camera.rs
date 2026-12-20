use anyhow::{bail, Context, Result};
use v4l::buffer::Type;
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::{Device, FourCC};
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::JpegDecoder;

pub struct Camera {
    stream: Stream<'static>,
    _dev: Device,
    pub width: usize,
    pub height: usize,
    fourcc: FourCC,
}

impl Camera {
    pub fn open(path: &str, width: u32, height: u32) -> Result<Self> {
        let dev = Device::with_path(path).with_context(|| format!("gagal membuka {path}"))?;

        let mut chosen = None;
        // MJPG first: most USB webcams only reach 30 fps at 640x480 in MJPG.
        for code in [b"MJPG", b"YUYV"] {
            let mut fmt = dev.format()?;
            fmt.width = width;
            fmt.height = height;
            fmt.fourcc = FourCC::new(code);
            if let Ok(f) = dev.set_format(&fmt) {
                if &f.fourcc.repr == code {
                    chosen = Some(f);
                    break;
                }
            }
        }
        let fmt = match chosen {
            Some(f) => f,
            None => bail!("kamera tidak mendukung YUYV maupun MJPG"),
        };

        let _ = dev.set_params(&v4l::video::capture::Parameters::with_fps(30));
        // Many UVC webcams drop to ~10 fps in dim light unless dynamic framerate is disabled.
        const EXPOSURE_DYNAMIC_FRAMERATE: u32 = 0x009a_0903;
        let _ = dev.set_control(v4l::control::Control {
            id: EXPOSURE_DYNAMIC_FRAMERATE,
            value: v4l::control::Value::Boolean(false),
        });

        let stream = Stream::with_buffers(&dev, Type::VideoCapture, 4)?;
        eprintln!(
            "kamera: {}x{} {}",
            fmt.width,
            fmt.height,
            fmt.fourcc.str().unwrap_or("?")
        );
        Ok(Self {
            stream,
            _dev: dev,
            width: fmt.width as usize,
            height: fmt.height as usize,
            fourcc: fmt.fourcc,
        })
    }

    /// Captures one frame into `out` as 0RGB pixels, mirrored like a selfie camera.
    pub fn capture(&mut self, out: &mut Vec<u32>) -> Result<()> {
        let (w, h) = (self.width, self.height);
        out.resize(w * h, 0);
        let (buf, meta) = self.stream.next()?;
        let buf = &buf[..(meta.bytesused as usize).min(buf.len())];

        if &self.fourcc.repr == b"YUYV" {
            if buf.len() < w * h * 2 {
                bail!("frame YUYV terpotong");
            }
            for y in 0..h {
                let row = &buf[y * w * 2..(y + 1) * w * 2];
                for x2 in 0..w / 2 {
                    let p = &row[x2 * 4..x2 * 4 + 4];
                    let (y0, u, y1, v) = (p[0] as f32, p[1] as f32 - 128.0, p[2] as f32, p[3] as f32 - 128.0);
                    for (i, yy) in [y0, y1].into_iter().enumerate() {
                        let r = yy + 1.402 * v;
                        let g = yy - 0.344 * u - 0.714 * v;
                        let b = yy + 1.772 * u;
                        let x = x2 * 2 + i;
                        out[y * w + (w - 1 - x)] = rgb(r, g, b);
                    }
                }
            }
        } else {
            let mut dec = JpegDecoder::new(ZCursor::new(buf));
            let pixels = dec.decode().map_err(|e| anyhow::anyhow!("jpeg: {e:?}"))?;
            if pixels.len() < w * h * 3 {
                bail!("frame MJPG terpotong");
            }
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) * 3;
                    out[y * w + (w - 1 - x)] =
                        rgb(pixels[i] as f32, pixels[i + 1] as f32, pixels[i + 2] as f32);
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn rgb(r: f32, g: f32, b: f32) -> u32 {
    let c = |v: f32| v.clamp(0.0, 255.0) as u32;
    (c(r) << 16) | (c(g) << 8) | c(b)
}
