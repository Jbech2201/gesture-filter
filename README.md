# gesture-filter

Filter webcam real-time (Rust): kenali gestur tangan lalu tempel efek di video.

| Gestur | Efek |
|---|---|
| Finger heart | hati beterbangan, layar pink |
| Jari tengah | api, asap |
| Jempol atas / bawah | kembang api / hujan + petir |
| Metal | lampu disco |
| Peace (jari diregang) | bintang berkelip |
| Lngshot (dua jari dempet, jempol dibuka) | "YOO SHOTTIES!": topi, kacamata, anting, kalung hati |
| Unggul | aura emas |
| Chess Despair (dua tangan menutupi wajah) | hitam-putih vintage, grain, vignette, "I HATE CHESS" |

## Jalankan
    cargo run --release          # Esc keluar, D debug, 1-9 paksa efek
    cargo run --release -- --capture ~/gesture-calib   # rekam data latih (tombol 1-9 = label)

## Latih ulang pengenal pose
    python3 -I tools/train.py ~/gesture-calib   # butuh numpy + scikit-learn; menulis src/pose_model.rs

Model ONNX di `models/`: MediaPipe palm + hand landmark, YuNet (OpenCV zoo) untuk wajah.
Aturan jari (`src/gesture.rs`) dipakai untuk jari tengah, metal, jempol; pose yang sulit (finger heart, Lngshot, Unggul, Peace) memakai classifier terlatih.

## Chess Despair (I HATE CHESS)

Tampilkan wajah terlebih dahulu ke kamera, lalu angkat kedua tangan dengan jari-jari
menutupi area mata dan pipi, masing-masing di sisi wajah. Tahan sekitar 0,45 detik.
Efek hitam-putih dan teks tetap tampil selama pose terdeteksi, lalu memudar saat
tangan diturunkan. Pose dua tangan ini memakai landmark tangan + kotak wajah YuNet
yang disimpan sementara ketika wajah tertutup; tidak perlu melatih ulang classifier.
Pose memiliki prioritas atas gesture satu tangan.

- Tahan tombol **9** di mode webcam untuk melihat efek tanpa melakukan pose.
- Uji filter pada foto JPEG: `cargo run --release -- --image foto.jpg --fx 9 --out chess.ppm`.
- Uji aturan pose dengan landmark sintetis: `cargo test chess::tests`.
- Mode capture tetap memakai tombol 1–9 untuk label classifier lama; Chess Despair
  tidak dimasukkan ke dataset satu tangan.
- Kamera sebaiknya menghadap satu orang; kedua tangan tetap perlu terdeteksi.
  Threshold deteksi dapat disesuaikan di `src/chess.rs` bila perlu.
