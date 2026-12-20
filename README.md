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

## Jalankan
    cargo run --release          # Esc keluar, D debug, 1-8 paksa efek
    cargo run --release -- --capture ~/gesture-calib   # rekam data latih (tombol 1-9 = label)

## Latih ulang pengenal pose
    python3 -I tools/train.py ~/gesture-calib   # butuh numpy + scikit-learn; menulis src/pose_model.rs

Model ONNX di `models/`: MediaPipe palm + hand landmark, YuNet (OpenCV zoo) untuk wajah.
Aturan jari (`src/gesture.rs`) dipakai untuk jari tengah, metal, jempol; pose yang sulit (finger heart, Lngshot, Unggul, Peace) memakai classifier terlatih.
