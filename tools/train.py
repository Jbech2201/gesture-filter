"""Latih classifier pose tangan dari ~/gesture-calib/samples.csv -> src/pose_model.rs.
Jalankan:  python3 -I tools/train.py [folder_data]
Fitur: semua jarak antar-21-titik / skala tangan (invarian rotasi & ukuran). Model: logreg multi-kelas."""
import csv, sys, os, collections
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/gesture-calib")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "pose_model.rs")
# Kelas yang ditangani aturan jari (bukan classifier) tidak ikut dilatih.
RULE_LABELS = {"middle", "thumbsup", "thumbsdown", "metal"}
iu = np.triu_indices(21, 1)
X, y = [], []
for r in csv.DictReader(open(os.path.join(D, "samples.csv"))):
    if r["label"] in RULE_LABELS or float(r["score"]) < 0.7:
        continue
    # Peace pernah direkam sebagai "none" sebelum punya kelas sendiri.
    if r["label"] == "none" and r["pred"] == "Peace":
        continue
    lm = np.array([[float(r[f"x{i}"]), float(r[f"y{i}"])] for i in range(21)])
    s = np.linalg.norm(lm - lm.mean(0), axis=1).mean() + 1e-6
    X.append((np.linalg.norm(lm[:, None] - lm[None], axis=2) / s)[iu])
    y.append(r["label"])
X, y = np.array(X), np.array(y)
print("data:", dict(collections.Counter(y)))
sc = StandardScaler().fit(X)
m = LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced").fit(sc.transform(X), y)
cls = list(m.classes_)
W = m.coef_ / sc.scale_
B = m.intercept_ - (m.coef_ * sc.mean_ / sc.scale_).sum(1)
f = lambda a: ", ".join("%.5e" % v for v in a)
with open(OUT, "w") as o:
    o.write("// Dibuat oleh tools/train.py - jangan edit tangan.\n")
    o.write("pub const CLASSES: [&str; %d] = [%s];\n" % (len(cls), ", ".join('"%s"' % c for c in cls)))
    o.write("pub const B: [f32; %d] = [%s];\n" % (len(cls), f(B)))
    o.write("pub const W: [[f32; 210]; %d] = [\n%s\n];\n" % (len(cls), ",\n".join("    [%s]" % f(w) for w in W)))
print("kelas:", cls, "akurasi latih: %.3f" % m.score(sc.transform(X), y))
