# ==============================================================================
# ĐỒ ÁN LẬP TRÌNH TRÍ TUỆ NHÂN TẠO — CUB-200-2011 (FEW-SHOT LEARNING + DINOv2)
# CHỈ DÙNG ĐỂ TRAIN & ĐÁNH GIÁ TRÊN GOOGLE COLAB (KHÔNG CẦN STREAMLIT)
# Bước 1: Runtime -> Change runtime type -> T4 GPU
# Bước 2: Dán toàn bộ đoạn code này vào 1 cell duy nhất và bấm Run
# ==============================================================================
import os, sys, gc, json, time, random, shutil, tarfile, subprocess

# 1. Cài các thư viện cần thiết (Colab có sẵn torch/torchvision)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers", "scikit-learn", "matplotlib", "seaborn", "pandas", "pillow", "tqdm"], check=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm

import torch
import torchvision
import transformers
import sklearn
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import models, transforms
from transformers import AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.manifold import TSNE

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENV_INFO = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "transformers": transformers.__version__,
    "sklearn": sklearn.__version__,
    "device": str(DEVICE),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
}
print("Môi trường thực thi:", json.dumps(ENV_INFO, ensure_ascii=False))

# Cấu hình thực nghiệm (tối ưu chạy mượt trên Colab T4 ~15–20 phút)
CFG = {
    "seed": SEED,
    "img_size": 224,
    "batch_size": 64,
    "num_workers": 2,
    "resnet_200_epochs": 25,
    "resnet_fsl_epochs": 20,
    "protonet_epochs": 25,
    "proto_train_ep": 100,
    "proto_val_ep": 100,
    "eval_episodes": 600,
    "temperature": 0.07,
    "run_dinov2_base": True,
    "run_bbox_ablation": True,
}

BASE_DIR = "/content/bird_fsl_cub200"
DATA_DIR = "/content/data"
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
RES_DIR  = os.path.join(BASE_DIR, "results")
FIG_DIR  = os.path.join(RES_DIR, "figures")
SMP_DIR  = os.path.join(BASE_DIR, "sample_images")
for d in [DATA_DIR, CKPT_DIR, RES_DIR, FIG_DIR, SMP_DIR]:
    os.makedirs(d, exist_ok=True)

# 2. Tải & giải nén bộ dữ liệu chính thức CUB-200-2011 (~1.1 GB)
CUB_ROOT = os.path.join(DATA_DIR, "CUB_200_2011")
TGZ_PATH = os.path.join(DATA_DIR, "CUB_200_2011.tgz")
CUB_URL  = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"

if not os.path.exists(os.path.join(CUB_ROOT, "images.txt")):
    if not os.path.exists(TGZ_PATH):
        print("Đang tải CUB-200-2011 (~1.1 GB)...")
        ret = subprocess.run(["wget", "-q", "--show-progress", "-O", TGZ_PATH, CUB_URL])
        if ret.returncode != 0:
            import urllib.request
            urllib.request.urlretrieve(CUB_URL, TGZ_PATH)
    print("Đang giải nén CUB-200-2011 vào SSD cục bộ...")
    with tarfile.open(TGZ_PATH, "r:gz") as tar:
        tar.extractall(DATA_DIR)

images_df  = pd.read_csv(os.path.join(CUB_ROOT, "images.txt"), sep=" ", names=["image_id", "rel_path"])
labels_df  = pd.read_csv(os.path.join(CUB_ROOT, "image_class_labels.txt"), sep=" ", names=["image_id", "cid"])
split_df   = pd.read_csv(os.path.join(CUB_ROOT, "train_test_split.txt"), sep=" ", names=["image_id", "is_training"])
classes_df = pd.read_csv(os.path.join(CUB_ROOT, "classes.txt"), sep=" ", names=["cid", "raw_name"])
bbox_df    = pd.read_csv(os.path.join(CUB_ROOT, "bounding_boxes.txt"), sep=" ", names=["image_id", "bx", "by", "bw", "bh"])

df = (images_df.merge(labels_df, on="image_id")
               .merge(split_df, on="image_id")
               .merge(classes_df, on="cid")
               .merge(bbox_df, on="image_id"))
df["label"] = df["cid"] - 1
assert df["label"].min() == 0 and df["label"].max() == 199
df["class_name"] = df["raw_name"].apply(lambda s: s.split(".", 1)[1].replace("_", " "))
df["abs_path"] = df["rel_path"].apply(lambda p: os.path.join(CUB_ROOT, "images", p))
assert df["abs_path"].apply(os.path.exists).all(), "Có tệp ảnh bị thiếu!"

CLASS_MAP = {int(r.cid - 1): r.raw_name.split(".", 1)[1].replace("_", " ") for r in classes_df.itertuples(index=False)}
with open(os.path.join(CKPT_DIR, "class_mapping.json"), "w", encoding="utf-8") as f:
    json.dump(CLASS_MAP, f, ensure_ascii=False, indent=2)

# 3. EDA & Xuất biểu đồ Chương 3 (Hình 5, 6, 7) + 8 ảnh mẫu Demo Web
cls_cnt = df.groupby("label").size()
tr_cnt  = df[df["is_training"] == 1].groupby("label").size()
te_cnt  = df[df["is_training"] == 0].groupby("label").size()
ws, hs, modes = [], [], []
for p in tqdm(df["abs_path"], desc="EDA kích thước & hệ màu"):
    with Image.open(p) as im:
        ws.append(im.size[0]); hs.append(im.size[1]); modes.append(im.mode)

EDA = {
    "total_classes": int(df["label"].nunique()),
    "total_images": int(len(df)),
    "train_std": int((df["is_training"] == 1).sum()),
    "test_std": int((df["is_training"] == 0).sum()),
    "min_per_class": int(cls_cnt.min()),
    "max_per_class": int(cls_cnt.max()),
    "mean_per_class": round(float(cls_cnt.mean()), 2),
    "std_per_class": round(float(cls_cnt.std()), 2),
    "width_min_mean_max": [int(np.min(ws)), round(float(np.mean(ws)), 1), int(np.max(ws))],
    "height_min_mean_max": [int(np.min(hs)), round(float(np.mean(hs)), 1), int(np.max(hs))],
    "color_modes": pd.Series(modes).value_counts().to_dict(),
}
print("Thống kê EDA (Bảng 4):", json.dumps(EDA, ensure_ascii=False))

# Hình 5: Phân bố số ảnh trên 200 loài
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), dpi=300)
axes[0].bar(range(200), tr_cnt.values, label="Train (5.994)", color="#2B5B84", width=0.9)
axes[0].bar(range(200), te_cnt.values, bottom=tr_cnt.values, label="Test (5.794)", color="#68A3C7", width=0.9)
axes[0].axhline(cls_cnt.mean(), color="#B45309", ls="--", label=f"Trung bình ({cls_cnt.mean():.1f})")
axes[0].set_title("Phân bố số ảnh trên 200 loài chim (CUB-200-2011)", fontweight="bold"); axes[0].legend()
axes[1].hist(cls_cnt.values, bins=15, color="#1B7A78", edgecolor="white")
axes[1].set_title("Phân phối tần suất số ảnh mỗi loài", fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig05_class_distribution.png"), dpi=300); plt.close()

# Hình 6: 12 ảnh mẫu
fig, axes = plt.subplots(3, 4, figsize=(12, 8.2), dpi=300)
for ax, row in zip(axes.flat, df.sample(12, random_state=SEED).itertuples(index=False)):
    im = Image.open(row.abs_path).convert("RGB")
    ax.imshow(im); ax.set_title(f"{row.class_name}\n({im.size[0]}×{im.size[1]})", fontsize=8.5); ax.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig06_sample_birds.png"), dpi=300); plt.close()

# Hình 7: 3 cặp loài ngoại hình gần giống nhau
similar_pairs = [
    ("Black billed Cuckoo", "Yellow billed Cuckoo"),
    ("Arctic Tern", "Common Tern"),
    ("Chipping Sparrow", "Field Sparrow"),
]
fig, axes = plt.subplots(3, 2, figsize=(9, 9.5), dpi=300)
for r_i, (s1, s2) in enumerate(similar_pairs):
    for c_i, sp in enumerate([s1, s2]):
        sub = df[df["class_name"].str.lower() == sp.lower()]
        row = sub.iloc[0] if len(sub) > 0 else df.iloc[r_i * 2 + c_i]
        axes[r_i, c_i].imshow(Image.open(row["abs_path"]).convert("RGB"))
        axes[r_i, c_i].set_title(f"Cặp {r_i+1}: {row['class_name']}", fontsize=10, fontweight="bold")
        axes[r_i, c_i].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig07_similar_species.png"), dpi=300); plt.close()

# Lưu 8 ảnh mẫu để test Web Demo local
for row in df[df["is_training"] == 0].groupby("label").first().sample(8, random_state=SEED).itertuples():
    shutil.copy2(row.abs_path, os.path.join(SMP_DIR, f"{row.Index:03d}_{row.class_name.replace(' ', '_')}.jpg"))

# 4. Dataset, Transforms & Chia tập chuẩn + Few-Shot (100/50/50)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])

class CUBDataset(Dataset):
    def __init__(self, sub_df, tf=None, use_bbox=False, remap=False):
        self.df = sub_df.reset_index(drop=True); self.tf = tf; self.use_bbox = use_bbox
        raw = self.df["label"].tolist()
        if remap:
            mp = {c: i for i, c in enumerate(sorted(set(raw)))}
            self.labels = [mp[c] for c in raw]
        else:
            self.labels = raw
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        im = Image.open(r["abs_path"]).convert("RGB")
        if self.use_bbox:
            W, H = im.size
            x1, y1 = max(0, int(r["bx"] - 0.05*r["bw"])), max(0, int(r["by"] - 0.05*r["bh"]))
            x2, y2 = min(W, int(r["bx"] + 1.05*r["bw"])), min(H, int(r["by"] + 1.05*r["bh"]))
            if x2 > x1 and y2 > y1: im = im.crop((x1, y1, x2, y2))
        return (self.tf(im) if self.tf else im), int(self.labels[i])

class EpisodicSampler(Sampler):
    def __init__(self, labels, n_way=5, k_shot=5, q_query=15, n_ep=100, seed=None):
        self.n_way, self.k_shot, self.q_query, self.n_ep, self.seed = n_way, k_shot, q_query, n_ep, seed
        self.c2i = {}
        for i, l in enumerate(labels): self.c2i.setdefault(l, []).append(i)
        self.cls = sorted([c for c, v in self.c2i.items() if len(v) >= k_shot + q_query])
    def __len__(self): return self.n_ep
    def __iter__(self):
        rng = np.random.default_rng(self.seed) if self.seed is not None else np.random.default_rng()
        for _ in range(self.n_ep):
            batch = []
            for c in rng.choice(self.cls, self.n_way, replace=False):
                batch.extend(rng.choice(self.c2i[c], self.k_shot + self.q_query, replace=False).tolist())
            yield batch

df_std_tr_full = df[df["is_training"] == 1].reset_index(drop=True)
df_std_te      = df[df["is_training"] == 0].reset_index(drop=True)
tr_i, va_i = next(StratifiedShuffleSplit(1, test_size=0.10, random_state=SEED).split(df_std_tr_full, df_std_tr_full["label"]))
df_std_tr, df_std_va = df_std_tr_full.iloc[tr_i].reset_index(drop=True), df_std_tr_full.iloc[va_i].reset_index(drop=True)

perm = np.random.default_rng(SEED).permutation(200).tolist()
FSL_TR_CLS, FSL_VA_CLS, FSL_TE_CLS = sorted(perm[:100]), sorted(perm[100:150]), sorted(perm[150:])
assert len(set(FSL_TR_CLS) & set(FSL_TE_CLS)) == 0
df_fsl_tr = df[df["label"].isin(FSL_TR_CLS)].reset_index(drop=True)
df_fsl_va = df[df["label"].isin(FSL_VA_CLS)].reset_index(drop=True)
df_fsl_te = df[df["label"].isin(FSL_TE_CLS)].reset_index(drop=True)
EDA["fsl_split_images"] = {"meta_train": len(df_fsl_tr), "meta_val": len(df_fsl_va), "meta_test": len(df_fsl_te)}

# 5. Mô hình & Hàm đánh giá chuẩn
class ResNetBaseline(nn.Module):
    def __init__(self, num_classes=200):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        d = net.fc.in_features; net.fc = nn.Identity()
        self.backbone = net
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, num_classes))
    def extract_features(self, x): return self.backbone(x)
    def forward(self, x): return self.classifier(self.backbone(x))

class ProtoNet(nn.Module):
    def __init__(self):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        net.fc = nn.Identity(); self.encoder = net
    def extract_features(self, x): return self.encoder(x)
    def forward_ep(self, x, n_way=5, k_shot=5, q_query=15):
        f = self.encoder(x).view(n_way, k_shot + q_query, -1)
        protos = f[:, :k_shot].mean(1)
        qry = f[:, k_shot:].reshape(n_way * q_query, -1)
        logits = -torch.cdist(qry, protos, p=2.0).pow(2)
        targets = torch.arange(n_way, device=x.device).repeat_interleave(q_query)
        return logits, targets

class DINOv2Extractor(nn.Module):
    def __init__(self, name="facebook/dinov2-small", pooling="cls"):
        super().__init__()
        self.pooling = pooling
        self.backbone = AutoModel.from_pretrained(name).eval()
        for p in self.backbone.parameters(): p.requires_grad = False
    @torch.no_grad()
    def forward(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1) if self.pooling == "cls_mean_patch" else h[:, 0]

def compute_protos(feats, labels, n_cls, l2=True):
    f = F.normalize(feats, p=2, dim=-1) if l2 else feats
    p = torch.stack([f[labels == c].mean(0) for c in range(n_cls)])
    return F.normalize(p, p=2, dim=-1) if l2 else p

def proto_probs(q, p, metric="cosine", l2=True, tau=0.07):
    qn, pn = (F.normalize(q, p=2, dim=-1), F.normalize(p, p=2, dim=-1)) if l2 else (q, p)
    logits = (torch.matmul(qn, pn.T) / tau) if metric == "cosine" else -torch.cdist(qn, pn, p=2.0).pow(2)
    return F.softmax(logits, dim=-1)

def std_metrics(y_true, probs):
    yp = np.argmax(probs, 1)
    t1 = accuracy_score(y_true, yp) * 100
    t5 = np.mean([y_true[i] in np.argsort(probs[i])[-5:] for i in range(len(y_true))]) * 100
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, yp, average="macro", zero_division=0)
    return {"top1_acc": round(float(t1), 2), "top5_acc": round(float(t5), 2),
            "macro_precision": round(float(pr*100), 2), "macro_recall": round(float(rc*100), 2), "macro_f1": round(float(f1*100), 2)}

def make_episodes(lbls, n_way=5, k_shot=5, q=15, n_ep=600, seed=42):
    rng = np.random.default_rng(seed)
    cls = sorted(np.unique(lbls).tolist())
    c2i = {c: np.where(lbls == c)[0] for c in cls}
    eps = []
    for _ in range(n_ep):
        si, sy, qi, qy = [], [], [], []
        for lc, c in enumerate(rng.choice(cls, n_way, replace=False)):
            p = rng.choice(c2i[c], k_shot + q, replace=False)
            si.extend(p[:k_shot]); sy.extend([lc]*k_shot); qi.extend(p[k_shot:]); qy.extend([lc]*q)
        eps.append((np.array(si), np.array(sy), np.array(qi), np.array(qy)))
    return eps

def eval_fs_proto(embs, eps, metric="cosine", l2=True, tau=0.07):
    accs = []
    for si, sy, qi, qy in eps:
        pr = compute_protos(embs[si], torch.from_numpy(sy), 5, l2=l2)
        pb = proto_probs(embs[qi], pr, metric=metric, l2=l2, tau=tau)
        accs.append((pb.argmax(1).numpy() == qy).mean() * 100.0)
    m, s = float(np.mean(accs)), float(np.std(accs, ddof=1))
    return {"mean_acc": round(m, 2), "std": round(s, 2), "ci95": round(1.96*s/np.sqrt(len(accs)), 2)}

def eval_fs_linear(embs, eps):
    X = F.normalize(embs, p=2, dim=-1).numpy()
    accs = []
    for si, sy, qi, qy in eps:
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(X[si], sy)
        accs.append((clf.predict(X[qi]) == qy).mean() * 100.0)
    m, s = float(np.mean(accs)), float(np.std(accs, ddof=1))
    return {"mean_acc": round(m, 2), "std": round(s, 2), "ci95": round(1.96*s/np.sqrt(len(accs)), 2)}

@torch.no_grad()
def extract_all(model, loader, is_res=False):
    model.eval(); fs = []
    for x, _ in tqdm(loader, leave=False):
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            f = model.extract_features(x.to(DEVICE, non_blocking=True)) if is_res else model(x.to(DEVICE, non_blocking=True))
        fs.append(f.float().cpu())
    return torch.cat(fs, 0)

@torch.no_grad()
def bench_ms(fn):
    x = torch.randn(1, 3, 224, 224, device=DEVICE)
    for _ in range(10): _ = fn(x)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40): _ = fn(x)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / 40, 2)

def reset_vram():
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def peak_vram_gb():
    return round(torch.cuda.max_memory_allocated() / (1024**3), 2) if DEVICE.type == "cuda" else 0.0

fsl_te_ds = CUBDataset(df_fsl_te, eval_tf)
fsl_te_ld = DataLoader(fsl_te_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)
fsl_te_y  = np.array(fsl_te_ds.labels)
EP1 = make_episodes(fsl_te_y, 5, 1, 15, CFG["eval_episodes"], SEED)
EP5 = make_episodes(fsl_te_y, 5, 5, 15, CFG["eval_episodes"], SEED)

# 6. Nhánh 1 — Huấn luyện ResNet-18 Baseline
def train_resnet(tr_df, va_df, n_cls, epochs, save_p, remap=False):
    reset_vram()
    tr_ld = DataLoader(CUBDataset(tr_df, train_tf, remap=remap), batch_size=CFG["batch_size"], shuffle=True, num_workers=2, pin_memory=True)
    va_ld = DataLoader(CUBDataset(va_df, eval_tf, remap=remap), batch_size=CFG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)
    m = ResNetBaseline(n_cls).to(DEVICE)
    opt = torch.optim.AdamW([{"params": m.backbone.parameters(), "lr": 1e-4}, {"params": m.classifier.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    best, hist, t0 = 0.0, {"tl": [], "ta": [], "vl": [], "va": []}, time.time()
    for ep in range(1, epochs + 1):
        m.train(); tl = tc = tt = 0
        for x, y in tr_ld:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True); opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                out = m(x); loss = crit(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item()*len(y); tc += (out.argmax(1)==y).sum().item(); tt += len(y)
        sch.step(); m.eval(); vl = vc = vt = 0
        with torch.no_grad():
            for x, y in va_ld:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True); out = m(x)
                vl += crit(out, y).item()*len(y); vc += (out.argmax(1)==y).sum().item(); vt += len(y)
        va = 100*vc/vt
        hist["tl"].append(tl/tt); hist["ta"].append(100*tc/tt); hist["vl"].append(vl/vt); hist["va"].append(va)
        if va > best:
            best = va
            torch.save({"arch": "resnet18", "num_classes": n_cls, "model_state_dict": m.state_dict(), "best_val_acc": best}, save_p)
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"[ResNet({n_cls}) Ep {ep:02d}/{epochs}] Train={100*tc/tt:.2f}% | Val={va:.2f}% (Best={best:.2f}%)")
    vram = peak_vram_gb()
    m.load_state_dict(torch.load(save_p, map_location=DEVICE, weights_only=False)["model_state_dict"])
    return m, hist, round(time.time() - t0, 1), vram

print("\n=== NHÁNH 1: RESNET-18 BASELINE ===")
res200_p = os.path.join(CKPT_DIR, "resnet_baseline_best.pth")
res200, h_res, t_res200, vram_res200 = train_resnet(df_std_tr, df_std_va, 200, CFG["resnet_200_epochs"], res200_p)
std_te_ld = DataLoader(CUBDataset(df_std_te, eval_tf), batch_size=CFG["batch_size"], shuffle=False, num_workers=2)
res200.eval(); pb_l, yt_l = [], []
with torch.no_grad():
    for x, y in std_te_ld:
        pb_l.append(F.softmax(res200(x.to(DEVICE)), -1).cpu().numpy()); yt_l.append(y.numpy())
RES200_M = std_metrics(np.concatenate(yt_l), np.concatenate(pb_l))
ms_res200 = bench_ms(res200)
print("ResNet-18 (200 lớp):", RES200_M)

fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=300)
ax[0].plot(h_res["tl"], label="Train"); ax[0].plot(h_res["vl"], label="Val"); ax[0].set_title("ResNet-18 Loss"); ax[0].legend()
ax[1].plot(h_res["ta"], label="Train"); ax[1].plot(h_res["va"], label="Val"); ax[1].set_title("ResNet-18 Accuracy (%)"); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig12_resnet_curves.png"), dpi=300); plt.close()
del res200; reset_vram()

f_tr_i, f_va_i = next(StratifiedShuffleSplit(1, test_size=0.10, random_state=SEED).split(df_fsl_tr, df_fsl_tr["label"]))
res_fsl, _, _, _ = train_resnet(df_fsl_tr.iloc[f_tr_i], df_fsl_tr.iloc[f_va_i], 100, CFG["resnet_fsl_epochs"], os.path.join(CKPT_DIR, "resnet_fsl_best.pth"), remap=True)
res_fsl_emb = extract_all(res_fsl, fsl_te_ld, is_res=True)
RES_FS1 = eval_fs_proto(res_fsl_emb, EP1, "cosine", True)
RES_FS5 = eval_fs_proto(res_fsl_emb, EP5, "cosine", True)
print("ResNet-18 Few-Shot:", "1-shot=", RES_FS1, "| 5-shot=", RES_FS5)
del res_fsl; reset_vram()

# 7. Nhánh 2 — Prototypical Network (ResNet-18)
print("\n=== NHÁNH 2: PROTOTYPICAL NETWORK ===")
fsl_tr_ds, fsl_va_ds = CUBDataset(df_fsl_tr, train_tf, remap=True), CUBDataset(df_fsl_va, eval_tf, remap=True)
p_tr_ld = DataLoader(fsl_tr_ds, batch_sampler=EpisodicSampler(fsl_tr_ds.labels, 5, 5, 15, CFG["proto_train_ep"]), num_workers=2)
p_va_ld = DataLoader(fsl_va_ds, batch_sampler=EpisodicSampler(fsl_va_ds.labels, 5, 5, 15, CFG["proto_val_ep"], SEED), num_workers=2)
pnet = ProtoNet().to(DEVICE)
opt_p = torch.optim.AdamW(pnet.parameters(), lr=1e-4, weight_decay=1e-4)
sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=CFG["protonet_epochs"])
sc_p  = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
proto_p, best_p, t_p0 = os.path.join(CKPT_DIR, "protonet_best.pth"), 0.0, time.time()
for ep in range(1, CFG["protonet_epochs"] + 1):
    pnet.train(); tr_a = []
    for x, _ in p_tr_ld:
        opt_p.zero_grad()
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            lg, tg = pnet.forward_ep(x.to(DEVICE, non_blocking=True)); loss = F.cross_entropy(lg, tg)
        sc_p.scale(loss).backward(); sc_p.step(opt_p); sc_p.update()
        tr_a.append((lg.argmax(1) == tg).float().mean().item() * 100)
    sch_p.step(); pnet.eval(); va_a = []
    with torch.no_grad():
        for x, _ in p_va_ld:
            lg, tg = pnet.forward_ep(x.to(DEVICE, non_blocking=True)); va_a.append((lg.argmax(1) == tg).float().mean().item() * 100)
    va = float(np.mean(va_a))
    if va > best_p:
        best_p = va; torch.save({"arch": "resnet18", "model_state_dict": pnet.state_dict()}, proto_p)
    if ep % 5 == 0 or ep == 1 or ep == CFG["protonet_epochs"]:
        print(f"[ProtoNet Ep {ep:02d}/{CFG['protonet_epochs']}] Train={np.mean(tr_a):.2f}% | Val={va:.2f}% (Best={best_p:.2f}%)")
t_proto, vram_proto = round(time.time() - t_p0, 1), peak_vram_gb()
pnet.load_state_dict(torch.load(proto_p, map_location=DEVICE, weights_only=False)["model_state_dict"])
ms_proto = bench_ms(pnet.extract_features)
pnet_emb = extract_all(pnet, fsl_te_ld, is_res=True)
PROTO_FS1 = eval_fs_proto(pnet_emb, EP1, "euclidean", False)
PROTO_FS5 = eval_fs_proto(pnet_emb, EP5, "euclidean", False)
print("ProtoNet Few-Shot:", "1-shot=", PROTO_FS1, "| 5-shot=", PROTO_FS5)
del pnet; reset_vram()

# 8. Nhánh 3 & 4 — DINOv2 (Linear & Prototype) + Ablation Study
print("\n=== NHÁNH 3 & 4: DINOv2 + LINEAR / PROTOTYPE + ABLATION ===")
tr_mask = (df["is_training"].values == 1); te_mask = (df["is_training"].values == 0)
all_y   = df["label"].values; fsl_mask = df["label"].isin(FSL_TE_CLS).values

def eval_dinov2(name, pooling="cls", use_bbox=False):
    reset_vram()
    ld = DataLoader(CUBDataset(df, eval_tf, use_bbox=use_bbox), batch_size=CFG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)
    ext = DINOv2Extractor(name, pooling).to(DEVICE)
    t0 = time.time(); embs = extract_all(ext, ld); sec = round(time.time() - t0, 1)
    vram = peak_vram_gb(); ms = bench_ms(ext)
    del ext; reset_vram()

    tr_e, te_e, tr_y, te_y = embs[tr_mask], embs[te_mask], torch.from_numpy(all_y[tr_mask]), all_y[te_mask]
    p200 = compute_protos(tr_e, tr_y, 200, l2=True)
    pb_p200 = proto_probs(te_e, p200, "cosine", True, CFG["temperature"]).numpy()
    m_p200  = std_metrics(te_y, pb_p200)
    clf = LogisticRegression(C=10.0, max_iter=500, random_state=SEED).fit(F.normalize(tr_e, p=2, dim=-1).numpy(), tr_y.numpy())
    m_l200 = std_metrics(te_y, clf.predict_proba(F.normalize(te_e, p=2, dim=-1).numpy()))
    fe = embs[fsl_mask]
    p200_e = compute_protos(tr_e, tr_y, 200, l2=False)
    m_euc200 = std_metrics(te_y, proto_probs(te_e, p200_e, "euclidean", False).numpy())
    return {
        "name": name, "pooling": pooling, "sec": sec, "vram": vram, "ms": ms, "p200": p200, "embs": embs, "pb_p200": pb_p200,
        "std_proto": m_p200, "std_linear": m_l200, "std_euc": m_euc200,
        "fs1_proto": eval_fs_proto(fe, EP1, "cosine", True, CFG["temperature"]),
        "fs5_proto": eval_fs_proto(fe, EP5, "cosine", True, CFG["temperature"]),
        "fs1_lin": eval_fs_linear(fe, EP1), "fs5_lin": eval_fs_linear(fe, EP5),
        "fs1_euc": eval_fs_proto(fe, EP1, "euclidean", False), "fs5_euc": eval_fs_proto(fe, EP5, "euclidean", False),
    }

D_S  = eval_dinov2("facebook/dinov2-small", "cls", False)
print("DINOv2-Small:", "200cls=", D_S["std_proto"], "| 1s=", D_S["fs1_proto"], "| 5s=", D_S["fs5_proto"])
D_SP = eval_dinov2("facebook/dinov2-small", "cls_mean_patch", False)
D_B  = eval_dinov2("facebook/dinov2-base", "cls", False) if CFG["run_dinov2_base"] else None
if D_B: print("DINOv2-Base: ", "200cls=", D_B["std_proto"], "| 1s=", D_B["fs1_proto"], "| 5s=", D_B["fs5_proto"])
D_BB = eval_dinov2("facebook/dinov2-small", "cls", True) if CFG["run_bbox_ablation"] else None
BEST = D_B if D_B else D_S

proto_best_p = os.path.join(CKPT_DIR, "dinov2_cub_prototypes.pt")
proto_sm_p   = os.path.join(CKPT_DIR, "dinov2_small_cub_prototypes.pt")
torch.save({"model_name": BEST["name"], "pooling": "cls", "temperature": CFG["temperature"],
            "prototypes": BEST["p200"], "preprocess": {"image_size": 224, "mean": MEAN, "std": STD},
            "class_mapping": CLASS_MAP}, proto_best_p)
torch.save({"model_name": D_S["name"], "pooling": "cls", "temperature": CFG["temperature"],
            "prototypes": D_S["p200"], "preprocess": {"image_size": 224, "mean": MEAN, "std": STD},
            "class_mapping": CLASS_MAP}, proto_sm_p)

# 9. Xuất biểu đồ cho Chương 6 & Phụ lục (Hình 14, 15, 16, 21)
names = ["ResNet-18\nBaseline", "ProtoNet\n(ResNet-18)", "DINOv2\n+ Linear", "DINOv2\n+ Prototype"]
a1 = [RES_FS1["mean_acc"], PROTO_FS1["mean_acc"], BEST["fs1_lin"]["mean_acc"], BEST["fs1_proto"]["mean_acc"]]
c1 = [RES_FS1["ci95"],     PROTO_FS1["ci95"],     BEST["fs1_lin"]["ci95"],     BEST["fs1_proto"]["ci95"]]
a5 = [RES_FS5["mean_acc"], PROTO_FS5["mean_acc"], BEST["fs5_lin"]["mean_acc"], BEST["fs5_proto"]["mean_acc"]]
c5 = [RES_FS5["ci95"],     PROTO_FS5["ci95"],     BEST["fs5_lin"]["ci95"],     BEST["fs5_proto"]["ci95"]]
x = np.arange(4); fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
b1 = ax.bar(x - 0.18, a1, 0.35, yerr=c1, capsize=5, label="5-way 1-shot (±95% CI)", color="#2B5B84")
b2 = ax.bar(x + 0.18, a5, 0.35, yerr=c5, capsize=5, label="5-way 5-shot (±95% CI)", color="#1B7A78")
for bars in (b1, b2):
    for bar in bars: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.2, f"{bar.get_height():.2f}%", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)"); ax.legend(); ax.grid(axis="y", ls="--", alpha=0.4)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig14_model_comparison.png"), dpi=300); plt.close()

yt200, yp200 = all_y[te_mask], np.argmax(BEST["pb_p200"], 1)
cm = confusion_matrix(yt200, yp200, labels=list(range(200)))
top15 = np.argsort(cm.sum(1) - np.diag(cm))[::-1][:15]
fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
sns.heatmap(cm[np.ix_(top15, top15)], annot=True, fmt="d", cmap="Blues",
            xticklabels=[CLASS_MAP[int(c)] for c in top15], yticklabels=[CLASS_MAP[int(c)] for c in top15], ax=ax)
plt.xticks(rotation=45, ha="right", fontsize=8.5); plt.yticks(fontsize=8.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig15_confusion_matrix_top15.png"), dpi=300); plt.close()

for tag, idxs, color in [("fig16a_correct_predictions.png", np.where(yp200==yt200)[0], "#166534"),
                         ("fig16b_error_predictions.png",   np.where(yp200!=yt200)[0], "#991B1B")]:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), dpi=300)
    for ax, idx in zip(axes.flat, np.random.default_rng(SEED).choice(idxs, min(6, len(idxs)), replace=False)):
        r = df_std_te.iloc[idx]
        ax.imshow(Image.open(r["abs_path"]).convert("RGB"))
        ax.set_title(f"Thật: {r['class_name']}\nDự đoán: {CLASS_MAP[int(yp200[idx])]} ({BEST['pb_p200'][idx, yp200[idx]]*100:.1f}%)", fontsize=8.5, color=color)
        ax.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, tag), dpi=300); plt.close()

vis_m = np.isin(fsl_te_y, FSL_TE_CLS[:15])
t_res = TSNE(2, random_state=SEED, perplexity=30).fit_transform(F.normalize(res_fsl_emb[vis_m], p=2, dim=-1).numpy())
t_din = TSNE(2, random_state=SEED, perplexity=30).fit_transform(F.normalize(BEST["embs"][fsl_mask][vis_m], p=2, dim=-1).numpy())
fig, ax = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
ax[0].scatter(t_res[:,0], t_res[:,1], c=fsl_te_y[vis_m], cmap="tab20", s=16); ax[0].set_title("t-SNE: ResNet-18 Baseline")
ax[1].scatter(t_din[:,0], t_din[:,1], c=fsl_te_y[vis_m], cmap="tab20", s=16); ax[1].set_title(f"t-SNE: {BEST['name']}")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig21_tsne_embeddings.png"), dpi=300); plt.close()

# 10. Lưu metrics_summary.json & Nén ZIP tải về máy
SUMMARY = {
    "env": ENV_INFO, "eda": EDA,
    "std_200": {"resnet18": RES200_M, "dinov2_s_lin": D_S["std_linear"], "dinov2_s_proto": D_S["std_proto"],
                "dinov2_b_lin": D_B["std_linear"] if D_B else None, "dinov2_b_proto": D_B["std_proto"] if D_B else None},
    "fs_1shot": {"resnet18": RES_FS1, "protonet": PROTO_FS1, "dinov2_s_lin": D_S["fs1_lin"], "dinov2_s_proto": D_S["fs1_proto"],
                 "dinov2_b_lin": D_B["fs1_lin"] if D_B else None, "dinov2_b_proto": D_B["fs1_proto"] if D_B else None},
    "fs_5shot": {"resnet18": RES_FS5, "protonet": PROTO_FS5, "dinov2_s_lin": D_S["fs5_lin"], "dinov2_s_proto": D_S["fs5_proto"],
                 "dinov2_b_lin": D_B["fs5_lin"] if D_B else None, "dinov2_b_proto": D_B["fs5_proto"] if D_B else None},
    "ablation": {"euclid_no_l2": {"200": D_S["std_euc"]["top1_acc"], "1s": D_S["fs1_euc"], "5s": D_S["fs5_euc"]},
                 "cosine_l2":    {"200": D_S["std_proto"]["top1_acc"], "1s": D_S["fs1_proto"], "5s": D_S["fs5_proto"]},
                 "cls_patch":    {"200": D_SP["std_proto"]["top1_acc"], "1s": D_SP["fs1_proto"], "5s": D_SP["fs5_proto"]},
                 "bbox_crop":    {"200": D_BB["std_proto"]["top1_acc"], "1s": D_BB["fs1_proto"], "5s": D_BB["fs5_proto"]} if D_BB else None},
    "resources": {
        "resnet18": {"train_sec": t_res200, "vram_gb": vram_res200, "ms": ms_res200, "ckpt_mb": round(os.path.getsize(res200_p)/(1024**2), 2)},
        "protonet": {"train_sec": t_proto,  "vram_gb": vram_proto,  "ms": ms_proto,  "ckpt_mb": round(os.path.getsize(proto_p)/(1024**2), 2)},
        "dinov2_s": {"extract_sec": D_S["sec"], "vram_gb": D_S["vram"], "ms": D_S["ms"], "ckpt_mb": round(os.path.getsize(proto_sm_p)/(1024**2), 2)},
        "dinov2_b": {"extract_sec": D_B["sec"], "vram_gb": D_B["vram"], "ms": D_B["ms"], "ckpt_mb": round(os.path.getsize(proto_best_p)/(1024**2), 2)} if D_B else None,
    },
}
with open(os.path.join(RES_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(SUMMARY, f, ensure_ascii=False, indent=2)
print("\n=== TỔNG HỢP KẾT QUẢ ===")
print(json.dumps(SUMMARY, indent=2, ensure_ascii=False))

zip_path = shutil.make_archive("/content/cub200_artifacts_for_report_and_web", "zip", BASE_DIR)
print("\nHOÀN TẤT! File tải về:", zip_path)
try:
    from google.colab import files
    files.download(zip_path)
except Exception:
    print("Tải file thủ công từ cột Files bên trái Colab:", zip_path)
