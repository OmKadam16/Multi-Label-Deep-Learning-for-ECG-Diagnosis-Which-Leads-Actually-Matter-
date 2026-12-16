# Paste this whole file into ONE new cell at the end of your Colab notebook and run it.
# It only reads your saved files. It does not retrain or change the CNN.
import os, ast, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier

if not os.path.exists('/content/drive/MyDrive') and 'ECG_DATA_DIR' not in os.environ:
    from google.colab import drive; drive.mount('/content/drive')
D = os.environ.get('ECG_DATA_DIR', '/content/drive/MyDrive/ecg_project/data')
CLASSES = ['CD', 'HYP', 'MI', 'NORM', 'STTC']
LEADS = ['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']

df = pd.read_csv(os.path.join(D, 'ptbxl_database.csv'), index_col='ecg_id')
scp = pd.read_csv(os.path.join(D, 'scp_statements.csv'), index_col=0)
scp = scp[scp['diagnostic'] == 1]
sup = df['scp_codes'].apply(ast.literal_eval).apply(
    lambda d: {scp.loc[c, 'diagnostic_class'] for c in d if c in scp.index})
df, sup = df[sup.apply(len) > 0], sup[sup.apply(len) > 0]
X = np.load(os.path.join(D, 'X_processed.npy'))
Y = np.load(os.path.join(D, 'Y_labels.npy'))
assert (np.array([[int(c in s) for c in CLASSES] for s in sup]) == Y).all(), 'row order differs'

fold = df['strat_fold'].values
M = {'train': fold <= 8, 'val': fold == 9, 'test': fold == 10}
out = {'missing': {'nan_or_inf_values_in_signals': int((~np.isfinite(X)).sum()),
                   'missing_age': int(df.age.isna().sum()), 'missing_sex': int(df.sex.isna().sum())},
       'splits': {}}
for n, m in M.items():
    a = df.age[m]; known = a[a <= 89]
    out['splits'][n] = {
        'records': int(m.sum()), 'patients': int(df.patient_id[m].nunique()),
        'female_pct': round(100 * float((df.sex[m] == 1).mean()), 1),
        'age_median': float(a.median()), 'age_q1': float(a.quantile(.25)), 'age_q3': float(a.quantile(.75)),
        'age_min': float(known.min()), 'records_age_over_89': int((a > 89).sum()),
        'class_counts': dict(zip(CLASSES, map(int, Y[m].sum(0))))}

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        for i, (a, b, k) in enumerate([(12,32,7),(32,64,5),(64,128,5),(128,256,3)], 1):
            setattr(s, f'conv{i}', nn.Conv1d(a, b, k, padding=k // 2))
            setattr(s, f'bn{i}', nn.BatchNorm1d(b))
        s.fc = nn.Linear(256, 5)
    def forward(s, x):
        for i in range(1, 5):
            x = F.max_pool1d(F.relu(getattr(s, f'bn{i}')(getattr(s, f'conv{i}')(x))), 2)
        return s.fc(x.mean(-1))

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
net = Net().to(dev).eval()
net.load_state_dict(torch.load(os.path.join(D, 'best_model.pt'), map_location=dev))
Xt, Yt = X[M['test']], Y[M['test']]

@torch.no_grad()
def predict(zero=None):
    p = []
    for i in range(0, len(Xt), 256):
        x = torch.tensor(Xt[i:i+256], dtype=torch.float32).permute(0, 2, 1).to(dev)
        if zero is not None: x[:, zero] = 0
        p.append(torch.sigmoid(net(x)).cpu().numpy())
    return np.concatenate(p)

P = predict()
abl = [predict(i) for i in range(12)]

def feats(A):
    return np.stack([A.mean(1), A.std(1), A.min(1), A.max(1),
                     np.percentile(A, 25, 1), np.percentile(A, 75, 1)], 2).reshape(len(A), -1)
xgb = MultiOutputClassifier(XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                          eval_metric='logloss', random_state=42))
xgb.fit(feats(X[M['train']]), Y[M['train']])
B = np.stack([e.predict_proba(feats(Xt))[:, 1] for e in xgb.estimators_], 1)

auc = lambda y, p: roc_auc_score(y, p, average='macro')
f1 = lambda y, p: f1_score(y, p > 0.5, average='macro', zero_division=0)

def metrics(i):
    y, p, b = Yt[i], P[i], B[i]
    full = auc(y, p)
    r = {'cnn_auroc': full, 'cnn_f1': f1(y, p), 'xgb_auroc': auc(y, b), 'xgb_f1': f1(y, b)}
    r['auroc_diff'] = full - r['xgb_auroc']; r['f1_diff'] = r['cnn_f1'] - r['xgb_f1']
    for k, c in enumerate(CLASSES): r['auroc_' + c] = roc_auc_score(y[:, k], p[:, k])
    for l, q in zip(LEADS, abl): r['drop_' + l] = full - auc(y, q[i])
    r['drop_V1_minus_V6'] = r['drop_V1'] - r['drop_V6']
    return r

# 95% intervals: bootstrap over patients, 1000 resamples
pid = df.patient_id[M['test']].values
groups = [np.where(pid == u)[0] for u in np.unique(pid)]
rng = np.random.default_rng(0)
boot = [metrics(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
        for _ in range(1000)]
point = metrics(np.arange(len(Yt)))
out['estimate_and_95ci'] = {k: [round(float(v), 4)] +
    [round(float(q), 4) for q in np.percentile([b[k] for b in boot], [2.5, 97.5])] for k, v in point.items()}

def calib(prob):
    return {c: {'brier': round(float(brier_score_loss(Yt[:, k], prob[:, k])), 4),
                'mean_predicted': round(float(prob[:, k].mean()), 4),
                'observed': round(float(Yt[:, k].mean()), 4)} for k, c in enumerate(CLASSES)}
out['calibration'] = {'cnn': calib(P), 'xgb': calib(B)}

sex, age = df.sex[M['test']].values, df.age[M['test']].values
out['subgroups'] = {}
for n, m in {'male': sex == 0, 'female': sex == 1, 'age_under_50': age < 50,
             'age_50_to_69': (age >= 50) & (age < 70), 'age_70_plus': age >= 70}.items():
    out['subgroups'][n] = {'records': int(m.sum()), 'class_counts': dict(zip(CLASSES, map(int, Yt[m].sum(0)))),
        'cnn_macro_auroc': round(float(auc(Yt[m], P[m])), 4), 'cnn_macro_f1': round(float(f1(Yt[m], P[m])), 4)}

json.dump(out, open(os.path.join(D, 'extra_stats.json'), 'w'), indent=1)
print(json.dumps(out, separators=(',', ':')))
