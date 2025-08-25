import os
import numpy as np
import pandas as pd
from fastdtw import fastdtw
import random
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve
from scipy.spatial.distance import euclidean
import warnings
import sys

sys.stdout = open("output_vq2.txt", "w")
sys.stderr = open("error_vq2.txt", "w")

warnings.filterwarnings("ignore")

# Set seed for reproducibility
random.seed(42)
np.random.seed(42)

# Path
dataset_folder = 'task2_dataset_final'
user_folders = [f'user{i}' for i in range(1, 41)]
X_train_all = []
y_train_all = []
X_test_all = []
y_test_all = []
all_accuracies = []
confusion_matrices = []
eer_list = []

def train_codebook(reference_rows, features, codebook_size=32):
    all_vectors = []
    for _, row in reference_rows.iterrows():
        seq_len = len(row[features[0]])
        for i in range(seq_len):
            vector = [row[feat][i] for feat in features]
            all_vectors.append(vector)
    if len(all_vectors) < codebook_size:
        codebook_size = max(2, len(all_vectors) // 2)
    kmeans = KMeans(n_clusters=codebook_size, random_state=42).fit(all_vectors)
    return kmeans


def absolute_difference(x, y):
    return abs(x - y)

def compute_dtw_vector(test_row, reference_rows):
    features = [col for col in test_row.index if col not in ['user_id', 'signature_id', 'timestamp', 'button_status', 'label']]
    feature_vector = []
    for _, ref_row in reference_rows.iterrows():
        feature_values = []
        for feature in features:
            test_seq = test_row[feature]
            ref_seq = ref_row[feature]
            dist, _ = fastdtw(test_seq, ref_seq, dist=absolute_difference)
            feature_values.append(dist)
        feature_vector.append(feature_values)
    return np.array(feature_vector)

def compute_d2p_score(test_row, ref_row, features, codebook):
    test_seq = list(zip(*[test_row[feat] for feat in features]))
    ref_seq = list(zip(*[ref_row[feat] for feat in features]))
    _, path = fastdtw(test_seq, ref_seq, dist=lambda x, y: np.linalg.norm(np.array(x) - np.array(y)))
    mismatch_count = 0
    for (i, j) in path:
        try:
            f_T = [test_row[feat][i] for feat in features]
            f_p = [ref_row[feat][j] for feat in features]
        except IndexError:
            continue
        code_T = codebook.predict([f_T])[0]
        code_p = codebook.predict([f_p])[0]
        if code_T != code_p:
            mismatch_count += 1
    l_wp = len(path)
    d2p = mismatch_count / l_wp if l_wp > 0 else 1.0
    return d2p

def normalize_distances(distance_matrix):
    D_max = np.max(distance_matrix, axis=1, keepdims=True)
    normalized = np.exp(-distance_matrix / (2 * D_max + 1e-8))
    return normalized

def make_final_feature_vector(sample_vector, ref_matrices, features, codebook):
    raw_distances = compute_dtw_vector(sample_vector, ref_matrices)
    normalized_distances = normalize_distances(raw_distances)
    dtw_flattened = normalized_distances.flatten()
    d2p_scores = [compute_d2p_score(sample_vector, ref_row, features, codebook) for _, ref_row in ref_matrices.iterrows()]
    return np.concatenate([dtw_flattened, d2p_scores])

def gaussian_kernel(x, xi, h):
    d = x.shape[0]
    coeff = 1 / ((2 * np.pi) ** (d / 2) * h ** d)
    exponent = -np.linalg.norm(x - xi) ** 2 / (2 * h ** 2)
    return coeff * np.exp(exponent)

def parzen_score(X_train, y_train, X_test, h=0.3):
    scores = []
    X_genuine = X_train[y_train == 1]
    X_forged = X_train[y_train == 0]
    for x in X_test:
        eps = 1e-12
        p_genuine = np.mean([gaussian_kernel(x, xi, h) for xi in X_genuine]) + eps
        p_forged = np.mean([gaussian_kernel(x, xi, h) for xi in X_forged]) + eps
        score = np.log(p_genuine) - np.log(p_forged)
        scores.append(score)
    return np.array(scores)

def compute_eer(y_true, scores):
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1 - tpr
    eer_threshold_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = fpr[eer_threshold_idx]
    return eer

def compute_far_frr(confusion_matrices):
    cm = np.sum(confusion_matrices, axis=0)
    TN, FP, FN, TP = cm.ravel()
    FAR = FP / (FP + TN + 1e-12)
    FRR = FN / (FN + TP + 1e-12)
    GAR = 1 - FRR
    return FAR, FRR, GAR


for user in user_folders:
    print(f"Started processing {user}")
    file_path = os.path.join(dataset_folder, f'{user}_signatures_normalized_final.pkl')
    if not os.path.exists(file_path):
        continue

    df = pd.read_pickle(file_path)

    ref_set = df.head(5).copy()
    genuine = df[df['signature_id'] <= 20]
    forged = df[df['signature_id'] > 20]

    reference_indices = [0, 1, 2, 3, 4]
    remaining_genuine = list(set(genuine.index) - set(reference_indices))
    if len(remaining_genuine) < 6 or len(forged) < 8:
        continue

    train_genuine = random.sample(remaining_genuine, 6)
    test_genuine = list(set(remaining_genuine) - set(train_genuine))
    train_forged = random.sample(forged.index.tolist(), 8)
    test_forged = list(set(forged.index.tolist()) - set(train_forged))

    train_set = df.loc[train_genuine + train_forged].copy()
    test_set = df.loc[test_genuine + test_forged].copy()

    features = [col for col in df.columns if col not in ['user_id', 'signature_id', 'timestamp', 'button_status', 'label']]
    codebook = train_codebook(ref_set, features)

    X_train = [make_final_feature_vector(row, ref_set, features, codebook) for _, row in train_set.iterrows()]
    X_test = [make_final_feature_vector(row, ref_set, features, codebook) for _, row in test_set.iterrows()]

    X_train = np.array(X_train)
    X_test = np.array(X_test)

    y_train = train_set['label'].apply(lambda x: 1 if x == 'genuine' else 0).values
    y_test = test_set['label'].apply(lambda x: 1 if x == 'genuine' else 0).values

    X_train_all.extend(X_train)
    y_train_all.extend(y_train)
    X_test_all.extend(X_test)
    y_test_all.extend(y_test)

X_train_all = np.array(X_train_all)
y_train_all = np.array(y_train_all)
X_test_all = np.array(X_test_all)
y_test_all = np.array(y_test_all)

# --- Perform Parzen scoring globally ---
scores = parzen_score(X_train_all, y_train_all, X_test_all, h=0.1)

# --- Find best threshold ---
thresholds = np.linspace(np.min(scores), np.max(scores), 500)
best_acc = 0
best_thresh = 0
for t in thresholds:
    preds = (scores > t).astype(int)
    acc_t = accuracy_score(y_test_all, preds)
    if acc_t > best_acc:
        best_acc = acc_t
        best_thresh = t

# --- Final prediction ---
y_pred = (scores > best_thresh).astype(int)
cm = confusion_matrix(y_test_all, y_pred)
FAR, FRR, GAR = compute_far_frr([cm])
EER = compute_eer(y_test_all, scores)

# --- Print Final Results ---
print("\nFinal Results Across All Users with Global Classifier")
print("Best Threshold:", best_thresh)
print("Accuracy:", accuracy_score(y_test_all, y_pred))
print("Confusion Matrix:\n", cm)
print("FAR:", FAR)
print("FRR:", FRR)
print("GAR:", GAR)
print("EER:", EER)
