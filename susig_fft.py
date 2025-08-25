import numpy as np
import pandas as pd
import os
import random
from numpy.fft import fft
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve
import sys

sys.stdout = open("output_fft.txt", "w")
sys.stderr = open("error_fft.txt", "w")
# --- CONFIGURATION ---
dataset_folder = 'susig_dataset_final'
all_users = [f'user{i}' for i in range(1, 92)]
K = 40  # FFT coefficients to keep
X_train_all = []
y_train_all = []
X_test_all = []
y_test_all = []
# --- METRIC COLLECTION ---
acc = []
confusion_matrices = []
eer_list = []

# --- METRIC HELPERS ---
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def gaussian_kernel(x, xi, h):
    d = x.shape[0]
    coeff = 1 / ((2 * np.pi) ** (d / 2) * h ** d)
    exponent = -np.linalg.norm(x - xi) ** 2 / (2 * h ** 2)
    return coeff * np.exp(exponent)
def parzen_score(X_train, y_train, X_test, h=0.05):
    scores = []
    X_g = X_train[y_train == 1]
    X_f = X_train[y_train == 0]
    for x in X_test:
        eps = 1e-12
        p_g = np.mean([gaussian_kernel(x, xi, h) for xi in X_g]) + eps
        p_f = np.mean([gaussian_kernel(x, xi, h) for xi in X_f]) + eps
        scores.append(np.log(p_g) - np.log(p_f))
    return np.array(scores)

def compute_eer(y_true, scores):
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1 - tpr
    eer_threshold_idx = np.nanargmin(np.abs(fpr - fnr))
    return fpr[eer_threshold_idx]

def compute_far_frr(confusion_matrices):
    cm = np.sum(confusion_matrices, axis=0)
    TN, FP, FN, TP = cm.ravel()
    FAR = FP / (FP + TN + 1e-12)
    FRR = FN / (FN + TP + 1e-12)
    GAR = 1 - FRR
    return FAR, FRR, GAR

# --- MAIN LOOP ---
for user in all_users:
    file_path = os.path.join(dataset_folder, f'{user}_signatures_normalized_final.pkl')
    if not os.path.exists(file_path):
        continue

    print(f"Processing {user}")
    df = pd.read_pickle(file_path)
    label = df['label']
    metadata_cols = ['user_id', 'signature_id', 'timestamp', 'end_pts', 'label']
    features = [col for col in df.columns if col not in metadata_cols]

    # Apply FFT
    def fft_features(row):
        for feature in features:
            signal = row[feature]
            fft_coeffs = fft(signal)
            fft_magnitude = np.abs(fft_coeffs[:K])
            assert len(fft_magnitude) == K, f"FFT length mismatch in {feature}"
            row[feature] = fft_magnitude
        return row

    df = df.apply(fft_features, axis=1)
    df['label'] = label

    # Split into genuine/forged and train/test
    ref_set = df.head(5).copy()
    genuine = df[df['signature_id'] <= 10]
    forged = df[df['signature_id'] > 10]
    reference_indices = [0, 1, 2, 3, 4]

    remaining_genuine = list(set(genuine.index) - set(reference_indices))
    if len(remaining_genuine) < 3 or len(forged) < 4:
        continue

    train_genuine = random.sample(remaining_genuine, 3)
    test_genuine = list(set(remaining_genuine) - set(train_genuine))
    train_forged = random.sample(forged.index.tolist(), 4)
    test_forged = list(set(forged.index.tolist()) - set(train_forged))

    train_indices = train_genuine + train_forged
    test_indices = test_genuine + test_forged

    train_set = df.loc[train_indices].copy()
    test_set = df.loc[test_indices].copy()

    def flatten(row):
        return np.concatenate([row[feat] for feat in features])

    ref_vectors = np.stack(ref_set.apply(flatten, axis=1).to_numpy())
    ref_matrices = {
        'min': np.min(ref_vectors, axis=0).reshape(K, len(features)),
        'max': np.max(ref_vectors, axis=0).reshape(K, len(features)),
        'mean': np.mean(ref_vectors, axis=0).reshape(K, len(features)),
        'sum': np.sum(ref_vectors, axis=0).reshape(K, len(features)),
    }

    def compute_feature_distances(vec, refs):
        vec_matrix = vec.reshape(K, len(features))
        distances = []
        for i in range(len(features)):
            fs = vec_matrix[:, i]
            d_min = np.linalg.norm(fs - refs['min'][:, i])
            d_max = np.linalg.norm(fs - refs['max'][:, i])
            d_mean = np.linalg.norm(fs - refs['mean'][:, i])
            d_sum = np.linalg.norm(fs - refs['sum'][:, i])
            distances.append([d_min, d_max, d_mean, d_sum])
        return np.array(distances)
    '''

    def compute_feature_distances(vec, refs):
        vec_matrix = vec.reshape(K, len(features))
        distances = []
        for i in range(len(features)):
            fs = vec_matrix[:, i]
            cos_min = cosine_similarity(fs, refs['min'][:, i])
            cos_max = cosine_similarity(fs, refs['max'][:, i])
            cos_mean = cosine_similarity(fs, refs['mean'][:, i])
            cos_sum = cosine_similarity(fs, refs['sum'][:, i])
            distances.append([cos_min, cos_max, cos_mean, cos_sum])
        return np.array(distances)
    '''
    def normalize_distances(mat):
        D_max = np.max(mat, axis=1, keepdims=True)
        return np.exp(-mat / (2 * D_max + 1e-8))

    def extract_feature_vector(row):
        vec = flatten(row)
        dists = compute_feature_distances(vec, ref_matrices)
        return normalize_distances(dists).flatten()
        ## return dists.flatten()

    X_train = np.stack(train_set.apply(extract_feature_vector, axis=1))
    y_train = train_set['label'].apply(lambda x: 1 if x == 'genuine' else 0).values
    X_test = np.stack(test_set.apply(extract_feature_vector, axis=1))
    y_test = test_set['label'].apply(lambda x: 1 if x == 'genuine' else 0).values
    ## h = 0.5 task1
    X_train_all.extend(X_train)
    y_train_all.extend(y_train)
    X_test_all.extend(X_test)
    y_test_all.extend(y_test)

X_train_all = np.array(X_train_all)
y_train_all = np.array(y_train_all)
X_test_all = np.array(X_test_all)
y_test_all = np.array(y_test_all)

# --- Perform Parzen scoring globally ---
scores = parzen_score(X_train_all, y_train_all, X_test_all, h=0.05)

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


raise ValueError("this will go into error_fft.txt")