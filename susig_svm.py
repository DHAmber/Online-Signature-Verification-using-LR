import numpy as np
import pandas as pd
from fastdtw import fastdtw
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve
from scipy.spatial.distance import euclidean
import os
import random
import sys

sys.stdout = open("output_svm.txt", "w")
sys.stderr = open("error_svm.txt", "w")

# Set seed for reproducibility
random.seed(42)
np.random.seed(42)

# Define paths
dataset_folder = 'susig_dataset_final'
all_users = [f'user{i}' for i in range(1, 92)]
X_train_all = []
y_train_all = []
X_test_all = []
y_test_all = []
all_accuracies = []
confusion_matrices = []
eer_list = []

def get_multivariate_sequence(row, feature_cols):
    return list(zip(*[row[feat] for feat in feature_cols]))

def compute_pairwise_dtw_matrix(signatures, feature_cols):
    N = len(signatures)
    dists = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            seq1 = get_multivariate_sequence(signatures.iloc[i], feature_cols)
            seq2 = get_multivariate_sequence(signatures.iloc[j], feature_cols)
            dist, _ = fastdtw(seq1, seq2, dist=euclidean)
            dists[i, j] = dists[j, i] = dist
    return dists

def compute_eer(y_true, y_pred):
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    fnr = 1 - tpr
    eer_threshold_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = fpr[eer_threshold_idx]
    return eer

def extract_feature_vector(test_row, ref_set, template_seq, mean_dmin, mean_dmax, mean_dtmp, feature_cols):
    test_seq = get_multivariate_sequence(test_row, feature_cols)
    dists = []
    for _, ref_row in ref_set.iterrows():
        ref_seq = get_multivariate_sequence(ref_row, feature_cols)
        d, _ = fastdtw(test_seq, ref_seq, dist=euclidean)
        dists.append(d)

    d_min = np.min(dists)
    d_max = np.max(dists)
    d_tmp, _ = fastdtw(test_seq, template_seq, dist=euclidean)

    f1 = d_min / mean_dmin
    f2 = d_max / mean_dmax
    f3 = d_tmp / mean_dtmp

    return [f1, f2, f3]

def compute_far_frr(cm):
    TN, FP, FN, TP = cm.ravel()

    FAR = FP / (FP + TN + 1e-12)
    FRR = FN / (FN + TP + 1e-12)
    GAR = 1 - FRR

    return FAR, FRR, GAR

for user in all_users:
    print(f"Started processing {user}")
    file_path = os.path.join(dataset_folder, f'{user}_signatures_normalized_final.pkl')
    if not os.path.exists(file_path):
        continue

    df = pd.read_pickle(file_path)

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

    feature_cols = [col for col in df.columns if col not in ['user_id', 'signature_id', 'timestamp', 'end_pts', 'label']]

    dist_matrix = compute_pairwise_dtw_matrix(ref_set, feature_cols)
    avg_dists = dist_matrix.mean(axis=1)
    template_index = np.argmin(avg_dists)
    template_sig = ref_set.iloc[template_index]

    d_min = dist_matrix.copy()
    np.fill_diagonal(d_min, np.inf)
    min_dists = d_min.min(axis=1)
    max_dists = dist_matrix.max(axis=1)

    template_seq = get_multivariate_sequence(template_sig, feature_cols)
    tmp_dists = dist_matrix[:, template_index].tolist()
    tmp_dists[template_index] = 0.0

    mean_dmin = np.mean(min_dists)
    mean_dmax = np.mean(max_dists)
    mean_dtmp = np.mean(tmp_dists)

    X_train = [extract_feature_vector(row, ref_set, template_seq, mean_dmin, mean_dmax, mean_dtmp, feature_cols) for _, row in train_set.iterrows()]
    y_train = train_set['label'].apply(lambda x: 1 if x == 'genuine' else 0).values

    X_test = [extract_feature_vector(row, ref_set, template_seq, mean_dmin, mean_dmax, mean_dtmp, feature_cols) for _, row in test_set.iterrows()]
    y_test = test_set['label'].apply(lambda x: 1 if x == 'genuine' else 0).values

    X_train_all.extend(X_train)
    y_train_all.extend(y_train)
    X_test_all.extend(X_test)
    y_test_all.extend(y_test)

X_train_all = np.array(X_train_all)
y_train_all = np.array(y_train_all)
X_test_all = np.array(X_test_all)
y_test_all = np.array(y_test_all)

clf = SVC(kernel='rbf', C=10, gamma=0.01)
clf.fit(X_train_all, y_train_all)
y_pred = clf.predict(X_test_all)

acc = accuracy_score(y_test_all, y_pred)
cm = confusion_matrix(y_test_all, y_pred)
print(f"\nResults:")
print("Accuracy:", acc)
print("Confusion Matrix:\n", cm)

EER = compute_eer(y_test_all, y_pred)
FAR, FRR, GAR = compute_far_frr(cm)

print("\nFinal Results Across All Users")
print("Average Accuracy:", acc)
print("FAR:", FAR)
print("FRR:", FRR)
print("GAR:", GAR)
print("EER:", EER)


raise ValueError("this will go into error_svm.txt")