import os
import shutil
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import StandardScaler
import zipfile

# === CONFIGURATION ===
base_dir = os.path.dirname(os.path.dirname(__file__))  # goes from /datasets/ → project root
dataset_folder = os.path.join(base_dir, 'datasets', 'Task2')
output_stage1 = os.path.join(base_dir, 'datasets', 'task2_user_pickles')
output_stage2 = os.path.join(base_dir, 'datasets', 'task2_dataset_final')

os.makedirs(output_stage1, exist_ok=True)
os.makedirs(output_stage2, exist_ok=True)

user_folders = [f'U{i}' for i in range(1, 41)]

# === STEP 1: Load raw .txt files and save .pkl files ===
for user in user_folders:
    user_id = int(user.replace('U', ''))
    records = []

    for i in range(1, 41):
        file_name = f'U{user_id}S{i}.TXT'
        file_path = os.path.join(dataset_folder, file_name)

        with open(file_path, 'r') as f:
            lines = f.readlines()

        n_points = int(lines[0].strip())
        data = [list(map(float, line.strip().split())) for line in lines[1:1 + n_points]]

        data_np = np.array(data)
        x = data_np[:, 0]
        y = data_np[:, 1]
        timestamp = data_np[:, 2]
        button_status = data_np[:, 3]
        azimuth = data_np[:, 4]
        altitude = data_np[:, 5]
        pressure = data_np[:, 6]

        record = {
            'user_id': user_id,
            'signature_id': i,
            'x': x,
            'y': y,
            'timestamp': timestamp,
            'button_status': button_status,
            'azimuth': azimuth,
            'altitude': altitude,
            'pressure': pressure,
            'label': 'genuine' if i <= 20 else 'forged'
        }

        records.append(record)

    user_fin = f'user{user_id}'

    df_user = pd.DataFrame(records)
    df_user.to_pickle(os.path.join(output_stage1, f'{user_fin}_signatures.pkl'))
    print(f'Saved: {user_fin}_signatures.pkl')

# === STEP 2: Normalize, feature engineer, and save final ===

sigma = 2

def normalize_signature(row):
    x = row['x']
    y = row['y']
    xg = np.mean(x)
    yg = np.mean(y)
    row['x'] = gaussian_filter1d(x - xg, sigma=sigma)
    row['y'] = gaussian_filter1d(y - yg, sigma=sigma)
    return row

def smooth_signature(row):
    epsilon = 1e-8
    row['r'] = np.sqrt(row['x']**2 + row['y']**2)
    row['vx'] = np.gradient(row['x'])
    row['vy'] = np.gradient(row['y'])
    row['v'] = np.sqrt(row['vx']**2 + row['vy']**2)
    row['vr'] = np.gradient(row['r'])
    row['angle_v'] = np.arctan2(row['vy'], row['vx'])
    row['sin_theta_v'] = row['vy'] / (row['v'] + epsilon)
    row['cos_theta_v'] = row['vx'] / (row['v'] + epsilon)
    row['ax'] = np.gradient(row['vx'])
    row['ay'] = np.gradient(row['vy'])
    row['a'] = np.sqrt(row['ax']**2 + row['ay']**2)
    row['at'] = ((row['vx']*row['ax']) + (row['vy']*row['ay'])) / (row['v'] + epsilon)
    row['ac'] = (row['vx']*row['ay'] - row['vy']*row['ax']) / (row['v'] + epsilon)
    row['ar'] = np.gradient(row['vr'])
    row['theta_a'] = np.arctan2(row['ay'], row['ax'])
    row['sin_theta_a'] = row['ay'] / (row['a'] + epsilon)
    row['cos_theta_a'] = row['ax'] / (row['a'] + epsilon)
    row['beta_a'] = np.arctan2(row['ac'], row['at'])
    row['sin_beta_a'] = row['ac'] / (row['a'] + epsilon)
    row['cos_beta_a'] = row['at'] / (row['a'] + epsilon)
    row['jx'] = np.gradient(row['ax'])
    row['jy'] = np.gradient(row['ay'])
    row['j'] = np.sqrt(row['jx']**2 + row['jy']**2)
    row['jt'] = ((row['ax']*row['jx']) + (row['ay']*row['jy'])) / (row['a'] + epsilon)
    row['jc'] = (row['ax']*row['jy'] - row['ay']*row['jx']) / (row['a'] + epsilon)
    row['jr'] = np.gradient(row['ar'])
    row['theta_j'] = np.arctan2(row['jy'], row['jx'])
    row['sin_theta_j'] = row['jy'] / (row['j'] + epsilon)
    row['cos_theta_j'] = row['jx'] / (row['j'] + epsilon)
    row['beta_j'] = np.arctan2(row['jc'], row['jt'])
    row['sin_beta_j'] = row['jc'] / (row['j'] + epsilon)
    row['cos_beta_j'] = row['jt'] / (row['j'] + epsilon)
    row['vp'] = np.gradient(row['pressure'])
    row['ap'] = np.gradient(row['vp'])
    row['vaz'] = np.gradient(row['azimuth'])
    row['aaz'] = np.gradient(row['vaz'])
    row['val'] = np.gradient(row['altitude'])
    row['aal'] = np.gradient(row['val'])
    row['c'] = np.log(np.abs(row['vx']*row['ay'] - row['vy']*row['ax']) / (row['v']**3 + epsilon) + epsilon)
    return row

features_to_normalize = [
    'r', 'vx', 'vy', 'v', 'vr', 'ax', 'ay', 'a', 'at', 'ac', 'ar',
    'jx', 'jy', 'j', 'jt', 'jc', 'jr',
    'pressure', 'vp', 'ap',
    'azimuth', 'altitude', 'vaz', 'aaz', 'val', 'aal', 'c'
]

def expand_feature_column(df, col):
    return np.concatenate(df[col].values)

user_folders = [f'user{i}' for i in range(1, 41)]

for user in user_folders:
    path = os.path.join(output_stage1, f'{user}_signatures.pkl')
    df_user = pd.read_pickle(path)
    df_user = df_user.apply(normalize_signature, axis=1)

    # Normalize x and y globally
    all_x = np.concatenate(df_user['x'].values).reshape(-1, 1)
    all_y = np.concatenate(df_user['y'].values).reshape(-1, 1)
    scaler_x = StandardScaler().fit(all_x)
    scaler_y = StandardScaler().fit(all_y)

    def normalize_xy(row):
        row['x'] = scaler_x.transform(row['x'].reshape(-1, 1)).flatten()
        row['y'] = scaler_y.transform(row['y'].reshape(-1, 1)).flatten()
        return row

    df_user = df_user.apply(normalize_xy, axis=1)

    label = df_user['label']
    df_user = df_user.drop('label', axis=1)

    df_user = df_user.apply(smooth_signature, axis=1)

    # Normalize dynamic features
    scalers = {}
    for col in features_to_normalize:
        scaler = StandardScaler()
        data = expand_feature_column(df_user, col).reshape(-1, 1)
        scaler.fit(data)
        scalers[col] = scaler

    def normalize_features(row):
        for col in features_to_normalize:
            row[col] = scalers[col].transform(row[col].reshape(-1, 1)).flatten()
        return row

    df_user = df_user.apply(normalize_features, axis=1)
    df_user['label'] = label
    df_user.to_pickle(os.path.join(output_stage2, f'{user}_signatures_normalized_final.pkl'))
    print(f"Saved: {user}_signatures_normalized_final.pkl")


    df_user.head()
