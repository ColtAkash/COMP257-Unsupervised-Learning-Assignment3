"""
Olivetti Faces Dataset - Clustering and Anomaly Detection Analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.ndimage import rotate
import warnings

warnings.filterwarnings('ignore')
np.random.seed(42)

def plot_sample_images(images, labels=None, title='Sample Images', n_rows=4, n_cols=10, save_path=None):
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].reshape(64,64), cmap='gray')
        if labels is not None:
            ax.set_title(labels[i], fontsize=8)
        ax.axis('off')
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_bar_distribution(counts, expected, title, xlabel, ylabel, color='skyblue'):
    plt.bar(range(len(counts)), counts, color=color, edgecolor='black')
    plt.title(title, fontweight='bold')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.axhline(y=expected, color='r', linestyle='--', label=f'Expected: {expected}')
    plt.legend()
    plt.show()

# Load dataset
faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X_Akash = faces.data
y_Akash = faces.target
images = faces.images

print(f"Dataset shape: {X_Akash.shape}")
print(f"Number of people: {len(np.unique(y_Akash))}")
print(f"Images per person: {len(y_Akash) // len(np.unique(y_Akash))}")

plot_sample_images(images, labels=[f'Person {i}' for i in y_Akash], save_path='1_sample_faces.png')

# Stratified split
X_temp, X_test, y_temp, y_test = train_test_split(X_Akash, y_Akash, test_size=0.2, stratify=y_Akash, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

print(f"\nTraining: {X_train.shape[0]}, Validation: {X_val.shape[0]}, Test: {X_test.shape[0]}")

# Plot distributions in a single figure
datasets = [y_train, y_val, y_test]
expected_counts = [6, 2, 2]
colors = ['skyblue', 'lightgreen', 'lightcoral']
titles = ['Training Set', 'Validation Set', 'Test Set']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Stratified Split Distribution - Images per Person', fontsize=16, fontweight='bold')

for ax, data, expected, color, title in zip(axes, datasets, expected_counts, colors, titles):
    counts = np.bincount(data)
    ax.bar(range(len(counts)), counts, color=color, edgecolor='black')
    ax.set_title(f'{title} (n={len(data)})', fontweight='bold')
    ax.set_xlabel('Person ID')
    ax.set_ylabel('Number of Images')
    ax.axhline(y=expected, color='r', linestyle='--', label=f'Expected: {expected}')
    ax.legend()

plt.tight_layout()
plt.savefig('2_stratified_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# PCA dimensionality reduction
pca = PCA(n_components=0.99, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_val_pca = pca.transform(X_val)
X_test_pca = pca.transform(X_test)
print(f"\nOriginal dims: {X_train.shape[1]}, Reduced dims: {pca.n_components_}, Explained variance: {np.sum(pca.explained_variance_ratio_):.4f}")

# Hierarchical Clustering
linkage_matrix = linkage(X_train_pca, method='ward')
plt.figure(figsize=(20,8))
dendrogram(linkage_matrix, truncate_mode='lastp', p=50, leaf_font_size=10, show_contracted=True)
plt.title('Hierarchical Clustering Dendrogram (Ward Linkage)', fontsize=16, fontweight='bold')
plt.xlabel('Sample Index (or Cluster Size)'); plt.ylabel('Distance')
plt.axhline(y=1500, color='r', linestyle='--', label='Cut at 40 clusters')
plt.legend(); plt.tight_layout(); plt.savefig('4_dendrogram.png', dpi=150, bbox_inches='tight'); plt.show()

n_clusters = 40
hierarchical = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
cluster_labels = hierarchical.fit_predict(X_train_pca)

# Visualize some clusters
selected_clusters = [0,5,10,15,20,25,30,35]
fig, axes = plt.subplots(len(selected_clusters),5, figsize=(12,16))
fig.suptitle('Sample Images from Selected Hierarchical Clusters', fontsize=14,fontweight='bold')
for i, cid in enumerate(selected_clusters):
    indices = np.where(cluster_labels==cid)[0][:5]
    for j, idx in enumerate(indices):
        axes[i,j].imshow(X_train[idx].reshape(64,64), cmap='gray')
        if j==0: axes[i,j].set_ylabel(f'Cluster {cid}', fontsize=10,fontweight='bold')
        axes[i,j].axis('off')
plt.tight_layout(); plt.savefig('5_hierarchical_clusters.png', dpi=150, bbox_inches='tight'); plt.show()

# GMM Clustering
cov_types = ['full','tied','diag','spherical']; n_components_range = range(20,61,5)
aic_scores = {c:[] for c in cov_types}; bic_scores = {c:[] for c in cov_types}

for cov in cov_types:
    for n in n_components_range:
        gmm = GaussianMixture(n_components=n, covariance_type=cov, random_state=42, max_iter=200)
        gmm.fit(X_train_pca)
        aic_scores[cov].append(gmm.aic(X_train_pca))
        bic_scores[cov].append(gmm.bic(X_train_pca))

# Plot AIC/BIC
fig, axes = plt.subplots(1,2,figsize=(15,5))
for cov in cov_types:
    axes[0].plot(n_components_range, aic_scores[cov], marker='o', label=cov, linewidth=2)
    axes[1].plot(n_components_range, bic_scores[cov], marker='s', label=cov, linewidth=2)
axes[0].set_title('AIC'); axes[0].set_xlabel('Components'); axes[0].set_ylabel('AIC Score'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].set_title('BIC'); axes[1].set_xlabel('Components'); axes[1].set_ylabel('BIC Score'); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig('6_gmm_aic_bic.png', dpi=150, bbox_inches='tight'); plt.show()

best_cov = min(cov_types, key=lambda c: min(bic_scores[c]))
best_n = n_components_range[np.argmin(bic_scores[best_cov])]
print(f"Best covariance: {best_cov}, Optimal components: {best_n}")

gmm_final = GaussianMixture(n_components=best_n, covariance_type=best_cov, random_state=42, max_iter=200)
gmm_final.fit(X_train_pca)
gmm_labels = gmm_final.predict(X_train_pca)

# Visualize some GMM clusters
selected_gmm = np.random.choice(range(best_n),8,replace=False)
fig, axes = plt.subplots(len(selected_gmm),5, figsize=(12,16))
fig.suptitle(f'Sample Images from GMM Clusters ({best_cov})', fontsize=14,fontweight='bold')
for i, cid in enumerate(selected_gmm):
    indices = np.where(gmm_labels==cid)[0][:5]
    for j, idx in enumerate(indices):
        axes[i,j].imshow(X_train[idx].reshape(64,64), cmap='gray')
        if j==0: axes[i,j].set_ylabel(f'Cluster {cid}', fontsize=10,fontweight='bold')
        axes[i,j].axis('off')
plt.tight_layout(); plt.savefig('6_gmm_clusters.png', dpi=150, bbox_inches='tight'); plt.show()

# Hard & soft assignments
hard_assignments = gmm_final.predict(X_train_pca)
soft_assignments = gmm_final.predict_proba(X_train_pca)
print(f"Hard assignments shape: {hard_assignments.shape}, Soft assignments shape: {soft_assignments.shape}")

fig, axes = plt.subplots(2,5,figsize=(15,6)); fig.suptitle('Soft Clustering Probabilities', fontsize=14,fontweight='bold')
for i in range(5):
    axes[0,i].imshow(X_train[i].reshape(64,64), cmap='gray')
    axes[0,i].set_title(f'Image {i}\nCluster: {hard_assignments[i]}', fontsize=10); axes[0,i].axis('off')
    axes[1,i].bar(range(len(soft_assignments[i])), soft_assignments[i], color='steelblue')
    axes[1,i].set_xlabel('Cluster ID', fontsize=8); axes[1,i].set_ylabel('Probability', fontsize=8); axes[1,i].tick_params(labelsize=6)
plt.tight_layout(); plt.savefig('7_soft_assignments.png', dpi=150, bbox_inches='tight'); plt.show()

# Synthetic faces
synthetic_pca, _ = gmm_final.sample(10)
synthetic_faces = np.clip(pca.inverse_transform(synthetic_pca),0,1)
plot_sample_images(synthetic_faces, title='Synthetic Faces Generated by GMM', save_path='8_synthetic_faces.png', n_rows=2, n_cols=5)

# Anomaly Creation
normal_idx = np.random.choice(len(X_train),5,replace=False)
normal_images = X_train[normal_idx]

anomalies = []
types = []

# Rotated
anomalies.append(rotate(normal_images[0].reshape(64,64),45,reshape=False,mode='constant',cval=0).flatten()); types.append('Rotated 45°')
# Flipped
anomalies.append(np.fliplr(normal_images[1].reshape(64,64)).flatten()); types.append('Horizontally Flipped')
# Darkened
anomalies.append((normal_images[2]*0.3).flatten()); types.append('Darkened 30%')
# Gaussian noise
noisy = np.clip(normal_images[3]+np.random.normal(0,0.1,normal_images[3].shape),0,1)
anomalies.append(noisy.flatten()); types.append('Gaussian Noise')
# Center Masked
masked = normal_images[4].reshape(64,64).copy(); masked[20:44,20:44]=0
anomalies.append(masked.flatten()); types.append('Center Masked')

anomalies = np.array(anomalies)

# Plot normal vs anomalous
fig, axes = plt.subplots(2,5,figsize=(15,6)); fig.suptitle('Normal vs Anomalous Images', fontsize=14,fontweight='bold')
for i in range(5):
    axes[0,i].imshow(normal_images[i].reshape(64,64), cmap='gray'); axes[0,i].set_title('Normal',fontsize=10,fontweight='bold'); axes[0,i].axis('off')
    axes[1,i].imshow(anomalies[i].reshape(64,64), cmap='gray'); axes[1,i].set_title(types[i],fontsize=9); axes[1,i].axis('off')
plt.tight_layout(); plt.savefig('9_anomalous_images.png', dpi=150, bbox_inches='tight'); plt.show()

# Anomaly Detection
normal_pca = pca.transform(normal_images)
anomalies_pca = pca.transform(anomalies)
normal_scores = gmm_final.score_samples(normal_pca)
anomaly_scores = gmm_final.score_samples(anomalies_pca)
print(f"Normal mean: {normal_scores.mean():.2f}, Anomalous mean: {anomaly_scores.mean():.2f}")

# Plot scores
fig, axes = plt.subplots(1,2,figsize=(14,5)); fig.suptitle('Anomaly Detection: Log-Likelihood Scores', fontsize=14,fontweight='bold')
axes[0].bar(['Normal','Anomalous'], [normal_scores.mean(), anomaly_scores.mean()],
            yerr=[normal_scores.std(), anomaly_scores.std()], color=['green','red'], alpha=0.7, capsize=10)
axes[0].set_ylabel('Mean Log-Likelihood'); axes[0].set_title('Average Scores ± Std', fontweight='bold'); axes[0].grid(axis='y',alpha=0.3)
axes[1].scatter(range(5), normal_scores, color='green', s=100, label='Normal', marker='o', alpha=0.7)
axes[1].scatter(range(5), anomaly_scores, color='red', s=100, label='Anomalous', marker='X', alpha=0.7)
axes[1].set_xlabel('Sample Index'); axes[1].set_ylabel('Log-Likelihood'); axes[1].set_title('Individual Scores'); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig('10_anomaly_detection.png', dpi=150, bbox_inches='tight'); plt.show()

