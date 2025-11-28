import numpy as np
import matplotlib.pyplot as plt
import os

rng = np.random.default_rng(1)

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

dir_name = ["Al_board", "buta_omote", "buta_ura", "cork", "denim", "rubber_board", "washi", "wood_board"]
title_name = ["aluminum board", "outer leather pigskin", "back leather pigskin", "cork", "denim", "rubber board", "japanese traditional paper", "wood board"]

T_n = 25 #bin size

path = os.getcwd() + "/"
sout_org = np.load(path+'sout_rec.npy')

n_sozai = sout_org.shape[0]
n_sample = sout_org.shape[1]
N_out = sout_org.shape[2]
T = sout_org.shape[3]
n_interval = int(T/T_n)

sample_for_cls = 80
sample_for_tst = n_sample - sample_for_cls


sout_fr = np.zeros([n_sozai, sample_for_cls, N_out*n_interval])
sout_fr2 = np.zeros([n_sozai, sample_for_cls, N_out, n_interval])
sout_ave = np.zeros([n_sozai, N_out*n_interval])
sout_cov = np.zeros([n_sozai, N_out*n_interval, N_out*n_interval])
cov_mtrx = np.zeros([n_sozai, N_out*n_interval, N_out*n_interval])


loop_size = 10
for loop_i in range(loop_size):
    sout_rec = rng.permutation(sout_org,axis=1)
    if loop_i == 0:
        break

s_for_cls = sout_org[:, 0:sample_for_cls, :, :]
s_for_tst = sout_org[:, sample_for_cls:n_sample, :, :]


for i in range(n_sozai):
    for j in range(sample_for_cls):
        for k in range(N_out):
            for l in range(n_interval):
                sout_fr[i, j, k*n_interval+l] = np.sum(s_for_cls[i, j, k, l*T_n:(l+1)*T_n])
                sout_fr2[i, j, k, l] = np.sum(s_for_cls[i, j, k, l*T_n:(l+1)*T_n])
 

X = np.zeros([N_out, n_sozai*sample_for_cls*n_interval])
for i in range(n_sozai):
    for j in range(sample_for_cls):
        for l in range(n_interval):
            X[:,(i*sample_for_cls+j)*n_interval+l] = sout_fr2[i, j, :, l]

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_std = scaler.fit_transform(X)


cov_matrix = np.cov(X_std)
eig_values, eig_vectors = np.linalg.eig(cov_matrix)
X_pca2 = np.dot(X_std.T, eig_vectors[:, :3])
sum_of_eig_values = np.sum(eig_values)
eig_values = eig_values / sum_of_eig_values
#print(eig_values)


Y = np.zeros([N_out*n_interval, n_sozai*sample_for_cls])
for i in range(n_sozai):
    for j in range(sample_for_cls):
        for k in range(N_out):
            for l in range(n_interval):
                Y[k*n_interval+l:,(i*sample_for_cls+j)] = np.sum(s_for_cls[i, j, k, l*T_n:(l+1)*T_n])

#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler()
Y_std = scaler.fit_transform(Y)

cov_matrix = np.cov(Y_std)
eig_values, eig_vectors = np.linalg.eig(cov_matrix)
Y_pca2 = np.dot(Y_std.T, eig_vectors[:, :3].real)
cls_center = np.zeros([n_sozai, 3])
print(cls_center.shape,sout_ave.shape,eig_vectors[:, :3].real.shape)


for i in range(n_sozai):
    sout_ave[i, :] = np.mean(Y_std[:, i*sample_for_cls:(i+1)*sample_for_cls], axis=1)
    cls_center[i,:] = np.dot(sout_ave[i,:].T, eig_vectors[:, :3].real)

#FIG.5
fig,axes = plt.subplots(2,4,figsize=(20,10),squeeze=False,subplot_kw=dict(projection='3d'))
for i in range(8):
    start = i*sample_for_cls
    axes[i//4,i%4].scatter(Y_pca2[start:start+30, 0], Y_pca2[start:start+30, 1], Y_pca2[start:start+30, 2], edgecolor='none', alpha=0.5)
    axes[i//4,i%4].scatter(cls_center[i,0], cls_center[i,1], cls_center[i,2], marker='x', s=100)
    axes[i//4,i%4].set_title(title_name[i])
    axes[i//4,i%4].set_xlim([-15,15])
    axes[i//4,i%4].set_ylim([-15,15])
    axes[i//4,i%4].set_zlim([-15,15])
    axes[i//4,i%4].set_xlabel('PC1')
    axes[i//4,i%4].set_ylabel('PC2')
    axes[i//4,i%4].set_zlabel('PC3')
plt.show()
fig.savefig("fig3b.pdf")


