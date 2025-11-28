import numpy as np
import matplotlib.pyplot as plt
import os

rng = np.random.default_rng(1)

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

dir_name = ["Al_board", "buta_omote", "buta_ura", "cork", "denim", "rubber_board", "washi", "wood_board"]
title_name = ["aluminum board", "outer leather pigskin", "back leather pigskin", "cork", "denim", "rubber board", "japanese traditional paper", "wood board"]

T_n = 25

path = os.getcwd() + '/'
sout_org = np.load(path+'sout_rec.npy')

n_sozai = sout_org.shape[0]
n_sample = sout_org.shape[1]
N_out = sout_org.shape[2]
T = sout_org.shape[3]
n_interval = int(T/T_n)

sample_for_cls = 80
sample_for_tst = n_sample - sample_for_cls


####FIG.6a
onehot = np.zeros([n_sozai, N_out])

onehot_tmp = np.sum(sout_org[:,:,:,:],axis=3,keepdims=False)/T
onehot = np.mean(onehot_tmp[:,:,:],axis=1,keepdims=False)
plt.imshow(onehot, cmap='gray', aspect='auto')
plt.colorbar()
plt.xticks(np.arange(0,N_out+10,10), rotation=0)
plt.yticks(np.arange(n_sozai), title_name)
plt.xlabel('Readouts')
plt.ylabel('Material')
plt.title('Average of output')
print(np.argmax(onehot,axis=1))
plt.savefig("fig6a.pdf")
plt.show()

####FIG.6c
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

pc = np.zeros([n_sozai, 30, 3, n_interval])
fig,axes = plt.subplots(2,4,figsize=(20,10),squeeze=False)
for i in range(8):
    for j in range(30):
        start = i*sample_for_cls*n_interval+j*n_interval
        end = start + n_interval
        axes[i//4,i%4].plot(X_pca2[start:end,0],'r',alpha=0.2,label='PC1')
        axes[i//4,i%4].plot(X_pca2[start:end,1],'g',alpha=0.2,label='PC2')
        axes[i//4,i%4].plot(X_pca2[start:end,2],'b',alpha=0.2,label='PC3')
        pc[i, j, 0, :] =X_pca2[start:end, 0]
        pc[i, j, 1, :] =X_pca2[start:end, 1]
        pc[i, j, 2, :] =X_pca2[start:end, 2]
    
    axes[i//4,i%4].plot(np.mean(pc[i, :, 0, :], axis=0), 'r', label='PC1')
    axes[i//4,i%4].plot(np.mean(pc[i, :, 1, :], axis=0), 'g', label='PC2')
    axes[i//4,i%4].plot(np.mean(pc[i, :, 2, :], axis=0), 'b', label='PC3')
    #axes[i//4,i%4].legend()
    axes[i//4,i%4].set_title(title_name[i])
    axes[i//4,i%4].set_xlim([0, n_interval-1])
    axes[i//4,i%4].set_ylim([-3,6])
    axes[i//4,i%4].set_xlabel('Time (ms)')
    axes[i//4,i%4].set_ylabel('amplitudes of PCs')
    axes[i//4,i%4].set_xticks(np.arange(0, n_interval+4, 4))
    axes[i//4,i%4].set_xticklabels(np.arange(0, n_interval+4, 4)* T_n)
    axes[i//4,i%4].set_yticks([-3, 0, 3, 6])
    axes[i//4,i%4].set_yticklabels(['-3', '0', '3', '6'])
fig.savefig("fig6c.pdf")
plt.show()

####FIG.6b
w_out_org = np.load(path+'w_out.npy')
N_res = w_out_org.shape[0]
N_out = w_out_org.shape[1]
in_w = np.sum(w_out_org,axis=0)
in_w_norm = np.linalg.norm(in_w)
in_w = in_w / in_w_norm
plt.bar(range(40),in_w,color='black',label='syn')
# plt.plot((eig_vectors[:,0]-np.min(eig_vectors[:,0]))/(np.max(eig_vectors[:,0])-np.min(eig_vectors[:,0])),'r',label='PC1')
# plt.plot((eig_vectors[:,1]-np.min(eig_vectors[:,1]))/(np.max(eig_vectors[:,1])-np.min(eig_vectors[:,1])),'g',label='PC2')
# plt.plot((eig_vectors[:,2]-np.min(eig_vectors[:,2]))/(np.max(eig_vectors[:,2])-np.min(eig_vectors[:,2])),'b',label='PC3')
plt.plot(range(40),eig_vectors[:,0],'r',label='PC1')
plt.plot(range(40),eig_vectors[:,1],'g',label='PC2')
plt.plot(range(40),eig_vectors[:,2],'b',label='PC3')
plt.legend()
plt.xlabel('Readouts')
plt.savefig("fig6b.pdf")
plt.show()
print(np.corrcoef(in_w,eig_vectors[:,0]))
print(np.corrcoef(in_w,eig_vectors[:,1]))
print(np.corrcoef(in_w,eig_vectors[:,2]))
