import numpy as np
import matplotlib.pyplot as plt
import os

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

dir_name = ["Al_board", "buta_omote", "buta_ura", "cork", "denim", "rubber_board", "washi", "wood_board"]
materials = ["aluminum board", "outer leather of pigskin", "back leather of pigskin", "cork", "denim", "rubber board", "Japanese traditional paper", "wood board"]
T_n = 5

path = os.getcwd() + '/'
sres = np.load(path+'sres_rec.npy')

n_sozai = sres.shape[0]
n_sample = sres.shape[1]
N_out = sres.shape[2]
T = sres.shape[3]
n_interval = int(T/T_n)

print("n_sozai:", n_sozai)
print("n_sample:", n_sample)
print("N_out:", N_out)
print("T:", T)
print("n_interval:", n_interval)

idx = 0


sres2 = np.zeros([n_sozai, n_sample, N_out, n_interval])

for l in range(n_interval):
    sres2[:,:,:,l] = np.sum(sres[:,:,:,l*T_n:(l+1)*T_n], axis=3)


orbit = np.mean(sres2[:, :, :, :], axis=1, keepdims=False)
print("orbit shape:", orbit.shape)

distance = np.zeros([n_sozai, n_sozai, n_interval, N_out]) # vector between two orbits
distance_norm = np.zeros([n_sozai, n_sozai, n_interval, N_out]) # normalized vector between two orbits
distance_abs = np.zeros([n_sozai, n_sozai, n_interval]) # absolute distance between two orbits
for i in range(n_sozai):
    for j in range(n_sozai):
        for k in range(n_interval):
            distance[i, j, k, :] = orbit[i, :, k] - orbit[j, :, k]
            distance_abs[i, j, k] = np.linalg.norm(distance[i, j, k, :])
            distance_norm[i ,j, k, :] = distance[i, j, k, :] /distance_abs[i, j, k]



sres3 = np.zeros([n_sozai, n_sample, N_out, n_interval]) # deviation from the orbit
for j in range(n_sample):
    sres3[:, j, :, :] = sres2[:, j, :, :] - orbit

print("sres3 shape:", sres3.shape)

separa_mtrx = np.zeros([n_sozai, n_sozai, n_interval]) # separation matrix

fig,axes = plt.subplots(2,4,figsize=(20,10),squeeze=False)
i0 = 0
for i1 in range(1,n_sozai):
    var0to1 = np.zeros([n_sample, n_interval])
    var1to0 = np.zeros([n_sample, n_interval])
    for j in range(n_sample):
        var0to1[j, :] = np.diag(np.dot(distance_norm[i1, i0, :, :], sres3[i0, j, :, :])) # projection of the deviation vector onto the distance vector
        var1to0[j, :] = np.diag(np.dot(distance_norm[i0, i1, :, :], sres3[i1, j, :, :])) # projection of the deviation vector onto the distance vector
    
    separa_mtrx[i1, i0, :] = distance_abs[i1, i0, :]/(np.std(var0to1, axis=0)+np.std(var1to0, axis=0))

    axes[i1//4,i1%4].plot(distance_abs[i1,i0,:],'k', label='distance')
    axes[i1//4,i1%4].plot(np.std(var0to1, axis=0)+np.std(var1to0, axis=0),'r')
    axes[i1//4,i1%4].plot(np.std(var0to1, axis=0),'g', label='std dev of material x')
    axes[i1//4,i1%4].plot(np.std(var1to0, axis=0),'b', label='std dev of material y')
    axes[i1//4,i1%4].plot(separa_mtrx[i1, i0, :],'m', label='sum of std devs')
    axes[i1//4,i1%4].set_title(f"x={materials[i0]} and y={materials[i1]}")
    axes[i1//4,i1%4].set_xlabel("Time (intervals of 5 ms)")
    axes[i1//4,i1%4].set_ylabel("Distance / Standard deviation")
    axes[i1//4,i1%4].set_ylim(0, 12)
    axes[i1//4,i1%4].legend()
    axes[i1//4,i1%4].set_xticks(np.arange(0, n_interval, 20))
    axes[i1//4,i1%4].set_xticklabels(np.arange(0, n_interval*5, 100))
fig.savefig("fig5a3.pdf")
plt.tight_layout()
plt.show()

for i0 in range(1, n_sozai):
    for i1 in range(n_sozai):
        var0to1 = np.zeros([n_sample, n_interval])
        var1to0 = np.zeros([n_sample, n_interval])
        for j in range(n_sample):
            var0to1[j, :] = np.diag(np.dot(distance_norm[i1, i0, :, :], sres3[i0, j, :, :])) # projection of the deviation vector onto the distance vector
            var1to0[j, :] = np.diag(np.dot(distance_norm[i0, i1, :, :], sres3[i1, j, :, :])) # projection of the deviation vector onto the distance vector
        
        separa_mtrx[i1, i0, :] = distance_abs[i1, i0, :]/(np.std(var0to1, axis=0)+np.std(var1to0, axis=0))

for i in range(n_sozai):
    separa_mtrx[i, i, :] = 0.0  # set diagonal elements to 0

plt.imshow(separa_mtrx[:, :, -1], cmap='gray', vmin=0, vmax=2)
plt.colorbar()
plt.title("Separation measure at 500 ms")
plt.xlabel("Material y")
plt.ylabel("Material x")
plt.xticks(np.arange(n_sozai), materials, rotation=90)
plt.yticks(np.arange(n_sozai), materials)
plt.savefig("fig5b3.pdf")
plt.show()
