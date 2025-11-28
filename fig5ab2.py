import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import glob
#matplotlib notebook
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

def calc_meissner(data, t, dt):

	I = np.zeros((4, len(t)))
	
	for i in range(len(t)):
		if(i!=0):
			dF_dt = np.abs(data[i] - data[i-1])/(t[i]-t[i-1])

			I[0, i] = I[0, i-1] + 1*dF_dt + (-I[0, i-1]*dt/(8*1* 1e-3)) 
			I[1, i] = I[1, i-1] + 0.24*dF_dt + (-(I[1, i-1] - 0.24*0.13)*dt/(200* 1e-3) )
			I[2, i] = I[2, i-1] + 0.07*dF_dt + (-I[2, i-1]*dt/(1744.6* 1e-3))
			I[3, i] = I[0, i] 

	return I[3,:]


def calc_merkel(data, t, dt):

	I = np.zeros((4, len(t)))
	
	for i in range(len(t)):
		if(i!=0):
			dF_dt = np.abs(data[i] - data[i-1])/(t[i]-t[i-1])

			if(dF_dt < 0):
				dF_dt = 0
			I[0, i] = I[0, i-1] + 0.74*dF_dt + (-I[0, i-1]*dt/(8*1* 1e-3)) 
			I[1, i] = I[1, i-1] + 0.24*dF_dt + (-(I[1, i-1] - 0.24*0.13)*dt/(200*1* 1e-3) )
			I[2, i] = I[2, i-1] + 0.07*dF_dt + (-I[2, i-1]*dt/(1744.6*1* 1e-3))
			I[3, i] = I[0, i] +  I[1, i] +  I[2, i] 

	return I[3,:]


#path = "somewhere/"
path = os.getcwd() + "/"
dir_name = ["Al_board", "buta_omote", "buta_ura", "cork", "denim", "rubber_board", "washi", "wood_board"]
title_name = ["aluminum board", "outer leather of pigskin", "back leather of pigskin", "cork", "denim", "rubber board", "Japanese traditional paper", "wood board"]

i = 2
j = 3

dt = 0.1*1e-3
dt_data = 0.1 * 1e-3

sample_seq = np.load(path + "sample_seq.npy")
max = len(sample_seq)
test_seq = sample_seq[100:200]


n_sozai = len(dir_name)
n_sample = 100
data = np.zeros([n_sozai, n_sample, 2, 5000])

for i in range(n_sozai):
	for j in range(n_sample):
		df = pd.read_table(glob.glob(path+"tactile_data/" +dir_name[i]+ f"/data_{int(test_seq[j])}_*")[0], header=None)
		df_np = df.to_numpy().T
		in_data_0 =  df_np[:3, 3000:8000]
		nt = in_data_0.shape[1]
		T = nt*dt_data
		t_array = np.arange(nt) * dt_data

		in_data = in_data_0[0,:]
		I_merkel = calc_merkel(in_data, t_array, dt)
		I_meissner = calc_meissner(in_data, t_array, dt)
		data[i,j,0,:] = 0.01*I_merkel
		data[i,j,1,:] = 0.04*I_meissner

data_ave = np.zeros([n_sozai,2,5000])
data_ave[:,0,:] = np.mean(data[:,:,0,:], axis=1)
data_ave[:,1,:] = np.mean(data[:,:,1,:], axis=1)

distance = np.zeros([n_sozai, n_sozai, 2, 5000])
for i in range(n_sozai):
	for j in range(n_sozai):
		distance[i,j,0,:] = np.abs(data_ave[i,0,:] - data_ave[j,0,:])
		distance[i,j,1,:] = np.abs(data_ave[i,1,:] - data_ave[j,1,:])

var = np.zeros([n_sozai, 2, 5000])
var[:,0,:] = np.std(data[:,:,0,:], axis=1, keepdims=False)
var[:,1,:] = np.std(data[:,:,1,:], axis=1, keepdims=False)
separa_mtrx = np.zeros([n_sozai, n_sozai, 2, 5000])
for i0 in range(n_sozai):
	for i1 in range(n_sozai):
		separa_mtrx[i1, i0, 0, :] = distance[i1, i0, 0, :]/(var[i1, 0, :]+var[i0, 0, :])
		separa_mtrx[i1, i0, 1, :] = distance[i1, i0, 1, :]/(var[i1, 1, :]+var[i0, 1, :])

for i in range(n_sozai):
	separa_mtrx[i, i, 0, :] = 0.0  # set diagonal elements to 0
	separa_mtrx[i, i, 1, :] = 0.0  # set diagonal elements to 0

fig,axes = plt.subplots(2,4,figsize=(20,10),squeeze=False)
i0 = 0
k = 0 # 0 for Merkel, 1 for Meissner
for i1 in range(1,n_sozai): 
    separa_mtrx[i1, i0, :] = distance[i1, i0, :]/(var[i1,:]+var[i0,:])

    axes[i1//4,i1%4].plot(distance[i1, i0, k,:],'k', label='distance')
    axes[i1//4,i1%4].plot(var[i1, k, :]+var[i0, k, :],'r', label='sum of std devs')
    axes[i1//4,i1%4].plot(var[i0, k, :],'g', label='std dev of material x')
    axes[i1//4,i1%4].plot(var[i1, k, :],'b', label='std dev of material y')
    axes[i1//4,i1%4].plot(separa_mtrx[i1, i0, k, :],'m', label='separation measure')
    axes[i1//4,i1%4].set_title(f"x={title_name[i0]} and y={title_name[i1]}")
    axes[i1//4,i1%4].set_xlabel("Time (ms)")
    axes[i1//4,i1%4].set_ylabel("Distance / Standard deviation")
    axes[i1//4,i1%4].set_ylim(0, 20)
    axes[i1//4,i1%4].legend()
    axes[i1//4,i1%4].set_xlim(0, 5000)
    axes[i1//4,i1%4].set_xticks(np.arange(0, 5001, 1000))
    axes[i1//4,i1%4].set_xticklabels(np.arange(0,5001,1000)*0.1)
fig.savefig("fig5a2.pdf")
plt.tight_layout()
plt.show()

plt.imshow(separa_mtrx[:, :, k, -1], cmap='gray', vmin=0, vmax=2.0)
plt.colorbar()
plt.title("Separation measure at 500 ms")
plt.xlabel("Material y")
plt.ylabel("Material x")
plt.xticks(np.arange(n_sozai), title_name, rotation=90)
plt.yticks(np.arange(n_sozai), title_name)
plt.savefig("fig5b2.pdf")
plt.show()
#print(separa_mtrx[:, :, k, -1])


