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
#print(test_seq)

# plt.figure(figsize=(10, 5))
# plt.plot(t_array, in_data_0[0], label="0")
# plt.plot(t_array, in_data_0[1], label="1")
# plt.plot(t_array, in_data_0[2], label="2")
# plt.legend()
# plt.show()

n_sozai = len(dir_name)
n_sample = 100
sensor_data = np.zeros([n_sozai, n_sample, 5000])

for i in range(8):
	for j in range(20):
		df = pd.read_table(glob.glob(path+"tactile_data/" +dir_name[i]+ f"/data_{int(test_seq[j])}_*")[0], header=None)
		df_np = df.to_numpy().T
		in_data_0 =  df_np[:3, 3000:8000]
		sensor_data[i,j,:] = in_data_0[0,:]


orbit = np.zeros([n_sozai, 5000])
#for i in range(n_sozai):
#	orbit[i,:]=np.mean(sensor_data[i,:,:], axis=0)
orbit[:,:] = np.mean(sensor_data, axis=1)

deviation = np.zeros([n_sozai, n_sample, 5000])
for j in range(n_sample):
	deviation[:,j,:] = sensor_data[:,j,:] - orbit[:,:]

var = np.std(deviation, axis=1, keepdims=False)
print(var.shape)

distance = np.zeros([n_sozai, n_sozai, 5000])
for i in range(n_sozai):
	for j in range(n_sozai):
		distance[i,j,:] = np.abs(orbit[i,:] - orbit[j,:])

separa_mtrx = np.zeros([n_sozai, n_sozai, 5000])

fig,axes = plt.subplots(2,4,figsize=(20,10),squeeze=False)
i0 = 0
for i1 in range(1,n_sozai): 
    separa_mtrx[i1, i0, :] = distance[i1, i0, :]/(var[i1,:]+var[i0,:])

    axes[i1//4,i1%4].plot(distance[i1,i0,:],'k', label='distance')
    axes[i1//4,i1%4].plot(var[i1,:]+var[i0,:],'r', label='sum of std devs')
    axes[i1//4,i1%4].plot(var[i0,:],'g', label='std dev of material x')
    axes[i1//4,i1%4].plot(var[i1,:],'b', label='std dev of material y')
    axes[i1//4,i1%4].plot(separa_mtrx[i1, i0, :],'m', label='separation measure')
    axes[i1//4,i1%4].set_title(f"x={title_name[i0]} and y={title_name[i1]}")
    axes[i1//4,i1%4].set_xlabel("Time (ms)")
    axes[i1//4,i1%4].set_ylabel("Distance / Standard deviation")
    axes[i1//4,i1%4].set_ylim(0, 1)
    axes[i1//4,i1%4].set_xlim(0, 5000)
    axes[i1//4,i1%4].set_xticks(np.arange(0, 5001, 1000))
    axes[i1//4,i1%4].set_xticklabels(np.arange(0,5001,1000)*0.1)
    axes[i1//4,i1%4].legend()
fig.savefig("fig5a1.pdf")
plt.tight_layout()
plt.show()

for i0 in range(1, n_sozai):
    for i1 in range(n_sozai):        
        separa_mtrx[i1, i0, :] = distance[i1, i0, :]/(var[i1,:]+var[i0,:])


for i in range(n_sozai):
    separa_mtrx[i, i, :] = 0.0  # set diagonal elements to 0

plt.imshow(separa_mtrx[:, :, -1], cmap='gray', vmin=0, vmax=0.2)
plt.colorbar()
plt.title("Separation measure at 500 ms")
plt.xlabel("Material y")
plt.ylabel("Material x")
plt.xticks(np.arange(n_sozai), title_name, rotation=90)
plt.yticks(np.arange(n_sozai), title_name)
plt.savefig("fig5b1.pdf")
plt.show()
