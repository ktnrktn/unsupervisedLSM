import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import glob
#matplotlib notebook
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42


path = os.getcwd() + "/"
#path = 'somewhere/'
dir_name = ["Al_board", "buta_omote", "buta_ura", "cork", "denim", "rubber_board", "washi", "wood_board"]
title_name = ["aluminum", "outer leather of pigskin", "back leather of pigskin", "cork", "denim", "rubber board", "Japanese traditional paper", "wood board"]

i = 2
j = 3

dt = 0.1*1e-3
dt_data = 0.1 * 1e-3


# plt.figure(figsize=(10, 5))
# plt.plot(t_array, in_data_0[0], label="0")
# plt.plot(t_array, in_data_0[1], label="1")
# plt.plot(t_array, in_data_0[2], label="2")
# plt.legend()
# plt.show()

nt = 5000
clr =["r","g","b"]
fig,axes = plt.subplots(2,4,figsize=(20,10),squeeze=False)
sig_flc = np.zeros(8)
for i in range(8):
	fft_ave = np.zeros(nt,dtype=np.complex128)
	fft_std = np.zeros(nt,dtype=np.complex128)
	for j in range(20):
		df = pd.read_table(glob.glob(path+"tactile_data/" +dir_name[i]+ f"/data_{int(j+1)}_*")[0], header=None)
		df_np = df.to_numpy().T
		in_data_0 =  df_np[:3, 3000:8000]
		nt = in_data_0.shape[1]
		T = nt*dt_data
		t_array = np.arange(nt) * dt_data
		fft_0 = np.fft.fft(in_data_0, axis=1)
		freq = np.fft.fftfreq(nt, d=dt_data)
		fft_0[:, np.abs(freq) < 2] = 0
		#in_data_0 = np.fft.ifft(fft_0, axis=1).real
		fft_ave += np.abs(fft_0)[0,:]/20
		fft_std += np.abs(fft_0)[0,:]**2/20
		for k in range(3):
			if k==0:	
				axes[i//4,i%4].plot(freq[:nt//2], np.abs(fft_0)[k,:nt//2]**2, color=clr[k], alpha=0.1,label=f"sensor {k+1}")
	axes[i//4,i%4].plot(freq[:nt//2], fft_ave[:nt//2]**2, color="r", label="average")
	fft_std = np.sqrt(fft_std - np.abs(fft_ave)**2)
	#axes[i//4,i%4].plot(freq[:nt//2], np.abs(fft_ave)[:nt//2]+fft_std[:nt//2], color="k", label="std")
	#axes[i//4,i%4].plot(freq[:nt//2], np.abs(fft_ave)[:nt//2]-fft_std[:nt//2], color="k", label="std")
	#sig_flc[i] = np.mean(fft_std[0:50])
	sig_flc[i] = np.mean(fft_ave[10:20])
	#print(freq[25:50])
	axes[i//4,i%4].set_title(title_name[i])
	axes[i//4,i%4].set_ylim([0,100])
	axes[i//4,i%4].set_xlim([0,100])
fig.savefig("fig7a.pdf")
plt.show()

#print(sig_flc)
order = sig_flc.argsort()
print(order)
a=np.array(title_name)
print(a[order])
plt.bar(np.arange(8), sig_flc[order])
plt.xticks(np.arange(8), a[order], rotation=30)
#print(np.array(order).dtype)
#plt.xticks(np.array(order), title_name[order], rotation=30)
plt.ylabel("cumulative power of mid frequency (20-40Hz) ")
plt.tight_layout()
plt.savefig("fig7b.pdf")
plt.show()