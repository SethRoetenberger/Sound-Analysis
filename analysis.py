import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob 
import librosa
import librosa.display
import IPython.display as ipd

#file = glob.glob(r"D:\VSCode_Projects\Wave Analysis\042526_134956_Tr2.WAV")
#y, sr = librosa.load(file[0])

#loading 1 file
file = r"D:\VSCode_Projects\Wave Analysis\042526_134956_Tr2.WAV"
y, sr = librosa.load(file)

print(f'y: {y[:10]}')
print(f'shape y: {y.shape}')
print(f'sr: {sr}')

y_trimmed, _ = librosa.effects.trim(y, top_db=40)

def multiplot(data1,data2):
    #plotting multiple graphs
    fig, plots = plt.subplots(2,1,figsize=(10,10))

    plots[0].plot(data1, lw=1)
    plots[0].set_title('Trimmed Audio')
    plots[0].set_xlabel("Time (seconds)")
    plots[1].plot(data2, lw=1)
    plots[1].set_title('Raw Audio')
    plots[1].set_xlabel("Time (seconds)")
    plt.show()

def onePlot(data):
    #plotting 1 graph
    plt.figure(figsize=(10,6))
    plt.plot(data,lw=1)
    plt.title("audio")
    plt.xlabel("Time (seconds)")
    plt.show()

def rangePlot(data, start, end):
    #plotting 1 graph range
    plt.figure(figsize=(10,6))
    plt.plot(data[start:end],lw=1)
    plt.title("audio")
    plt.xlabel("Time (seconds)")
    plt.show()

def spectogram(data):
    D = librosa.stft(data)
    S_db = librosa.amplitude_to_db(np.abs(D),ref=np.max)

    fig, ax = plt.subplots(figsize=(10,5))
    img = librosa.display.specshow(S_db, x_axis="time",y_axis="log", ax=ax)

    ax.set_title("Spectrogram (dB)")

    fig.colorbar(img, ax=ax, format="%+2.0f dB")

    plt.show()

def spectogramMel(data):
    D = librosa.feature.melspectrogram(y=data,sr=sr,n_mels=128)
    S_db = librosa.power_to_db(D,ref=np.max)

    fig, ax = plt.subplots(figsize=(10,5))
    img = librosa.display.specshow(S_db, x_axis="time",y_axis="log", ax=ax)

    ax.set_title("Mel Spectrogram (dB)")
    ax.set_xlabel("Time (s)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    plt.show()

spectogramMel(y_trimmed)
#spectogram(y)
#multiplot(y,y_trimmed)
#onePlot(y)
#rangePlot(y)