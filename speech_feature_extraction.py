# COMS 6706 - Homework 1 
import parselmouth
import os
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd 
from glob import glob
from parselmouth.praat import call
 
def load_audio_files(dir):
    recordings = []
    for file in os.listdir(dir):
        if file.endswith(".wav"):
            file.append(os.path.join(dir, file))
        return recordings
    print(f"{recordings=}")

# speaking rate
    # words / duration. Indicate which method used in the submission and how we obtained the results (eg. transcription), helper scripts
    # find praat speaking rate = 6 words / 3 seconds (get praat function for input audio), calculate syllable rate, speaking rate 
def speech_rate(sound_file):
    silencedb = -50
    mindip = 2
    minpause = 0.3
    sound = parselmouth.Sound(sound_file)
    originaldur = sound.get_total_duration()
    intensity_obj = call(sound,"To Intensity", 100, 0.0) 
    start = call(intensity_obj, "Get time from frame number", 1)
    nframes = call(intensity_obj, "Get number of frames")
    end = call(intensity_obj, "Get time from frame number", nframes)

    # roughly estimate the intensity threshold
    intensity_min = call(intensity_obj, "Get minimum", 0.0, 0.0, "parabolic")
    intensity_max= call(intensity_obj, "Get maximum", 0.0, 0.0, "parabolic")
    max_99quantile_intensity = call(intensity_obj, "Get quantile", 0, 0, 0.99)
    threshold = max_99quantile_intensity + silencedb
    threshold2 = intensity_max - max_99quantile_intensity
    threshold3 = silencedb - threshold2
    if threshold < intensity_min:
        threshold = intensity_min

    # get pauses/silences and speaking time 
    textgrid = call(intensity_obj, "To TextGrid (silences)", threshold3, minpause, 0.1, "silent", "sounding")
    silencetier = call(textgrid, "Extract tier", 1)
    silencetable = call(silencetier, "Down to TableOfReal", "sounding")
    npauses = call(silencetable, "Get number of rows")
    speaking_total = 0
    for iter_pause in range(npauses):
        pause = iter_pause + 1
        beginsound = call(silencetable, "Get value", pause, 1)
        endsound = call(silencetable, "Get value", pause, 2)
        speaking_duration = endsound - beginsound
        speaking_total += speaking_duration

    intensity_matrix = call(intensity_obj, "Down to Matrix")
    sound_from_intensity_matrix = call(intensity_matrix, "To Sound (slice)", 1)
    #find intensity duration from total duration
    intensity_duration = call(sound_from_intensity_matrix, "Get total duration")
    intensity_max = call(sound_from_intensity_matrix, "Get maximum", 0, 0, "Parabolic")
    point_process_intensity = call(sound_from_intensity_matrix, "To PointProcess (extrema)", "Left", "yes", "no", "Sinc70")
    numpeaks = call(point_process_intensity, "Get number of points")
    t = [call(point_process_intensity, "Get time from index", i + 1) for i in range(numpeaks)]

    #get intensity values
    time_peaks = []
    peak_count = 0
    intensities = []
    for i in range(numpeaks):
        value = call(sound_from_intensity_matrix, "Get value at time", t[i], "Cubic")
        if value > threshold:
            peak_count += 1
            intensities.append(value)
            time_peaks.append(t[i])
    
    valid_peak_count = 0
    current_time = time_peaks[0]
    current_int = intensities[0]
    valid_time = []

    for p in range(peak_count - 1):
        following = p + 1
        following_time = time_peaks[p + 1]
        dip = call(intensity_obj, "Get minimum", current_time, time_peaks[p + 1], "None")
        diff_int = abs(current_int - dip)
        if diff_int > mindip:
            valid_peak_count += 1
            valid_time.append(time_peaks[p])
        current_time = time_peaks[following]
        current_int = call(intensity_obj, "Get value at time", time_peaks[following], "Cubic")

    pitch = sound.to_pitch_ac(0.02, 30, 4, False, 0.03, 0.25, 0.01, 0.35, 0.25, 450)
    voicedcount = 0
    voicedpeak = []

    for time in range(valid_peak_count):
        querytime = valid_time[time]
        whichinterval = call(textgrid, "Get interval at time", 1, querytime)
        whichlabel = call(textgrid, "Get label of interval", 1, whichinterval)
        value = pitch.get_value_at_time(querytime) 
        if not math.isnan(value):
            if whichlabel == "sounding":
                voicedcount += 1
                voicedpeak.append(valid_time[time])

    # calculate time correction due to shift in time for Sound object versus intensity object
    timecorrection = originaldur / intensity_duration

    # Insert voiced peaks in TextGrid
    call(textgrid, "Insert point tier", 1, "syllables")
    for i in range(len(voicedpeak)):
        position = (voicedpeak[i] * timecorrection)
        call(textgrid, "Insert point", 1, position, "")

    # return results
    if originaldur > 0 and voicedcount > 0:
        speakingrate = voicedcount / originaldur
    else: 
        speakingrate = 0.0

    # articulationrate = voicedcount / speaking_total
    # npause = npauses - 1
    # asd = speaking_total / voicedcount
    # speechrate_dictionary = {'soundname':sound_file,
    #                          'nsyll':voicedcount,
    #                          'npause': npause,
    #                          'dur(s)':originaldur,
    #                          'phonationtime(s)':intensity_duration,
    #                          'speechrate(nsyll / dur)': speakingrate,
    #                          "articulation rate(nsyll / phonationtime)":articulationrate,
    #                          "ASD(speakingtime / nsyll)":asd}
    return speakingrate

def feature_extraction(sound_file):
    sound = parselmouth.Sound(sound_file)

    #Pitch floor set at 75 Hz, pitch ceiling at 600 Hz. Mean, max, min, std.
    pitch_obj = call(sound,"To Pitch", 0.0, 75, 600) 
    # print(f"{pitch_obj=}")

    pitch_mean = call(pitch_obj, "Get mean", 0, 0, "Hertz")
    # print(f"{pitch_mean=}")
    
    pitch_max = call(pitch_obj, "Get maximum", 0.0, 0.0, "Hertz", "parabolic")
    # print(f"{pitch_max=}")
    
    pitch_min = call(pitch_obj, "Get minimum", 0.0, 0.0, "Hertz", "parabolic")
    # print(f"{pitch_min=}")

    pitch_std = call(pitch_obj, "Get standard deviation", 0.0, 0.0, "Hertz")
    # print(f"{pitch_std=}")

    # intensity (min, max, mean, sd)
    intensity_obj = call(sound,"To Intensity", 100, 0.0) 
    # print(f"{intensity_obj=}")

    #is this the energy averaging method?
    intensity_mean = call(intensity_obj, "Get mean", 0.0, 0.0, "energy")
    # print(f"{intensity_mean=}")
 
    intensity_min = call(intensity_obj, "Get minimum", 0.0, 0.0, "parabolic")
    # print(f"{intensity_min=}")

    intensity_max= call(intensity_obj, "Get maximum", 0.0, 0.0, "parabolic")
    # print(f"{intensity_max=}")

    intensity_std= call(intensity_obj, "Get standard deviation", 0.0, 0.0)
    # print(f"{intensity_std=}") 

    #speakingrate_
    speaking_rate_val = speech_rate(sound_file)

    # jitter: period floor = 0.0001s, period ceiling = 0.02s, period factor to 1.3
    point_process = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 75, 600)
    jitter = parselmouth.praat.call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)  
    # print(f"{jitter=}") 

    # shimmer: period floor = 0.0001s, period ceiling = 0.02s, period factor to 1.3, max amplitude to 1.6
    shimmer = parselmouth.praat.call([sound, point_process], "Get shimmer (local)",  0, 0, 0.0001, 0.02, 1.3, 1.6)
    # print(f"{shimmer=}") 
    
    # HNR: extract harmonicity (cc) first. Time step = 0.01, min pitch 75 hz, silence threshold to 0.1, periods per window to 1.0.
    harmonicity_obj = parselmouth.praat.call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr = call(harmonicity_obj, "Get mean", 0, 0)
    # print(f"{hnr=}") 

    return {
        "Min Pitch": pitch_min,
        "Max Pitch": pitch_max,
        "Mean Pitch": pitch_mean,
        "Sd Pitch": pitch_std, 
        "Min Intensity": intensity_min,
        "Max Intensity": intensity_max,
        "Mean Intensity": intensity_mean,
        "Sd Intensity": intensity_std,
        "Speaking Rate": speaking_rate_val,
        "Jitter": jitter,
        "Shimmer": shimmer,
        "HNR": hnr
    }

def save_features_per_file(dir):
    features_all = []

    emotion_order = ["Happy", "Angry", "Sad", "Afraid", "Surprised", "Disgusted", "Neutral"]

    for file in os.listdir(dir):
        if file.endswith(".wav"):
            feature_file = os.path.join(dir, file)
            print(f"Processing: {file}")

            try:
                features = feature_extraction(feature_file)
                emotion = file.split('.')[0].capitalize()
                features["Speech File"] = emotion
                features_all.append(features)

            except Exception as e:
                print(f"Error processing {file}: {e}")
    
    df = pd.DataFrame(features_all) 

    #order emotions in the right .csv format
    df["Speech File"] = pd.Categorical(df["Speech File"], 
                                       categories=emotion_order, 
                                       ordered=True)
    
    #sort by speech file
    df = df.sort_values("Speech File").reset_index(drop=True)

    column_order = ["Speech File", "Min Pitch", "Max Pitch", "Mean Pitch", "Sd Pitch", 
                   "Min Intensity", "Max Intensity", "Mean Intensity", "Sd Intensity",
                   "Speaking Rate", "Jitter", "Shimmer", "HNR"]
    
    df = df[column_order]

    return df

def main():
    wav_files_location = "/Users/danakurniawan/Documents/Columbia/COMS 6706 Adv Spoken Language Processing/hw1/waveforms"
    
    features_df = save_features_per_file(wav_files_location)
    features_df.to_csv("my_features.csv", index=False)
 
    print("\nFeatures extracted successfully!")
    print(f"\nShape: {features_df.shape}")
    print("\nFirst few rows:")
    print(features_df.head())

    #speaking rate relevant to main function
    print("\nSummary by Speech File (Emotion):")
    print(features_df.groupby("Speech File").mean())

    #also extract features for msp_samples
    wav_files_location = "/Users/danakurniawan/Documents/Columbia/COMS 6706 Adv Spoken Language Processing/hw1/MSP_samples"
    features_df = save_features_per_file(wav_files_location)
    features_df.to_csv("msp_features.csv", index=False)

if __name__ == "__main__":
    main()
