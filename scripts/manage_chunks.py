#to manage outputs of chunked execution + results analysis
import pickle
import pandas as pd
from paths import DatasetPaths,  VIDEOS_SAMPLE_1000, CT_NOVTT
import os
import itertools

def merge_transcript_chunks(dir, num_chunks:int):

    merged = {}
    for i in range(num_chunks):  
        with open(f'{dir.transcript_simple}/transcript_chunk{i}.pkl', 'rb') as f:
            merged.update(pickle.load(f))

    with open(f'{dir.transcript_simple}/transcript', 'wb') as f:
        pickle.dump(merged, f)
   
    print(f"Totale trascrizioni unite: {len(merged)}")
    


def analyse_processed_mixed_1000(merged):
    """creates a csv with id and labels of videos that were sucessfully processed for images nd transcript, and that can be used for classification """
    
        #ricorda che merged è un unico dict con key video id, value transcript
        
    merged_ids =[]
    
    for k,v in merged.items():
        merged_ids.append({"video_id": k})
    
    merged_ids_df = pd.DataFrame(merged_ids, columns = ["video_id"])
    rows, columns = merged_ids_df.shape
    print(f"number of rows in merged: {rows}")

    merged_ids_df["video_id"] = merged_ids_df["video_id"].str.replace(".mp4", "", regex=False)
    #load csv with labels of the raw sample
    raw_sample = pd.read_csv("/leonardo_work/IscrC_MARGOT/dataset/labels/mixed_sample_1000.csv")
    
    raw_sample = raw_sample.astype({"video_id":str})
    merged_ids_df = merged_ids_df.astype({"video_id":str})

    valid_sample = pd.merge(raw_sample, merged_ids_df, on="video_id", how="inner")
    valid_rows, c = valid_sample.shape
    print(f"number of rows in valid: {valid_rows}")
    print(f"number of columns in valid: {c}")
    num_ct = valid_sample.groupby(["label"]).count()
    print(f"number of cts in valid sample: {num_ct}")

def merge_classification_chunks(dir: DatasetPaths):
    """unisce con outer join tutti i file che nella stessa cartella (dataset) hanno lo stesso tipo di configurazione"""
    filenames = os.listdir(DatasetPaths.results)
    #filenames = ['classification_t_simple', 'classification_it_concat_simple_trnsntv2', 'classification_t_definition','classification_it_concat_definition_trnsntv2']
    filenames = sorted(filenames)
    #print(filenames)
    # empty list to store results
    result = []
    def prefix(string):
        pieces = string.split('_')
        return pieces[: (len(pieces)-3)]
    # groupby with lambda function to extract prefix
    iterator = itertools.groupby(filenames, prefix)

    for f, group in iterator:
        result.append(list(group))

    #print(result)
    for group in result:
        dataframes = []
        for f in group:
            pd.read_csv



if __name__ == "__main__":
    #merge_transcript_chunks(CT_NOVTT, 10)
    merge_classification_chunks()