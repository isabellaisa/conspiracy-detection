from path import Path
import traceback
import os
import gc
import torch
import av
import pandas as pd
import pickle
import tarfile
from transformers import AutoProcessor, AutoModelForMultimodalLM
from prompt import Prompt, PROMPTS
from chat import ChatHistory
from paths import DatasetPaths, VIDEOS_SAMPLE_1000, CT_NOVTT
from create_datasets import get_unclassified_ids


DATASET_METRICS = "/leonardo_work/IscrC_MARGOT/igugliel/dataset_metrics"

PROBLEMS_LOG = "/leonardo_work/IscrC_MARGOT/igugliel/classification_results/problems.txt"
GEMMA_4B_ID = f"{os.environ['FAST']}/models/gemma-4-E4B-it" 
QWEN_8B_ID = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_32B_ID = "Qwen/Qwen3-VL-32B-Instruct"
GEMMA_31B_ID = "google/gemma-4-31B-it"



class LLMClassifier:

  def __init__(self, model_id, model_name):
    
    self.processor = AutoProcessor.from_pretrained(model_id)
    self.model = AutoModelForMultimodalLM.from_pretrained(
      model_id,
      dtype="auto",
      device_map="auto",
    ).eval()
    self.model_name = model_name
    

#TODO: sostituire iterazione su elenco transcript con iterazione su id validi
# NOTA: UN ALTRO MODO PER FORZARE UNA RISPOSTA BINARIA è IMPOSTARE MAX NEW TOKENS = 1. QUESTO PERO NON VA BENE SE 
# DEVO GENERARE UN OUTPUT PIU COMPLESSO CON SPIEGAZIONI
  def get_model_response(self, chat_history, metadata={}):

    inputs = self.processor.apply_chat_template(
      chat_history,
      tokenize=True,
      return_dict=True,
      return_tensors="pt",
      add_generation_prompt=True,
      processor_kwargs ={
        "do_sample_frames":False,
        "video_metadata" : [metadata]
      }
      
      
    ).to(self.model.device)

    # with torch.no_grad():
    with torch.inference_mode():
      outputs =self.model.generate(**inputs, max_new_tokens=140, do_sample=False)
    
    
    
    generated_ids = outputs[:, inputs["input_ids"].shape[-1]:]
    response = self.processor.decode(generated_ids[0], skip_special_tokens=True)

    del outputs, inputs, generated_ids
    gc.collect()
    torch.cuda.empty_cache()

    return response

  def handle_exception(self, e: Exception, problematic_videos: set, video_id):
      traceback.print_exc()
      print(e)
      problematic_videos.add(video_id)
      gc.collect()
      torch.cuda.empty_cache()

  def save_results(self, results_save_path: Path, classification: list):
    """appends classification results to the given csv. if csv does not exist, it creates a new one"""
    if results_save_path.exists():
    
      results_file = pd.read_csv(results_save_path)
      new_results = pd.DataFrame(classification, columns = ["video_id", f"classification_{self.model_name}"])
      # to be sure: cast video_id to string on both dataframes
      results_file = results_file.astype({"video_id":str})
      new_results = new_results.astype({"video_id":str})
      df = results_file.merge(new_results, how="outer", on="video_id")
    else:
      df = pd.DataFrame(classification, columns = ["video_id", f"classification_{self.model_name}"])
    
    df.to_csv(results_save_path, index = False)


  def transcript_classification(self, prompt:Prompt, dataset_paths:DatasetPaths):
  
    simple_transcript = dataset_paths.transcript_simple / "transcript"
    with open(simple_transcript, "rb") as pk:
      transcripts_dict = pickle.load(pk)

    classification = []
    problematic_videos = set()

    for key, value in transcripts_dict.items():
      try:
        ch = ChatHistory.init_chat_history_t(value, prompt.prompt_body)
        response = self.get_model_response(ch)
        classification.append({"video_id": key, f"classification_{self.model_name}": response})
      except Exception as e:
        self.handle_exception(e, problematic_videos, key)

    print(f"videos that threw exceptions - not classified videos \n {problematic_videos} ")
    results_file_path = Path(f"{dataset_paths.results}/classification_t_{prompt.prompt_type.value}")
    self.save_results(results_file_path, classification)

  def video_classification(self, prompt:Prompt, dataset_paths:DatasetPaths):
    #in realta non dovrei usare le key del transcript come indice perchè potrebbe non esserci un transcript, nella versione finale iterare sulla cartella contenente i video
    simple_transcript = dataset_paths.transcript_simple / "transcript"
    with open(simple_transcript, "rb") as pk:
      transcripts_dict = pickle.load(pk)

    classification = []
    problematic_videos = []
    
    for key in transcripts_dict.keys():
      try:
        video_path = dataset_paths.raw_videos / key
        print(video_path, flush=True)
        ch, metadata = ChatHistory.init_chat_history_v(str(video_path), prompt.prompt_body)
        response = self.get_model_response(ch, metadata)
        print(response, flush=True)
        classification.append({"video_id": key, f"classification_{self.model_name}": response})
      except Exception as e :
        self.handle_exception(e, problematic_videos, key)
      
    # with open(PROBLEMS_LOG, "a") as f:
    #   f.write("\n".join(problematic_videos))
    print(f"videos that threw exceptions - not classified videos \n {problematic_videos} ")
    results_file_path = Path(f"{dataset_paths.results}/classification_v_{prompt.prompt_type.value}")
    
    self.save_results(results_file_path, classification)



  def vt_classification(self, prompt:Prompt, dataset_paths:DatasetPaths):

    simple_transcript = dataset_paths.transcript_simple / "transcript"
    with open(simple_transcript, "rb") as pk:
        transcripts_dict = pickle.load(pk)
    
    classification = []
    problematic_videos = []

    for key, value in transcripts_dict.items():
      try:
        video_path = dataset_paths.raw_videos / key
        
        ch, metadata = ChatHistory.init_chat_history_vt(str(video_path), value, prompt.prompt_body)
        response = self.get_model_response(ch, metadata)
        classification.append({"video_id": key, f"classification_{self.model_name}": response})
      except Exception as e :
        self.handle_exception(e, problematic_videos, key)
    
    # with open(PROBLEMS_LOG, "a") as f:
    #   f.write("\n".join(problematic_videos))
    print(f"videos that threw exceptions - not classified videos \n {problematic_videos} ")
    results_file_path = Path(f"{dataset_paths.results}/classification_vt_{prompt.prompt_type.value}")
    self.save_results(results_file_path, classification)
  
  
  
  
  def it_classification(self, keyframes_dir:Path, prompt:Prompt, dataset_paths:DatasetPaths):
    """ testo e immagini con timestamp ma non concatenati
        keyframes_dir è la directory del tipo di frames che si vogliono utilizzare """
    
    keyframes_type = keyframes_dir.stem
    classification = []
    problematic_videos=[]  
    results_file_path = Path(f"{dataset_paths.results}/classification_it_{prompt.prompt_type.value}_{keyframes_type}")
    
    for file in dataset_paths.transcript_timestamped.iterdir():
      
      video_id = Path(file).stem
      
      try:
        keyframes = str(keyframes_dir / "frames" / f"{video_id}.tar")
        keyframes_ts = str(keyframes_dir/ f"{video_id}.csv")
        ch = ChatHistory.init_chat_history_it(keyframes, keyframes_ts, file, prompt.prompt_body)
        response = self.get_model_response(ch)
        print(f"video id: {video_id}, classification:{response}")
        classification.append({"video_id": video_id, f"classification_{self.model_name}": response})
      
      except Exception as e :
        print(f"problem with video {video_id} \n chat history passed: {ch}")
        self.handle_exception(e, problematic_videos, video_id)
        
    # with open(PROBLEMS_LOG, "a") as f:
    #   f.write("\n".join(problematic_videos))
    print(f"videos that threw exceptions - not classified videos \n {problematic_videos} ")
    self.save_results(results_file_path, classification)
    
  def it_classification(self, keyframes_dir:Path, prompt:Prompt, dataset_paths:DatasetPaths, unclass_ids):
    keyframes_type = keyframes_dir.stem
    classification = []
    problematic_videos = set()  
    results_file_path = Path(f"{dataset_paths.results}/classification_it_{prompt.prompt_type.value}_{keyframes_type}_unclassif")
    
    for id in unclass_ids:

      file = Path(dataset_paths.transcript_timestamped / f"{id}.csv" )
      
      video_id = id
      
      try:
        keyframes = str(keyframes_dir / "frames" / f"{video_id}.tar")
        keyframes_ts = str(keyframes_dir/ f"{video_id}.csv")
        ch = ChatHistory.init_chat_history_it(keyframes, keyframes_ts, file, prompt.prompt_body)
        response = self.get_model_response(ch)
        print(f"video id: {video_id}, classification:{response}")
        classification.append({"video_id": video_id, f"classification_{self.model_name}": response})
      
      except Exception as e :
        print(f"problem with video {video_id} \n chat history passed: {ch}")
        self.handle_exception(e, problematic_videos, video_id)
        
    # with open(PROBLEMS_LOG, "a") as f:
    #   f.write("\n".join(problematic_videos))
    print(f"videos that threw exceptions - not classified videos \n {problematic_videos} ")
    self.save_results(results_file_path, classification)

  #keyframes dir e concat dir sono per scegliere se usare i frame shotbased o iframe
  def it_concat_classification(self, keyframes_dir:Path, concat_dir:Path, prompt:Prompt, dataset_paths:DatasetPaths):
    
    keyframes_type = keyframes_dir.stem
    classification = []
    problematic_videos=set()   

    for file in concat_dir.iterdir():
      video_id = Path(file).stem
      try:
        
        #GET THE FOLDER WITH THE IMAGES
        keyframes = str(keyframes_dir/"frames"/ f"{video_id}.tar")
        
        ch = ChatHistory.init_chat_history_it_concat(keyframes, file, prompt.prompt_body)
        response = self.get_model_response(ch)
        classification.append({"video_id": video_id, f"classification_{self.model_name}": response})
      except Exception as e :
        self.handle_exception(e, problematic_videos, video_id)
    
    # with open(PROBLEMS_LOG, "a") as f:
    #   f.write("\n".join(problematic_videos))
    print(f"videos that threw exceptions - not classified videos \n {problematic_videos} ")
    results_file_path = Path(f"{dataset_paths.results}/classification_it_concat_{prompt.prompt_type.value}_{keyframes_type}")
    self.save_results(results_file_path, classification)


def main():
  qwen32B_classifier = LLMClassifier(QWEN_32B_ID,"qwen3VL_32BI")
  unclass_ids = get_unclassified_ids("classification_results_hightemp/CT_NOVTT_video", "dataset_metrics/CT_NOVTT_video_processed_ids" )
  print(f"unclass_ids before classification: {unclass_ids}")
  qwen32B_classifier.it_classification(CT_NOVTT.shotbased, PROMPTS[0], CT_NOVTT, unclass_ids)

  #it_classification(model, processor, VIDEOS_SAMPLE_1000.shotbased, PROMPTS[0], VIDEOS_SAMPLE_1000, "qwen3VL_32BI")
  # ch = ChatHistory.init_chat_history_test("qual è la capitale dell'italia?")
  # res = get_model_response(ch, model, processor)
  # print(res)

  

  

  
  


if __name__ == "__main__":
  main()



