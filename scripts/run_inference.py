from paths import DatasetPaths, CT_NOVTT, VIDEOS_SAMPLE_1000
from inference import LLMClassifier
from prompt import Prompt
import os
import torch
import gc
import traceback
import argparse

OOM_LOG = "/leonardo_work/IscrC_MARGOT/igugliel/classification_results/oom_log.txt"
PROBLEMS_LOG = "/leonardo_work/IscrC_MARGOT/igugliel/classification_results/problems.txt"
#MODEL_ID = f"{os.environ['FAST']}/models/gemma-4-E4B-it"
# MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
#MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"
# in totale devo eseguire 14 funzioni - 7 simple, 7 con def. dato che non posso dividerei in chunk i video per il modo in cui ho scritto le funzioni 
# di inferenza (capire se è possibile modificare questa cosa senza disruggere il progetto) posso almeno spostare ogni funzione su un job diverso. 
# la funzione run inference può avere un case switch con id dei chingk, in base a id esegeu funzione diversa?

def run_inference_chunked(dir: DatasetPaths, model_name:str, model_id:str, chunk_id: int = 0, num_chunks: int = 1):
    
    dir.ensure_dirs()
    
    #load the model
    classifier = LLMClassifier(model_id, model_name)
    simple_prompt = Prompt(False, False)
    def_prompt = Prompt(True, False)
    

    
    tasks = {
        0: lambda : classifier.transcript_classification( simple_prompt, dir),
        1: lambda: classifier.transcript_classification(def_prompt , dir),
        2: lambda: classifier.video_classification(simple_prompt, dir),
        3: lambda: classifier.video_classification(def_prompt, dir),
        4: lambda: classifier.vt_classification(simple_prompt, dir),
        5: lambda: classifier.vt_classification(def_prompt, dir),
        6: lambda: classifier.it_classification(dir.iframes, simple_prompt, dir) ,
        7: lambda: classifier.it_classification(dir.iframes, def_prompt, dir),
        8: lambda: classifier.it_classification(dir.shotbased, simple_prompt, dir) ,
        9: lambda: classifier.it_classification(dir.shotbased, def_prompt, dir),
        10: lambda: classifier.it_concat_classification(dir.iframes, dir.concat_iframes, simple_prompt, dir) ,
        11: lambda: classifier.it_concat_classification(dir.iframes, dir.concat_iframes, def_prompt, dir),
        12: lambda: classifier.it_concat_classification(dir.shotbased, dir.concat_shotbased, simple_prompt, dir),
        13: lambda: classifier.it_concat_classification(dir.shotbased, dir.concat_shotbased, def_prompt, dir),
        14: lambda: classifier.it_classification(dir.trnsntv2, simple_prompt, dir),
        15: lambda: classifier.it_classification(dir.trnsntv2, def_prompt, dir),
        16: lambda: classifier.it_concat_classification(dir.trnsntv2, dir.concat_trnsntv2, simple_prompt, dir),
        17: lambda: classifier.it_concat_classification(dir.trnsntv2, dir.concat_trnsntv2, def_prompt, dir)
        
    }

    problem_tasks = {

        0: lambda: classifier.it_concat_classification(dir.iframes, dir.concat_iframes, simple_prompt, dir) ,
        1: lambda: classifier.it_concat_classification(dir.iframes, dir.concat_iframes, def_prompt, dir),
        2: lambda: classifier.it_concat_classification(dir.shotbased, dir.concat_shotbased, simple_prompt, dir),
        3: lambda: classifier.it_concat_classification(dir.shotbased, dir.concat_shotbased, def_prompt, dir),
        4: lambda: classifier.it_concat_classification(dir.trnsntv2, dir.concat_trnsntv2, simple_prompt, dir),
        5: lambda: classifier.it_concat_classification(dir.trnsntv2, dir.concat_trnsntv2, def_prompt, dir),
        6: lambda: classifier.it_classification(dir.iframes, simple_prompt, dir) ,
        7: lambda: classifier.it_classification(dir.iframes, def_prompt, dir),
        8: lambda: classifier.it_classification(dir.shotbased, simple_prompt, dir) ,
        9: lambda: classifier.it_classification(dir.shotbased, def_prompt, dir),
        10: lambda: classifier.it_classification(dir.trnsntv2, simple_prompt, dir),
        11: lambda: classifier.it_classification(dir.trnsntv2, def_prompt, dir),

    }


    try :
        #tasks[chunk_id]()
        problem_tasks[chunk_id]()
    except torch.cuda.OutOfMemoryError:
       #log_failure(video_id, "oom")
       with open(OOM_LOG, "a") as p:
           p.write(f"oom error at chunk {chunk_id}. trace: {traceback.print_exc()}")
       gc.collect()
       torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk_id", type=int, default=0)
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model_name")
    args = parser.parse_args()

    DATASETS = {"VIDEOS_1000": VIDEOS_SAMPLE_1000, "CT_NOVTT": CT_NOVTT}
    dataset = DATASETS[args.dataset]
    MODELS = {
        "gemma4_E4B": f"{os.environ['FAST']}/models/gemma-4-E4B-it",
        "gemma4_31BIT": "google/gemma-4-31B-it", 
        "qwen3VL_8BI": "Qwen/Qwen3-VL-8B-Instruct",
        "qwen3VL_32BI": "Qwen/Qwen3-VL-32B-Instruct",

    }
    # model_name = "qwen3VL_8BI"
    model_name = args.model_name
    model_id = MODELS[model_name]
    
    # model_name = "qwen3VL_32BI"
    run_inference_chunked(dataset, model_name, model_id, chunk_id=args.chunk_id, num_chunks=args.num_chunks)