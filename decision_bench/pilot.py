"""Run a pinned baseline, a single Halo SFT job, and a paired evaluation on one GPU."""
import modal
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL='meta-models/Muse-Glimmer-30B'
REVISION='1297fd7dfeac4598948a5d15886968435c81c2b7'
MOUNT='/mnt/decision'
app=modal.App('halo-glimmer-pilot')
volume=modal.Volume.from_name('halo-glimmer-decision-dec2026')
image=(modal.Image.from_registry('public.ecr.aws/whitecircle/halo:blackwell-1.3.0')
       .entrypoint([])
       .env({'PYTHONPATH':'/halo-entry:/workspace','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
             'HF_HOME':MOUNT,'HF_HUB_CACHE':MOUNT+'/hub','WANDB_MODE':'disabled',
             'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','TOKENIZERS_PARALLELISM':'false'}))
for directory in ['halo','scripts','jinja-templates','decision_bench']:
    image=image.add_local_dir(ROOT/directory,'/halo-entry/'+directory,ignore=['**/__pycache__/**','**/*.pyc'])
recipe='examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml'
image=image.add_local_file(ROOT/recipe,'/halo-entry/'+recipe)

@app.function(image=image,gpu='B200',cpu=6,memory=32768,timeout=4400,volumes={MOUNT:volume},retries=0)
def run(pilot_name):
    import json
    import os
    import subprocess
    import sys
    import time
    import yaml
    from huggingface_hub import snapshot_download
    src=Path('/halo-entry')
    os.chdir(src)
    base=snapshot_download(MODEL,revision=REVISION,cache_dir=MOUNT+'/hub',local_files_only=True)
    dst=Path(MOUNT)/'experiments'/pilot_name
    dst.mkdir(parents=True,exist_ok=True)
    template=src/'jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja'
    evaluate=[sys.executable,str(src/'decision_bench/evaluate_glimmer.py'),base,str(template)]
    checkpoints=dst/'adapter'
    summary={}
    def step(name, cmd):
        start=time.monotonic()
        try:
            subprocess.run([str(x) for x in cmd],check=True)
        finally:
            summary[name]=round(time.monotonic()-start,3)
            (dst/'times.json').write_text(json.dumps(summary))
            volume.commit()
    def valid_result(file):
        return file.is_file() and len(file.read_text().splitlines())==234
    if not valid_result(dst/'base.jsonl'):
        step('base_evaluation',evaluate+[dst/'base.jsonl'])
    step('build_data',[sys.executable,src/'decision_bench/cases.py',dst/'data'])
    config=yaml.safe_load((src/recipe).read_text())
    config.update(model_name_or_path=base, dataset=[str(dst/'data'/'training.jsonl')],
                  chat_template=str(template), output_dir=str(checkpoints),
                  use_peft=True,lora_r=16,lora_alpha=32,learning_rate=0.00012,
                  per_device_train_batch_size=4,gradient_accumulation_steps=2,
                  num_train_epochs=1.0,max_length=384,warmup_steps=4,
                  test_size=0.025,eval_strategy='no',save_strategy='no',
                  report_to='none',logging_steps=5,dataloader_num_workers=0,
                  seed=604,data_seed=604,bf16=True)
    cfg=dst/'pilot.yaml'
    cfg.write_text(yaml.safe_dump(config,sort_keys=False))
    if not (checkpoints/'adapter_model.safetensors').exists():
        step('halo_sft',[sys.executable,src/'scripts/training/sft.py',cfg])
    if not (checkpoints/'adapter_config.json').exists(): raise RuntimeError('Halo did not write a PEFT adapter.')
    if not valid_result(dst/'trained.jsonl'):
        step('trained_evaluation',evaluate+[dst/'trained.jsonl','--adapter',checkpoints])
    return summary

@app.local_entrypoint()
def main(pilot_name: str='pilot-v1'):
    print(run.remote(pilot_name))
