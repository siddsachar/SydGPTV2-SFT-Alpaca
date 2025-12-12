# SydsGPT SFT on Alpaca

A compact, GPT-style language model fine-tuned on the Alpaca (GPT-4) instruction dataset. This repo contains the complete workflow to prepare data, batch/tokenize examples, fine-tune the model, visualize training progress, evaluate validation loss, and generate example responses.

## Highlights
- Fine-tunes `SydsGPTv2` (≈164M params) with GPT-2 tokenizer (`tiktoken`).
- Instruction-format using special tags: `<|user|>` and `<|assistant|>`.
- Efficient collate function with padding/masking and optional context truncation.
- Loss visualization including smoothed curves and 2000-step averages.
- Checkpointing across epochs (2, 6, 10) for reproducible experiments.
- Simple generation demos for validation and custom prompts.

## Repository Structure
```
E:\Code\SydsGPT-FineTuning
├─ instruction-finetuning.ipynb   # Main workflow notebook
├─ data/                          # Alpaca dataset (downloaded JSON)
├─ model/
│  └─ SydsGPTv2.py                # Model definition
├─ modules/
│  ├─ Generate.py                 # Generation utilities (text↔tokens, sampling)
│  ├─ Training.py                 # Training loop (train_model_v2)
│  ├─ Loss.py                     # Validation loss utilities
│  ├─ (attention, layers, etc.)   # Building blocks
├─ sydsgpt/
│  ├─ sydsgpt_v2_164m_trained_model-11.8B.pth
│  ├─ sydsgpt_v2_164m_finetuned_alpaca_2epochs.pth
│  ├─ sydsgpt_v2_164m_finetuned_alpaca_6epochs.pth
│  └─ sydsgpt_v2_164m_finetuned_alpaca_10epochs.pth
└─ README.md                      # This file
```

## Model Configuration
The 164M configuration used throughout:
```json
{
  "vocab_size": 50257,
  "context_length": 2048,
  "embedding_dim": 768,
  "num_heads": 12,
  "num_layers": 12,
  "dropout": 0.1,
  "qkv_bias": false
}
```

## Dataset
- Source: Alpaca GPT-4 dataset (`alpaca_gpt4_data.json`).
- Downloaded automatically in the notebook to `data/alpaca_gpt4_data.json`.
- Train/test/validation split: 85%/10%/5%.
- Prompt format:
  - Input: `<|user|>\n{instruction}\n{optional_input}`
  - Target: `\n\n<|assistant|>\n{output}`

## Environment Setup
Use a Python virtual environment for isolation.
```pwsh
# Create and activate venv (Windows PowerShell)
python -m venv .venv
& .venv\Scripts\Activate.ps1

# Install core dependencies
pip install torch tiktoken matplotlib
# If training: install any additional packages required by modules
# Example: pip install galore_torch
```

## Training Workflow
The main loop is driven from `instruction-finetuning.ipynb`:
- Initializes tokenizer (`tiktoken`, GPT-2 encoding) and sets padding to `eot_token`.
- Builds `InstructionDataset` and `DataLoader` with a custom `instruction_collate_fn`:
  - Pads to batch max length, shifts targets, masks extra padding with `ignore_idx`.
  - Optionally truncates to `context_size`.
- Loads base weights into `SydsGPTv2` and sets up `GaLoreAdamW` optimizer.
- Schedules learning rate with warmup and per-epoch step counts.
- Trains via `train_model_v2(...)` with:
  - `evaluation_frequency = 2000`
  - `checkpoint_interval = 2000`
  - warmup → peak → min LR scheduling
- Saves checkpoints after major phases (2, 6, 10 epochs).

### Example: Two-Epoch Fine-Tune
- Outputs: `sydsgpt/sydsgpt_v2_164m_finetuned_alpaca_2epochs.pth`

### Example: Six-Epoch Fine-Tune
- Outputs: `sydsgpt/sydsgpt_v2_164m_finetuned_alpaca_6epochs.pth`
- Includes validation visualization and generation demos.

### Example: Ten-Epoch Fine-Tune
- Outputs: `sydsgpt/sydsgpt_v2_164m_finetuned_alpaca_10epochs.pth`
- Includes updated loss curves and final validation loss.

## Loss Visualization
The notebook includes plotting cells that:
- Smooth the loss series via moving average.
- Average training loss over 2000-step bins for clarity.
- Plot training (binned, smoothed) vs validation (smoothed) in side-by-side subplots.

To run the plots, execute the relevant cells in the notebook after training completes.

## Evaluation
- Validation loss is computed with `modules.Loss.calc_loader_loss(...)` across all validation batches.
- Example outputs are generated and compared qualitatively against ground-truth.

## Inference & Generation
Load a checkpoint and run generation on test data or custom prompts.
```python
from model.SydsGPTv2 import SydsGPTv2
import torch, tiktoken
from modules.Generate import text_to_tokens, tokens_to_text, generate

SYDSGPT_CONFIG_V2_164M = {
    "vocab_size": 50257,
    "context_length": 2048,
    "embedding_dim": 768,
    "num_heads": 12,
    "num_layers": 12,
    "dropout": 0.1,
    "qkv_bias": False,
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SydsGPTv2(SYDSGPT_CONFIG_V2_164M)
model.load_state_dict(torch.load("sydsgpt/sydsgpt_v2_164m_finetuned_alpaca_6epochs.pth", map_location=device))
model.to(device).eval()

tokenizer = tiktoken.get_encoding("gpt2")

prompt = """<|user|>
Give me exactly 3 different sentences about the Earth."""
input_tokens = text_to_tokens(prompt, tokenizer).to(device)
output_tokens = generate(
    model,
    input_tokens,
    max_new_tokens=200,
    context_size=2048,
    temperature=0.7,
    top_k=40,
    eos_id=tokenizer.eot_token,
)
text = tokens_to_text(output_tokens, tokenizer)
response = text[len(prompt):].replace("<|assistant|>", "").strip()
print(response)
```

## Uploading to Hugging Face
You can publish the checkpoint and a demo Space:

1) Model repo
```pwsh
pip install huggingface_hub
huggingface-cli login
huggingface-cli repo create your-username/sydsgpt-v2-164m-finetuned-alpaca --type model
huggingface-cli repo clone your-username/sydsgpt-v2-164m-finetuned-alpaca --type model
```
- Add files to the cloned model repo:
  - `pytorch_model.bin` (copy from `sydsgpt_v2_164m_finetuned_alpaca_6epochs.pth`)
  - `config.json` (model config as above)
  - `model.py` (defines `SydsGPTv2` class)
  - `README.md` (model card + usage)
```pwsh
git add .
git commit -m "Add model weights, config, and loader"
git push
```

2) Space demo (Gradio)
```pwsh
huggingface-cli repo create your-username/sydsgpt-v2-demo --type space --space_sdk gradio
huggingface-cli repo clone your-username/sydsgpt-v2-demo --type space
```
- In the Space repo, add at minimum:
  - `app.py` (loads model via `hf_hub_download`, provides UI)
  - `requirements.txt` (torch, tiktoken, gradio, huggingface_hub)
  - `model.py` (your `SydsGPTv2` definition or import path)
```pwsh
git add .
git commit -m "Initial demo Space"
git push
```

## .gitignore
A project `.gitignore` is included to keep the repo clean:
- Ignores caches (`__pycache__/`, `.ipynb_checkpoints/`), envs (`.venv/`), logs, builds, and large artifacts (`*.pth`, `pytorch_model.bin`, `data/`).
- Adjust as needed if you want to track datasets or certain checkpoints.

## Requirements
- Python 3.10+
- PyTorch (CPU or CUDA)
- tiktoken
- matplotlib (for plotting)
- Optional: `galore_torch` if you use the GaLore optimizer for training

## Tips & Troubleshooting
- If GPU memory is limited: reduce `batch_size`, `context_length`, or use CPU inference.
- Ensure tokenizer special tokens (`eot_token`) align with generation logic.
- For Hugging Face Spaces (CPU-only by default), keep `max_new_tokens` modest and avoid heavy custom CUDA kernels.
- If `modules.Generate` is not available in your deployment environment, inline the minimal functions needed (`text_to_tokens`, `tokens_to_text`, `generate`).

## Acknowledgements
- Alpaca dataset (GPT-4) instruction tuning inspiration.
- Open-source tooling in PyTorch and tiktoken.
