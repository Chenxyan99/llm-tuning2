Copilot Prompt: LinUpper Dynamic Loss Reweighting for LLM Fine-Tuning

You are implementing a supervised fine-tuning training loop for a large language model. The base loss is standard cross-entropy (CE). Instead of plain CE, we want to apply LinUpper dynamic sample reweighting (dynamic loss-based sample reweighting) as in the ICLR 2025 paper “Dynamic Loss-Based Sample Reweighting for Improved Large Language Model Pretraining”.

Implement the reweighting module and integrate it into the training step. Use the following design:

Goal
Compute per-sample loss, then apply LinUpper to compute dynamic weights based on the current loss values, then compute the weighted loss and perform backpropagation.

Key details and parameters

batch_size = 1

delta = 1.0 (LinUpper offset and implicit upper bound)

Use a temperature schedule r that smoothly transitions from 1.0 → 0.1 across training steps

Compute per-sample loss from logits

Normalize loss values within batch

LinUpper raw weight: w_i = min(norm_loss_i + delta, delta)

Use exponential scaling with temperature:
scaled = exp((raw_weights - max(raw_weights)) / r)

Normalize scaled weights to sum to one

Final loss: loss = sum(weights * sample_loss)

Temperature schedule
Example schedule functions (include one):

def r_scheduler(step, total_steps):
    # implement linear or cosine schedule from 1.0 to 0.1


Task
Write Python code (PyTorch and HuggingFace compatible) that implements:

Per-sample loss extraction

LinUpper weight computation

Temperature scheduling

Weighted loss aggregation

Backprop and optimizer step

Include comments to explain each section.

Implementation directions

Include code sections:

1) Imports and utility functions
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


Add a utility function for temperature scheduling:

# Temperature scheduler (linear or cosine)
def r_scheduler(step, total_steps):
    # linear schedule from 1.0 to 0.1
    start_r = 1.0
    end_r   = 0.1
    frac = min(step / total_steps, 1.0)
    return start_r + frac * (end_r - start_r)


Alternatively provide a cosine schedule version.

2) Per-sample loss computation
# Forward pass
outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
# Calculate token-level loss with no reduction
loss_values = F.cross_entropy(
    outputs.logits.view(-1, outputs.logits.size(-1)),
    labels.view(-1),
    reduction="none"
)
# Reduce to sample-level loss (mean over tokens)
sample_loss = loss_values.view(batch_size, -1).mean(dim=1)

3) Normalize loss values
min_l = sample_loss.min()
max_l = sample_loss.max()
norm_loss = (sample_loss - min_l) / (max_l - min_l + 1e-8)

4) LinUpper raw weight computation
delta = 1.0
raw_weights = torch.minimum(norm_loss + delta, torch.full_like(norm_loss, delta))

5) Apply temperature scaling and normalization
r = r_scheduler(current_step, total_training_steps)
scaled = torch.exp((raw_weights - raw_weights.max()) / r)
weights = scaled / scaled.sum()

6) Weighted loss and backpropagation
weighted_loss = (weights * sample_loss).sum()
weighted_loss.backward()
optimizer.step()
scheduler.step()

7) Logging and monitoring

Add logging of:

print(f"step {step}, weighted_loss {weighted_loss.item():.4f}, "
      f"avg_norm_loss {norm_loss.mean().item():.4f}, "
      f"mean_weight {weights.mean().item():.4f}, r {r:.4f}")

Notes and constraints

The implementation must compute individual sample loss from the model logits

Use LinUpper reweighting with delta = 1.0

Temperature schedule must run from 1.0 → 0.1 across total training steps

Ensure correct normalization of weights

Use PyTorch backward and optimizer logic

Provide clear comments for each major section

Desired outcome

Copilot should generate:

A utility for LinUpper dynamic reweighting with scheduling

An updated training loop using the dynamic weighted loss

Clear variable names: sample_loss, norm_loss, raw_weights, weights, weighted_loss

Inline comments explaining each step