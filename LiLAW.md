Prompt: Implement LiLAW Loss Weighting Module (Lightweight Learnable Adaptive Weighting)

We want to add LiLAW (Lightweight Learnable Adaptive Weighting) into our training pipeline. This is a sample loss weighting method that dynamically adjusts per-sample weights based on model softmax confidence and meta-learns three parameters via a validation mini-batch after each training mini-batch. LiLAW uses only three trainable parameters and does not require running multiple models or RL.

Formula and Weight Functions

Define for each training sample 
𝑖
i:

𝑠
𝑖
=
softmax
(
𝑓
𝜃
(
𝑥
𝑖
)
)
s
i
	​

=softmax(f
θ
	​

(x
i
	​

))

𝑠
𝑖
[
𝑦
𝑖
~
]
s
i
	​

[
y
i
	​

	​

]: softmax score at the observed label

max
⁡
(
𝑠
𝑖
)
max(s
i
	​

): maximum softmax score across classes

Three weight components with learnable parameters 
𝛼
,
𝛽
,
𝛿
α,β,δ:

Alpha weight (emphasize unconfident/incorrect samples):

𝑊
𝛼
(
𝑠
𝑖
,
𝑦
𝑖
~
)
=
𝜎
(
𝛼
⋅
𝑠
𝑖
[
𝑦
𝑖
~
]
−
max
⁡
(
𝑠
𝑖
)
)
W
α
	​

(s
i
	​

,
y
i
	​

	​

)=σ(α⋅s
i
	​

[
y
i
	​

	​

]−max(s
i
	​

))

Beta weight (emphasize confident/correct samples):

𝑊
𝛽
(
𝑠
𝑖
,
𝑦
𝑖
~
)
=
𝜎
(
−
(
𝛽
⋅
𝑠
𝑖
[
𝑦
𝑖
~
]
−
max
⁡
(
𝑠
𝑖
)
)
)
W
β
	​

(s
i
	​

,
y
i
	​

	​

)=σ(−(β⋅s
i
	​

[
y
i
	​

	​

]−max(s
i
	​

)))

Delta weight (moderate difficulty via RBF form):

𝑊
𝛿
(
𝑠
𝑖
,
𝑦
𝑖
~
)
=
exp
⁡
(
−
(
𝛿
⋅
𝑠
𝑖
[
𝑦
𝑖
~
]
−
max
⁡
(
𝑠
𝑖
)
)
2
2
)
W
δ
	​

(s
i
	​

,
y
i
	​

	​

)=exp(−
2
(δ⋅s
i
	​

[
y
i
	​

	​

]−max(s
i
	​

))
2
	​

)

Combine them to produce total weight:

𝑊
(
𝑠
𝑖
,
𝑦
𝑖
~
)
=
𝑊
𝛼
+
𝑊
𝛽
+
𝑊
𝛿
W(s
i
	​

,
y
i
	​

	​

)=W
α
	​

+W
β
	​

+W
δ
	​


Weighted loss for sample:

𝐿
𝑖
𝑊
=
𝑊
(
𝑠
𝑖
,
𝑦
𝑖
~
)
⋅
ℓ
𝑖
L
i
W
	​

=W(s
i
	​

,
y
i
	​

	​

)⋅ℓ
i
	​


Here 
ℓ
𝑖
ℓ
i
	​

 can be base loss (e.g., per-sample CE).

Meta-Learning Update Scheme

Use two loops per training iteration:

Training update

Forward pass on a training mini-batch

Compute base losses and softmax scores

Compute weights 
𝑊
W using current 
𝛼
,
𝛽
,
𝛿
α,β,δ

Compute weighted loss and backprop to update model parameters 
𝜃
θ

Meta update (validation)

After updating 
𝜃
θ, forward pass on one validation mini-batch

Compute weights with current weight parameters and validation base losses

Compute validation weighted loss

Backprop on validation loss to update 
𝛼
,
𝛽
,
𝛿
α,β,δ via gradient descent

Typically use a small validation mini-batch and smaller learning rate for these parameters.

Implementation Details

𝑠
𝑖
[
𝑦
𝑖
~
]
s
i
	​

[
y
i
	​

	​

] and 
max
⁡
(
𝑠
𝑖
)
max(s
i
	​

) are computed from softmax logits.

Activate weight components via sigmoid and exponential (RBF).

Use a small meta learning rate for 
𝛼
,
𝛽
,
𝛿
α,β,δ updates.

Initialize 
𝛼
,
𝛽
,
𝛿
α,β,δ to sensible defaults (e.g., 
𝛼
≤
𝛿
≤
𝛽
α≤δ≤β, like 
𝛼
=
10
,
𝛿
=
6
,
𝛽
=
2
α=10,δ=6,β=2), but values can be tuned.

Optionally clip or bound weights (e.g., non-negative).

High-Level Pseudocode Structure

Include this logic in training script:

# define train and validation dataloaders

# initialize alpha, beta, delta as torch parameters
alpha = torch.nn.Parameter(torch.tensor(init_alpha))
beta = torch.nn.Parameter(torch.tensor(init_beta))
delta = torch.nn.Parameter(torch.tensor(init_delta))
meta_optimizer = torch.optim.Adam([alpha, beta, delta], lr=meta_lr)

for each training step:
    # training mini-batch
    model.train()
    inputs, labels = next(train_loader)

    # forward pass
    logits = model(inputs)
    probs = softmax(logits, dim=-1)

    # compute base per-sample loss
    base_losses = cross_entropy_per_sample(logits, labels)

    # compute weight components
    s_true = probs[range(batch_size), labels]
    s_max = probs.max(dim=-1).values

    W_alpha = torch.sigmoid(alpha * s_true - s_max)
    W_beta  = torch.sigmoid(-(beta * s_true - s_max))
    W_delta = torch.exp(-((delta * s_true - s_max)**2)/2)

    weights = W_alpha + W_beta + W_delta

    # weighted training loss
    train_loss = (weights * base_losses).mean()
    optimizer.zero_grad()
    train_loss.backward()
    optimizer.step()

    # meta update using validation mini-batch
    model.eval()
    with torch.no_grad():
        v_inputs, v_labels = next(val_loader)
        v_logits = model(v_inputs)
        v_probs = softmax(v_logits, dim=-1)
        v_base_losses = cross_entropy_per_sample(v_logits, v_labels)

    # compute validation weights using current alpha, beta, delta
    v_s_true = v_probs[range(v_batch), v_labels]
    v_s_max = v_probs.max(dim=-1).values
    v_W_alpha = torch.sigmoid(alpha * v_s_true - v_s_max)
    v_W_beta  = torch.sigmoid(-(beta * v_s_true - v_s_max))
    v_W_delta = torch.exp(-((delta * v_s_true - v_s_max)**2)/2)
    v_weights = v_W_alpha + v_W_beta + v_W_delta

    # validation weighted loss
    val_loss = (v_weights * v_base_losses).mean()
    meta_optimizer.zero_grad()
    val_loss.backward()
    meta_optimizer.step()

Integration Points

This module should be used instead of CE/Focal/LinUpper/iW-SFT in the training loop.

Ensure val_loader yields validation mini-batch for each training step.

Use standard PyTorch weight decay and grad clipping if needed.

Hyperparameters to set

init_alpha, init_beta, init_delta: initial values for weight parameters

meta_lr: learning rate for alpha/beta/delta updates

validation batch size (should be reasonable small)

base loss type (e.g., CE, Focal, etc., depending on your comparison)

Purpose of LiLAW

Dynamically adjust loss weights based on sample difficulty

Meta-learn weighting parameters to prioritize informative samples

Does not require clean labels or separate networks

Minimal overhead in memory and compute compared to standard training