# Reinforcement Learning
focus on ppo/grpo here

## objective

objective: given a model $\pi_\theta$ and a prompt x, calculate the expectation of its answers' (rollouts) reward
```math
J(\theta)=\mathbb E_{y\sim\pi_\theta(\cdot|x)}[R(x,y)]
```

equivalent to 
```math
J(\theta)=\sum_y \pi_\theta(y\mid x) R(x,y)
```

differentiate with respect to $\theta$
```math
\nabla_\theta J(\theta)=\sum_y R(x,y)\nabla_\theta\pi_\theta(y\mid x)
```

since we have log-derivative trick:
```math
\nabla_\theta \pi_\theta(y|x)=\pi_\theta(y|x)\nabla_\theta\log\pi_\theta(y|x)
```

thus we have the gradient
```math
\nabla_\theta J(\theta)=\mathbb E_{y\sim\pi_\theta}\left[R(x,y)\nabla_\theta\log\pi_\theta(y|x)\right]
```

for llm, log proba of a sequence is sum of log proba of its tokens
```math
\log\pi_\theta(y|x)=\sum_{t=1}^{T}\log\pi_\theta(y_t|x,y_{\lt t})
```

thus, 
```math
\nabla_\theta J=\mathbb E_{y\sim\pi_\theta}\left[\sum_{t=1}^{T}A_t\nabla_\theta\log\pi_\theta(y_t|s_t)\right]
```

where $A_t$ is the advantage, used to replace the raw reward and reduce the variance of gradient estimation

### relationship with SFT

the policy gradient of REINFORCE is:
$$
g_{\text{RL}} = \mathbb{E}_{y\sim q} \left[A(x,y)\nabla_\theta \log p_\theta(y|x)\right]
$$

where as $p$ is trainer, $q$ is sampler, $A(x, y)$ is advantage.

the gradient of SFT is:

$$
g_{\text{SFT}} = \mathbb{E}_{y \sim D} \left[\nabla_\theta \log p_\theta(y|x)\right]
$$

where as $p$ is trainer, $D$ is off-policy distribution

if $A(x,y) \in \{0, 1\}$, REINFORCE will become rejection sampling finetuning and policy gradient reduces to SFT (only positive samples contribute to gradient, negative samples are filtered out).

the difference between REINFORCE and SFT comes from:  
- reward mode, like grpo doing group centering, negative samples also contribute to policy gradient
- staleness, online RL is 0 staleness, async RL is bounded staleness, SFT is infinite staleness.

stability observation is:
- offline RL + 0/1 advantage is stable
- online RL + group-centered is stable
- the rest is unstable

(still need to figure out why...)
