# Score Centering
ref: [paper](https://arxiv.org/pdf/2609.20807), [blog1](https://normaluhr.github.io/zh/p/score-function-centering), [blog2](https://normaluhr.github.io/zh/p/score-function-centering-kl)

## Background

RL objective:

$$
J(\theta) = \mathbb E_{a \sim p_\theta}\left[R(a)\right]
$$

policy gradient:

$$
\nabla_\theta J(\theta) = \mathbb E_{a \sim p_\theta}\left[R(a)\nabla_\theta \log p_\theta(a)\right]
$$

## Score

define score as

$$
s_\theta(a) = \nabla_\theta \log p_\theta(a)
$$

assume we have token logits of full vocab on a prefix, $z_\theta(1), z_\theta(2),..., z_\theta(V)$, and the output distribution is $p_\theta(a) = \frac{e^{z_\theta(a)}}{\sum_v e^{z_\theta(v)}}$, so we can rewrite the score as:

$$
\begin{aligned}
s_\theta(a) &= \nabla_\theta \log \frac{e^{z_\theta(a)}}{\sum_v e^{z_\theta(v)}} \\
            &= \nabla_\theta z_\theta (a) - \nabla_\theta \log \sum_v e^{z_\theta(v)}
\end{aligned}
$$

assume we name $\nabla_\theta z_\theta (v)$ as token jacobian (gradient of token v’s logit with respect to the model parameters), the second term will be 

$$
\begin{aligned}
\nabla_\theta \log \sum_v e^{z_\theta(v)}
    &= \frac{1}{\sum_u e^{z_\theta(u)}} \nabla_\theta \sum_v e^{z_\theta(v)} \\
    &= \frac{\sum_v e^{z_\theta(v)} \nabla_\theta z_\theta (v)}{\sum_u e^{z_\theta(u)}} \\
    &= \sum_v p_\theta (v) J_\theta(v) \\
    &= \mathbb E_{v \sim p_\theta}\left[J_\theta(v)\right]
\end{aligned}
$$

thus, the score can be regard as

$$
s_\theta(a) = J_\theta(a) - \mathbb E_{v \sim p_\theta}\left[J_\theta(v)\right]
$$

### TIM (train inference mismatch)

when on policy

$$
\mathbb E_{a \sim p_\theta} \left[s_\theta(a)\right] = \mathbb E_{a \sim p_\theta} \left[J_\theta(a)\right] - \mathbb E_{v \sim p_\theta} \left[J_\theta(v)\right] = 0
$$

when off policy (this is what we usually get, due to kernels, quantization, rollout staleness)

$$
\mathbb E_{a \sim q_\theta} \left[s_\theta(a)\right] = \mathbb E_{a \sim q_\theta} \left[J_\theta(a)\right] - \mathbb E_{v \sim p_\theta} \left[J_\theta(v)\right] \neq 0
$$

this will be a problem when we are using advantage (reward - baseline), we want $g_p = \mathbb E_{a \sim p_\theta}\left[A(a)\,s_\theta(a)\right]$ but the sampler gives us $g_q$

$$
\begin{aligned}
g_q &= \mathbb E_{a \sim q_\theta}\left[A(a)\,s_\theta(a)\right] \\
    &= \mathbb E_{a \sim q_\theta}\left[(R(a) - b)\,s_\theta(a)\right] \\
    &= \mathbb E_{a \sim q_\theta}\left[R(a)\,s_\theta(a)\right] - b \mathbb E_{a \sim q_\theta}\left[\,s_\theta(a)\right]
\end{aligned}
$$

and we know $E_{a \sim q_\theta}\left[\,s_\theta(a)\right] \neq 0$ and the baseline term will have gradients

from covariance's perspective

$$
\begin{aligned}
g_q &= \mathbb E_{a \sim q_\theta}\left[A(a)\,s_\theta(a)\right] \\
    &= \operatorname{Cov}_q (A(a), s_\theta(a)) + \mathbb E_q\left[A(a)\right] \mathbb E_q\left[s_\theta(a)\right]
\end{aligned}
$$

the first term is a covariance, which captures the relative advantage of tokens from learning signal and their logit gradient under sampler distribution

however the second term is a drift, which does not describe which token is better than another but it controls the gradient of TIM

the drift comes from 

$$
\mathbb E_{v \sim q_\theta}\left[s_\theta(v)\right] = \mathbb E_{v \sim q_\theta}\left[J_\theta(v)\right] - \mathbb E_{u \sim p_\theta}\left[J_\theta(u)\right]
$$

## Solution

option 1: exact importance sampling

$$
\mathbb E_{a \sim p_\theta} \left[A(a) s_\theta(a)\right] = \mathbb E_{a \sim q_\theta} \left[\frac{p_\theta(a)}{q_\theta(a)} A(a) s_\theta(a)\right] \\
$$

problem: importance sampling corrects TIM at cost of increased variance, we have to do tis/mis in practice (truncated, which introduces bias again), or increase batch size (expensive)

option 2: score centering

replace the $s_\theta(a)$ with $\tilde s_\theta(a)$:

$$
\begin{aligned}
\tilde s_\theta(a)
    &= J_\theta(a) - \mathbb E_{v \sim q_\theta}\left[J_\theta(v)\right] \\
    &= s_\theta(a) - \mathbb E_{v \sim q_\theta}\left[s_\theta(v)\right]
\end{aligned}
$$

$$
\text{where} \quad \mathbb E_{v \sim q_\theta}\left[s_\theta(v)\right] = \mathbb E_{v \sim q_\theta}\left[J_\theta(v)\right] - \mathbb E_{u \sim p_\theta}\left[J_\theta(u)\right]
$$

thus, we define $g_q^{SC}$ as

$$
\begin{aligned}
g_q^{\mathrm{SC}}
    &= \mathbb E_{a \sim q_\theta}\left[(R(a) - b)\,\tilde s_\theta(a)\right] \\
    &= \mathbb E_{a \sim q_\theta}\left[R(a)\,\tilde s_\theta(a)\right]
       - b\,\mathbb E_{a \sim q_\theta}\left[\tilde s_\theta(a)\right]\\
    &= \operatorname{Cov}_{q}\left(R(a), J_\theta(a)\right)
\end{aligned}
$$

## Open Question

score centering removes the darift term and leaves the covariance under $q_\theta$, which can still differ from the on-policy gradient $g_p$.

Rewiew following way to fix:

### importance sampling + score centering

the idea is to adjust $g_q^{SC}$ to $g_p^{SC}$

assume importance sampling ratio is $r$

$$
r(a) = \frac{p_\theta(a)}{q_\theta(a)} 
$$

then we have policy gradient $g_p^{IS,SC}$

$$
g_q^{IS,SC} = \mathbb E_{a \sim q_\theta} \left[r(a) A(a) \tilde s_\theta(a) \right] \\
= \mathbb E_{a \sim p_\theta} \left[A(a) \tilde s_\theta(a) \right]
$$

this will bring drift term back again

$$
\mathbb E_{v \sim p_\theta} \left[\tilde s_\theta(v) \right] = \mathbb E_{v \sim p_\theta} \left[J_\theta(v)\right] - \mathbb E_{u \sim q_\theta} \left[J_\theta(u)\right]
$$

