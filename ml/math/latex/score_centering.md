# Score Centering
ref: [paper](https://arxiv.org/pdf/2609.20807), [blog1](https://normaluhr.github.io/zh/p/score-function-centering), [blog2](https://normaluhr.github.io/zh/p/score-function-centering-kl)

note: blog2 is wrong on $2.3$ part, the algo differs from the paper

## Background

RL objective:

$$
J(\theta) = \mathbb E_{a \sim p_\theta}[R(a)]
$$

policy gradient:

$$
\nabla_\theta J(\theta) = \mathbb E_{a \sim p_\theta}[R(a)\nabla_\theta \log p_\theta(a)]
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
    &= \mathbb E_{v \sim p_\theta}[J_\theta(v)]
\end{aligned}
$$

thus, the score can be regard as

$$
s_\theta(a) = J_\theta(a) - \mathbb E_{v \sim p_\theta}[J_\theta(v)]
$$

## TIM (train inference mismatch)

when on policy

$$
\mathbb E_{a \sim p_\theta} [s_\theta(a)] = \mathbb E_{a \sim p_\theta} [J_\theta(a)] - \mathbb E_{v \sim p_\theta} [J_\theta(v)] = 0
$$

when off policy (this is what we usually get, due to kernels, quantization, rollout staleness)

$$
\mathbb E_{a \sim q_\phi} [s_\theta(a)] = \mathbb E_{a \sim q_\phi} [J_\theta(a)] - \mathbb E_{v \sim p_\theta} [J_\theta(v)] \neq 0
$$

this will be a problem when we are using advantage (reward - baseline), we want $g_p = \mathbb E_{a \sim p_\theta}[A(a) s_\theta(a)]$ but the sampler gives us $g_q$

$$
\begin{aligned}
g_q &= \mathbb E_{a \sim q_\phi}[A(a) s_\theta(a)] \\
    &= \mathbb E_{a \sim q_\phi}[(R(a) - b) s_\theta(a)] \\
    &= \mathbb E_{a \sim q_\phi}[R(a) s_\theta(a)] - b \mathbb E_{a \sim q_\phi}[s_\theta(a)]
\end{aligned}
$$

and we know $E_{a \sim q_\phi}[s_\theta(a)] \neq 0$ and the baseline term will have gradients

from covariance's perspective

$$
\begin{aligned}
g_q &= \mathbb E_{a \sim q_\phi}[A(a) s_\theta(a)] \\
    &= \mathrm{Cov}_ q (A(a), s_\theta(a)) + \mathbb E_q[A(a)] \mathbb E_q[s_\theta(a)]
\end{aligned}
$$

the first term is a covariance, which captures the relative advantage of tokens from learning signal and their logit gradient under sampler distribution

however the second term is a drift, which does not describe which token is better than another but it controls the gradient of TIM

the drift comes from 

$$
\mathbb E_{v \sim q_\phi}[s_\theta(v)] = \mathbb E_{v \sim q_\phi}[J_\theta(v)] - \mathbb E_{u \sim p_\theta}[J_\theta(u)]
$$

## Solution

option 1: exact importance sampling

$$
\begin{aligned}
\mathbb E_{a \sim p_\theta} [A(a) s_\theta(a)]
    &= \mathbb E_{a \sim q_\phi} \left[\frac{p_\theta(a)}{q_\phi(a)} A(a) s_\theta(a)\right] \\
    &= \mathrm{Cov}_p(R(a), J_\theta(a))
\end{aligned}
$$

problem: importance sampling corrects TIM at cost of increased variance, we have to do tis/mis in practice (truncated, which introduces bias again), or increase batch size (expensive)

besides, need to avoid using topk/topp sampling when using exact importance sampling

option 2: score centering

replace the $s_\theta(a)$ with $\tilde s_\theta(a)$:

$$
\begin{aligned}
\tilde s_\theta(a)
    &= J_\theta(a) - \mathbb E_{v \sim q_\phi}[J_\theta(v)] \\
    &= s_\theta(a) - \mathbb E_{v \sim q_\phi}[s_\theta(v)]
\end{aligned}
$$

$$
\text{where} \quad \mathbb E_{v \sim q_\phi}[s_\theta(v)] = \mathbb E_{v \sim q_\phi}[J_\theta(v)] - \mathbb E_{u \sim p_\theta}[J_\theta(u)]
$$

thus, we define $g_q^{SC}$ as

$$
\begin{aligned}
g_q^{\mathrm{SC}}
    &= \mathbb E_{a \sim q_\phi}[(R(a) - b) \tilde s_\theta(a)] \\
    &= \mathbb E_{a \sim q_\phi}[R(a) \tilde s_\theta(a)]
       - b \mathbb E_{a \sim q_\phi}[\tilde s_\theta(a)]\\
    &= \mathrm{Cov}_ q\left(R(a), J_\theta(a)\right)
\end{aligned}
$$

however, it's hard to get $\mathbb E_{v \sim q_\phi}[s_\theta(v)]$ under full vocabulary, we need to use monte carlo to estimate its value, assume we generate $K$ samples from $q_\phi$

$$
\mathbb E_{v \sim q_\phi} [J_\theta(v)] \approx \frac{1}{K} \sum_{k=1}^{K} J_\theta(v_k)
$$

an improvement is to use head-tail sampling, for head tokens (high proba) we use accurate $q_\phi(a)$, for tail tokens (low proba) we use monte-carlo to estimate

## Discussion


### importance sampling + score centering

score centering removes the drift term and leaves the covariance under $q_\phi$, which can still differ from the on-policy gradient $g_p$, the idea of applying importance sampling is to derive the clean learning signal $\mathrm{Cov}_ p(A(a), s_\theta)$ from $g_q^{SC}$

Assume $q_\phi$ covers the support of $p_\theta$ and define the importance sampling ratio $w$

$$
w(a) = \frac{p_\theta(a)}{q_\phi(a)} 
$$

and define the weighted score $\tilde s_\theta^w$ as

$$
\tilde s_\theta^w = w(a)s_\theta - \mathbb E_q [w(a)s_\theta]
$$

the drift term will still be 0

$$
\mathbb E_{a \sim q_\phi} [\tilde s_\theta^w] = \mathbb E_{a \sim q_\phi} [w(a) s_\theta] - \mathbb E_{a \sim q_\phi} [w(a) s_\theta] = 0
$$

thus, the policy gradient $g_q^{IS,SC}$ will be 

$$
\begin{aligned}
g_q^{IS,SC}
    &= \mathbb E_{a \sim q_\phi} [A(a)\tilde s_\theta^w] \\
    &= \mathbb E_{a \sim q_\phi} [A(a) w(a)s_\theta] \\
    &= \mathbb E_{a \sim p_\theta} [A(a) s_\theta] \\
    &= \mathrm{Cov}_ p(A(a), s_\theta) + \mathbb E_p[A(a)] \mathbb E_p[s_\theta] \\
    &= \mathrm{Cov}_ p(A(a), s_\theta)
\end{aligned}
$$

this makes the policy gradient clean but note that due to high variance of importance sampling, in practice we need to use tis/mis which will introduce bias. 

use tis as an example, let $\bar w(a) = \min(w(a), C)$. truncation can make $\mathbb E_q[\bar w(a)s_\theta(a)]$ nonzero, so we center the weighted score after truncation

$$
\tilde s_\theta^{\bar w}(a) = \bar w(a)s_\theta(a) - \mathbb E_{v \sim q_\phi}[\bar w(v)s_\theta(v)]
$$

and the policy gradient will be

$$
\begin{aligned}
g_q^{TIS,SC}
    &= \mathbb E_{a \sim q_\phi}[A(a)\tilde s_\theta^{\bar w}(a)] \\
    &= \mathbb E_{a \sim q_\phi}\left[A(a)\left(\bar w(a)s_\theta(a) - \mathbb E_{v \sim q_\phi}[\bar w(v)s_\theta(v)]\right)\right] \\
    &= \mathbb E_{a \sim q_\phi}[A(a)\bar w(a)s_\theta(a)] - \mathbb E_{a \sim q_\phi}[A(a)]\mathbb E_q[\bar w(a)s_\theta(a)] \\
    &= \mathrm{Cov}_q\left(A(a), \bar w(a)s_\theta(a)\right)
\end{aligned}
$$

compare with tis w/o score centering, tis w/ score centering cancels the drift term but preserve the covariance bias introduced by truncation

$$
\begin{aligned}
g_q^{TIS}
    &= \mathbb E_{a \sim q_\phi} [A(a) \bar w(a)s_\theta(a)] \\
    &= \mathrm{Cov}_q(A(a), \bar w(a)s_\theta(a)) + \mathbb E_q[A(a)] \mathbb E_q[\bar w(a) s_\theta(a)]
\end{aligned}
$$

besides, unclipped importance sampling + score centering is equivalent to unclipped importance sampling since the drift term $\mathbb E_q[A(a)] \mathbb E_q[w(a)s_\theta] = 0$

### KL penalty + score centering

considering the KL term between $q_\phi$ and $p_\theta$:

$$
D_{KL}(q_\phi || p_\theta) = \mathbb E_{a \sim q_\phi} \left[\log \frac{q_\phi(a)}{p_\theta(a)} \right]
$$

calculate its derivative against $\theta$

$$
\nabla_\theta D_{KL}(q_\phi || p_\theta) = - \mathbb E_{a \sim q_\phi} [\nabla_\theta \log p_\theta(a)] = -\mathbb E_{q_\phi} [s_\theta]
$$

thus, the derivative of forward kl is equal to negative drift

it's an open question if we can do score centering + kl, score centering provides clean learning signal $\mathrm{Cov}(A, J_\theta)$, either on $p$ (adjusted) or $q$ distribution (unadjusted), and kl term provides regularization to avoid policy model drifting from reference too far

$$
g^{SC, KL} = \mathrm{Cov}(A, J_\theta) + \beta(\mathbb E_{q_\phi}[J_\theta] - \mathrm E_{p_\theta}[J_\theta])
$$

### relationship between $D_{KL}(q_\phi \Vert p_\theta)$ and $g_p - g_q$

besides, considering the different between $g_p$ and $g_q$

$$
g_p = \mathbb E_{a \sim p} [A(a)\nabla_\theta\log p(a)] \\
g_q = \mathbb E_{a \sim q} [A(a)\nabla_\theta\log p(a)]
$$

thus, we define gradient bias as

$$
b_{p,q} = g_q - g_p = \sum_a (q_\phi(a) - p_\theta(a)) A(a) \nabla_\theta\log p_\theta(a)
$$

if we assume there exists a boundry $B$ holds for the following

$$
\begin{aligned}
\lVert g_q - g_p \rVert
    &\leq \sum_a \lvert q_\phi(a) - p_\theta(a) \rvert \lVert A(a) s_\theta(a) \rVert \\
    &\leq B \sum_a \lvert q_\phi(a) - p_\theta(a) \rvert
\end{aligned}
$$

and according to pinskey inequality

$$
\sum_a \lvert q_\phi(a) - p_\theta(a) \rvert \leq \sqrt{2D_{KL}(q_\phi \Vert p_\theta)}
$$

thus, we get

$$
\lVert g_q - g_p \rVert \leq B\sqrt{2D_{KL}(q_\phi \Vert p_\theta)}
$$

thus, controlling $D_{KL}(q_\phi \Vert p_\theta)$ bounds the distance between $g_q$ and $g_p$.

### top-k and top-p sampling

top-k and top-p change the rollout distribution by renormalizing $q_\phi$ over the retained tokens $S_q$

$$
Z_\phi = \sum_{v \in S_q} q_\phi(v),  \qquad 
q'_\phi(a)= 
\begin{cases} 
\frac{q_\phi(a)}{Z_\phi}, & a\in S_{q_\phi} \\ 
0, & a\notin S_{q_\phi} \\
\end{cases}
$$

for trainer side we need to do sampling-support replay on $S_q$

$$
Z_\theta = \sum_{v \in S_{q_\phi}} p_\theta(v), \qquad 
p'_\theta(a)= 
\begin{cases} 
\frac{p_\theta(a)}{Z_\theta}, & a\in S_{q_\phi} \\ 
0, & a\notin S_{q_\phi} \\
\end{cases}
$$

and then we calculate the importance sampling ratio $r'(a) = \frac{p'_\theta(a)}{q'_\phi(a)}$

we do sampling-support replay due to the requirement of importance sampling. $p'_\theta$ should meet 2 requirements:

$$
\mathrm{supp}(p'_\theta) \subseteq S_{q_\phi}
$$

$$
\sum_{a \in S_{q_\phi}} p'_\theta(a) = 1
$$

if the second requirement is violated, 

$$
\begin{aligned}
\mathbb E_{q'_\phi}[w(a)s_\theta]
&=\sum_{a\in S_\phi}q'_\phi(a) \frac{p_\theta(a)}{q'_\phi(a)} s_\theta\\
&=\sum_{a\in S_\phi}p_\theta(a) s_\theta\\
&=\nabla_\theta\sum_{a\in S_\phi}p_\theta(a)\\
&=\nabla_\theta Z_\theta \neq 0
\end{aligned}
$$

and it will the generate bias, which is demonstrated in [deepseek v3.2](https://arxiv.org/pdf/2512.02556#page=8) and [cognition swe 1.7](https://cognition.com/blog/swe-1-7#preserving-entropy) technical report. generally speaking topp/topk sampling prevents entropy collapse and stablize training.