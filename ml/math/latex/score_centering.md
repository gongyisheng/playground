# Score Centering
ref: [paper](https://arxiv.org/pdf/2609.20807), [3p blog](https://normaluhr.github.io/zh/p/score-function-centering)

RL objective:

$$
J(\theta) = \mathbb E_{a \sim p_\theta}\left[R(a)\right]
$$

policy gradient:

$$
\nabla_\theta J(\theta) = \mathbb E_{a \sim p_\theta}\left[R(a)\nabla_\theta \log p_\theta(a)\right]
$$

score:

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

