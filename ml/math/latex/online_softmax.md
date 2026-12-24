# online softmax

softmax, define logit $z_i$

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

for numerical stability, we substract the maximum logit $m = \max_j z_j$, thus all logits contribute a weight of 1 or less

$$
p_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}}
$$

online softmax, we dont know the global max yet, only know local max, assume the running max from $1$ to $t$ is $m_t$ 

$$
m_0 = -\infty, \qquad d_0 = 0
$$

$$
m_t = \max_{1\le i\le t} z_i = \max(m_{t-1}, z_t)
$$

we need to track two values during the process, the running maximum $m_t$ and running sum $d_t$

$$
\begin{aligned}
w_i^{(t)} &= e^{z_i - m_t} \\
d_t       &= \sum_{i=1}^t w_i^{(t)}
\end{aligned}
$$


and we define the correction factor $\alpha_t$, when running max is not updated it's 1

$$
\alpha_t = e^{m_{t-1} - m_{t}} 
$$

since the max never decreases, $\alpha_t \le 1$, update $w_i^{(t)}$ and $d_t$

$$
\begin{aligned}
w_i^{(t)} &= e^{z_i - m_t} \quad i < t \\
          &= \alpha_t e^{z_i - m_{t-1}} \\
          &= \alpha_t w_i^{(t-1)}
\end{aligned}
$$

$$
d_t = \alpha_t d_{t-1} + e^{z_t - m_t}
$$

in practice, we never explicitly update all previous weights or proba, only update $m_t$ and $d_t$, once all the logits have been processed, we calculate each final proba

$$
p_i = \frac{e^{z_i - m_n}}{d_n}
$$
