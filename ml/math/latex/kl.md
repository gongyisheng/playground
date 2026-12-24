# KL

ref: [blog](http://joschu.net/blog/kl-approx.html)

## Estimator

monte-carlo approximations of KL divergence

$$
D_{KL}(q||p) = \mathbb E_{x \sim p} \left[\log \frac{q(x)}{p(x)}\right] = \sum_x q(x) \log \frac{q(x)}{p(x)}
$$

define ratio $r$ 

$$
r = \frac{p(x)}{q(x)}
$$

K1 is unbiased but has high variance, K2 has low variance but biased, K3 is both unbiased and has low variance

$$
\begin{aligned}
K1 &= -\log r \\
K2 &= \frac{1}{2}(\log r)^2 \\
K3 &= (r - 1) - \log r
\end{aligned}
$$
