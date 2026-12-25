# KL

ref: [blog](http://joschu.net/blog/kl-approx.html)

## Background

assume $q$ is current policy, $p$ is reference policy

forward kl: emphasize mismatches on regions where $p(x)$ is large, encourage q to cover all modes of p (mode covering)

$$
D_{KL}(p||q) = \mathbb E_{x \sim p} \left[\log \frac{p(x)}{q(x)}\right]
$$

reverse kl: emphasize mismatches on regions where $q(x)$ is large, discourage q from putting probability mass where p assigns little (mode-seeking)

$$
D_{KL}(q||p) = \mathbb E_{x \sim q} \left[\log \frac{q(x)}{p(x)}\right]
$$

## Estimator

monte-carlo approximations of KL divergence

$$
D_{KL}(q||p) = \mathbb E_{x \sim q} \left[\log \frac{q(x)}{p(x)}\right] = \sum_x q(x) \log \frac{q(x)}{p(x)}
$$

define ratio $r$ 

$$
r = \frac{p(x)}{q(x)}
$$

assume $p$ and $q$ have the same support. the following estimators use a single sample $x \sim q$ for either KL direction. we use reverse KL as the main example.

### K1

according to monte-carlo

$$
\mathbb E_{x\sim q}[f(x)] \approx \frac{1}{N}\sum_{i=1}^{N}f(x_i) \quad x_i\sim q
$$

thus we have

$$
D_{\mathrm{KL}}(q\parallel p) \approx \frac{1}{N}\sum_{i=1}^{N} \log\frac{q(x_i)}{p(x_i)}
$$

$$
K1 = -\log r
$$

$K1$ is unbiased but can have high variance relative to the squared KL divergence.

### K2

since we know

$$
D_{\mathrm{KL}}(q\parallel p)
=\mathbb E_{x\sim q}[-\log r]
$$

when $r \approx 1$, recall the taylor expansion of $\log(1+x)$ at $x=0$

$$
\log(1+x) = x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots
$$

substituting $x=r-1$

$$
-\log r = -(r-1) + \frac{1}{2} (r-1)^2 - \frac{1}{3} (r-1)^3 + \cdots
$$

keeping only the first two orders

$$
-\log r \approx -(r-1)+\frac{1}{2} (r-1)^2
$$

$$
D_{\mathrm{KL}}(q\parallel p) \approx -\mathbb E_q[r-1] + \frac{1}{2}\mathbb E_q[(r-1)^2]
$$

observed that 

$$
\begin{aligned}
\mathbb E_q[r-1]
&=\sum_x q(x)\left(\frac{p(x)}{q(x)}-1\right)\\
&=\sum_x p(x)-\sum_x q(x)\\
&=1-1\\
&=0
\end{aligned}
$$

therefore, the first-order term disappears in expectation. near $r=1$, squaring $\log r = (r-1) + O((r-1)^2)$ gives

$$
(\log r)^2 = (r-1)^2 + O((r-1)^3)
$$

so, to second order,

$$
D_{\mathrm{KL}}(q\parallel p) \approx \mathbb E_q\left[\frac{1}{2}(\log r)^2\right]
$$

thus, we get $K2$

$$
K2 = \frac{1}{2}(\log r)^2 = \frac{1}{2}{K1}^2
$$

$K2$ is generally biased but typically has lower variance than $K1$ when $r \approx 1$.

when $K1$ is near zero, squaring it reduces the size of its fluctuations.

the expectations of $K1$ and $K2$ agree through second order in $r-1$. the bias of $K2$ comes from third-order and higher terms, which are small when $r \approx 1$.

### K3

since we know 

$$
-\log r = -(r-1) + \frac{1}{2} (r-1)^2 - \frac{1}{3} (r-1)^3 + \cdots
$$

$$
E_q[r-1] = 0
$$

thus we can have 

$$
(r-1) - \log r = \frac{1}{2} (r-1)^2 - \frac{1}{3} (r-1)^3 + \cdots
$$

then we define $K3$

$$
K3[q,p] = (r-1) - \log r
$$

$$
K3[p,q] = r\log r - (r - 1)
$$

$K3$ is unbiased because $\mathbb E_q[r-1]=0$, even outside the taylor series' interval of convergence. when $r \approx 1$, $K3$ typically has lower variance than $K1$. 

we can also add any constant multiple of $r-1$ to any estimator without changing its expectation

$$
{K3}_{λ}=-\log r+λ(r-1)
$$

for reverse KL, $f(r)=-\log r$ and $\lambda=1$ cancels the first-order term. for forward KL, $f(r)=r\log r$ and $\lambda=-1$ does the same. these choices need not minimize variance.

and also $K3 \ge 0$ due to

$$
\log r \le r - 1, \qquad \forall \quad r > 0
$$