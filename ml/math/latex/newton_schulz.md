# newton schulz

## power method

start from power method, a method to approximate the dominant eigenvector (recall, eigenvector is the direction, eigenvalue is the magnitude, one nxn matrix can have up to n linearly independent eigenvectors)

given a square matrix $A$ and randomly initialize a vector $x_0$, and repeat

$$
x_{k+1} = \frac{Ax_k}{\lVert Ax_k \rVert} \\
A \in \mathbb R^{m,n}, x \in \mathbb R^n
$$

and once we have the eigenvector $v$. we can compute the corresponding eigenvalue:

$$
\lambda = \frac{v^TAv}{v^Tv}
$$

the converge speed is determined by the ratio between second-largest and he largest eigenvalues

## svd

assume we have a rectangular matrix $A \in \mathbb R^{m \times n}$, we can construct two square matrices:

$$
A^{T}A \in \mathbb R^{n \times n} \\
AA^{T} \in \mathbb R^{m \times m}
$$

recall the svd of A:

$$
A=U\Sigma V^T
$$

thus,

$$
A^{T}A = V \Sigma U^{T} U \Sigma V^{T} = V \Sigma^2 V^{T}\\
AA^{T} = U \Sigma V^{T} V \Sigma U^{T} = U \Sigma^2 U^{T}
$$

We can apply power method to $A^{T}A$:

$$
v_{k+1} = \frac{A^{T}Av_k}{\lVert A^{T}Av_k \rVert}
$$

once it converges to $v_1$, we can compute

$$
\sigma_1 = \sqrt{(v_1^TA^TAv_1)} = \lVert Av_1 \rVert \\
u_q = \frac{Av_1}{\sigma_1}
$$

## newton schulz

for muon, what we really want it 

$$
A=U\Sigma V^T\quad\longrightarrow\quad O=UV^T
$$

we want to transform every nonzero singular value into 1, while preserving the singular vectors.

the classical cubic newton-schulz iteration does this through

$$
x_{k+1} = \frac{3}{2}x_k - \frac{1}{2}x_kx_k^Tx_k
$$

proof: 

$$
\begin{aligned}
x_kx_k^Tx_k &= U \Sigma_k V^T V \Sigma_k U^T U \Sigma_k V^T \\
            &= U \Sigma_k^3 V^T
\end{aligned}
$$

therefore,

$$
\sigma_{k+1} = \frac{3}{2}\sigma_k - \frac{1}{2}\sigma_k^3
$$

through iteration $\sigma \rightarrow 1$ and eventually

$$
X_k\longrightarrow UIV^T=UV^T
$$
