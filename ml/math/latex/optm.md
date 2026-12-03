# optimizer

## adam

Start with $m_0 = v_0 = 0$. At step $t \ge 1$, let $L_t$ be the loss on the current minibatch.

$$
\begin{aligned}
g_t &= \nabla_w L_t(w_{t-1}) \\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1-\beta_2^t} \\
u_t &= \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \\
w_t &= w_{t-1} - \eta_t u_t
\end{aligned}
$$

## muon

$$
\begin{aligned}
g_t &= \nabla_w L_t(w_{t-1}) \\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
d_t &= \beta_1 m_t + (1-\beta_1) g_t \qquad \text{with nesterov} \\
u_t &= \operatorname{NewtonSchulz}(d_t) \\
w_t &= w_{t-1} - \eta_t u_t
\end{aligned}
$$

## weight decay

$$
w_t = (1-\eta_t \lambda) w_{t-1} - \eta_t u_t
$$

## corrected weight decay

$$
w_t = (1-\frac{\eta_t^2}{\eta_{\text{max}}}\lambda) w_{t-1} - \eta_t u_t
$$

## hyperball

$$
\begin{aligned}
\hat{u}_t &= R\,\frac{u_t}{\lVert u_t\rVert_F} \\
\tilde{w}_t &= w_{t-1} - \eta_t \hat{u}_t \\
w_t &= R\,\frac{\tilde{w}_t}{\lVert \tilde{w}_t\rVert_F}
\end{aligned}
$$
