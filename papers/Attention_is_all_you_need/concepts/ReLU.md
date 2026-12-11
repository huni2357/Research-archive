# ReLU

## Summary
A nonlinear activation that passes positive values through and zeroes out negative ones. It lets stacked layers learn more than a single linear map.

## Definition
$$\text{ReLU}(z) = \max(0, z),$$

applied element-wise.

## Properties
- Piecewise linear and nonlinear overall: identity for $z > 0$, zero for $z \le 0$.
- Gradient: $\text{ReLU}'(z) = 1$ for $z > 0$ and $0$ for $z < 0$ (undefined at $z = 0$, conventionally set to $0$).
- No saturation for $z > 0$, so gradients flow well through deep networks. In contrast, sigmoid and tanh saturate.
- Dead ReLU: a unit whose input stays negative gets zero gradient and stops learning.
- Without a nonlinearity, stacked linear maps collapse into one: $W_2(W_1 x) = (W_2 W_1)x$.
- In Transformer: used in the FFN, $\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$.
- 
![ReLU graph](assets/ReLU.png)
