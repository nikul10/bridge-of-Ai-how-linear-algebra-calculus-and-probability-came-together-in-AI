# Chapter 12 · Activation Functions and Gates — ReLU, GELU, and SwiGLU

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 3 · Neural Networks**

## 1. Why it matters in AI

Two networks make the same prediction. Both are wrong. One changes its **weights**, the adjustable multipliers on its inputs, at the next training step. The other makes exactly the same mistake again. You check the intermediate values and find zeros in both networks. What do you inspect next?

Chapter 11 built a **hidden unit**, a calculation inside a network that produces a **feature**, a number used to describe the input in later calculations. The number just before the unit applies its rule is its **preactivation**. An **activation function** maps that number to an output. Its **slope** tells us how a small change in the input affects the output. A zero output can sit on a flat stretch, at a sharp corner or halfway up a rising curve. Those three locations have very different consequences for learning.

A **gate** uses one computed quantity to scale another by multiplication. Consider the phrase “open a bank account.” A language model might find evidence for a financial meaning of “bank.” How much that evidence should matter depends on surrounding words. Multiplication gives a network a way for one feature to change another’s influence. This is an illustration of the operation. We have no reason to assign a particular meaning to any one hidden unit without measuring it.

### Two designs in real language models

A **language model** assigns probabilities to pieces of text given some context. BERT and Llama are examples. In the [original BERT implementation](https://github.com/google-research/bert/blob/master/modeling.py), the default hidden activation is the Gaussian error linear unit (GELU). The function named `gelu` uses an approximation. We will compute how close it comes to the defining formula.

In [Meta’s Llama implementation](https://github.com/meta-llama/llama/blob/main/llama/model.py), a group of operations called `FeedForward` makes two lists of numbers from the same input. It transforms one list with the sigmoid linear unit (SiLU), multiplies corresponding entries of the two lists, then mixes the products. That arrangement implements the gate known as SwiGLU.

> **The opening puzzle.** Suppose a gate multiplies some evidence by zero. Could a training step still change the gate? What determines which weights get a learning signal?

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 A signal can travel along two paths

A **scalar** is one number. A **vector** is an ordered list of numbers, and a **matrix** is a rectangular table. A row $x$ of $d$ inputs has entries $x_1,\ldots,x_d$. Put $d$ weights in a column $w$. Their **dot product** with the input is the sum of matching products. The symbol $\sum$ tells us to add, and $j$ indexes entries.

$$
xw=\sum_{j=1}^d x_jw_j=x_1w_1+\cdots+x_dw_d.
$$

A **linear projection** in this chapter means multiplying by a weight matrix to obtain new coordinates. With a $d\times k$ matrix $W$, each of its $k$ columns gives one dot product. For a row $x=(2,-1)$ and two different matrices, we might obtain

$$
\begin{aligned}
xW_g&=(2,-1)\begin{bmatrix}1&0\\2&1\end{bmatrix}
=(2-2,\ 0-1)=(0,-1),\\
xW_v&=(2,-1)\begin{bmatrix}1&1\\-1&0\end{bmatrix}
=(2+1,\ 2-0)=(3,2).
\end{aligned}
$$

The subscripts $g$ and $v$ stand for **gate** and **value**. A **branch** is one path through a calculation. The two branches see the same row and use separate matrices. A **bias** is a constant added after a weighted sum. We omit biases in our matrix example to match the Llama block.

The **elementwise product** $\odot$ multiplies corresponding entries without adding them. It preserves the shape when the two inputs have the same shape.

$$
(0,-1)\odot(3,2)=(0\cdot3,(-1)\cdot2)=(0,-2).
$$

A dot product of these lists would give the single number $0-2=-2$. Keeping the entries separate lets the next layer use different weights for the two products.

<!-- page -->

### 2.2 From a wrong prediction to a weight change

A **target** $r$ is the answer we want. Write $y$ for the model output and $L$ for a **loss**, a cost we want to reduce. For one number we will often use half the squared error,

$$
L=\tfrac12(y-r)^2.
$$

The **derivative** $f'(t)$ of a function $f$ at $t$ is the limiting slope of the line through two nearby points. For a small nonzero change $\epsilon$, this slope is $[f(t+\epsilon)-f(t)]/\epsilon$. If $f(t)=t^2$, then

$$
\frac{(t+\epsilon)^2-t^2}{\epsilon}
=\frac{t^2+2t\epsilon+\epsilon^2-t^2}{\epsilon}
=2t+\epsilon.
$$

As $\epsilon$ goes to zero, the slope approaches $2t$. The **chain rule** multiplies slopes along a path. Put $u=y-r$, so $du/dy=1$ because $r$ is fixed. Then

$$
\frac{dL}{dy}=\frac{dL}{du}\frac{du}{dy}
=\tfrac12(2u)(1)=u=y-r.
$$

A **partial derivative** $\partial L/\partial w$ measures the rate of change when one parameter $w$ varies and the other parameters stay fixed. The **gradient** collects partial derivatives, keeping the shape of the parameters. We will call the derivative arriving at a particular intermediate output its **upstream gradient**.

For one input $x$, one weight $w$, preactivation $t=wx$ and output $y=f(t)$, the derivative with respect to $w$ follows a single path.

$$
\frac{\partial L}{\partial w}
=\frac{\partial L}{\partial y}\frac{dy}{dt}\frac{\partial t}{\partial w}
=(y-r)f'(t)x.
$$

**Gradient descent** replaces $w$ by $w-\eta\,\partial L/\partial w$, where $\eta>0$ is the learning rate. If $y=0$, $r=1$ and $x=2$, the derivative is $-2f'(t)$. The prediction alone leaves a crucial number unknown.

<!-- page -->

### 2.3 Products and shared inputs

The **product rule** gives the slope of two quantities multiplied together. Let $u$ and $v$ depend on a common number $t$. Write $\Delta u$ and $\Delta v$ for their changes when $t$ increases by $\epsilon$. The change in their product is

$$
\begin{aligned}
(u+\Delta u)(v+\Delta v)-uv
 &=uv+v\Delta u+u\Delta v+\Delta u\Delta v-uv\\
 &=v\Delta u+u\Delta v+\Delta u\Delta v.
\end{aligned}
$$

Divide by $\epsilon$. As $\epsilon$ approaches zero, $\Delta u/\epsilon$ approaches $u'(t)$ and $\Delta v/\epsilon$ approaches $v'(t)$, assuming both derivatives exist. The last term becomes $(\Delta u/\epsilon)\Delta v$, which approaches $u'(t)\cdot0=0$. Thus

$$
\frac{d}{dt}(uv)=u'v+uv'.
$$

For example, if $u=t$ and $v=t+1$, the product rule gives $1(t+1)+t(1)=2t+1$. Expanding the product first gives $t^2+t$, whose derivative is also $2t+1$. Forgetting the second path would lose the term $t$.

**Apply the same idea to a shared input.** Let $a=2x$, $b=3x+1$ and $z=ab$. The partial derivatives of the product with respect to its two arguments are $b$ and $a$. To see the total effect of changing $x$, multiply each by its path’s slope and add.

$$
\begin{aligned}
\frac{dz}{dx}
&=\frac{\partial z}{\partial a}\frac{da}{dx}
 +\frac{\partial z}{\partial b}\frac{db}{dx}\\
&=b(2)+a(3)=(3x+1)2+(2x)3=12x+2.
\end{aligned}
$$

Check by expanding $z=2x(3x+1)=6x^2+2x$. At $x=0$, the product itself is zero and its derivative is 2. The zero factor $a$ can change while $b$ is already nonzero. This is the mechanism behind the opening puzzle.

<!-- page -->

### 2.4 Two ways to get a number between zero and one

The **exponential** $e^t$ uses $e\approx2.71828$. It is positive, has derivative $e^t$ and satisfies $e^{-t}=1/e^t$. The **natural logarithm** $\ln$ reverses the exponential. The **logistic sigmoid** from Chapter 7 is

$$
\sigma(t)=\frac{1}{1+e^{-t}}.
$$

A zero input gives $1/(1+1)=1/2$. At $t=\ln3$ the exponential $e^{-t}=1/3$, so $\sigma(t)=1/(1+1/3)=3/4$.

Our second function comes from probability. Imagine drawing a random number $N$ from a **standard normal distribution**, the bell-shaped distribution centered at zero with variance one. Variance measures average squared distance from the mean. Its **probability density** $\phi$ is a height whose area over an interval gives the probability of landing there.

$$
\phi(t)=\frac{1}{\sqrt{2\pi}}e^{-t^2/2}.
$$

Here $\pi\approx3.14159$, and the front factor makes the total area one. The **cumulative distribution function** (CDF), written $\Phi$ with a capital Greek phi, adds up all the area through $t$. An integral $\int$ means a continuous sum of thin slices. The letter $u$ marks a slice’s location and $du$ represents its width.

$$
\Phi(t)=\Pr(N\le t)=\int_{-\infty}^{t}\phi(u)\,du.
$$

The density has the same height at $u$ and $-u$ because their squares are equal. Half the area lies on each side of zero. Reflecting the area to the left of $-t$ gives the area to the right of $t$. Hence $\Phi(0)=1/2$ and $\Phi(-t)=1-\Phi(t)$.

| $t$ | Height $\phi(t)$ | Area $\Phi(t)$ | Sigmoid $\sigma(t)$ |
|--:|--:|--:|--:|
| $-2$ | 0.053991 | 0.022750 | 0.119203 |
| $-1$ | 0.241971 | 0.158655 | 0.268941 |
| $0$ | 0.398942 | 0.500000 | 0.500000 |
| $1$ | 0.241971 | 0.841345 | 0.731059 |
| $2$ | 0.053991 | 0.977250 | 0.880797 |

<!-- page -->

## 3. Intuition · A switch, a dimmer and a mixer

### 3.1 Follow one reading

Imagine a signed reading on a meter. A positive number means motion to the right and a negative one means motion to the left. A **rectified linear unit** (ReLU) passes a positive reading through unchanged and writes zero for every negative reading. Think of a switch controlled by the reading’s sign.

A **Gaussian error linear unit** (GELU) works like a dimmer. It multiplies the reading $t$ by the accumulated bell-curve area $\Phi(t)$. At $-1$ that fraction is about 0.159. A **sigmoid linear unit** (SiLU) uses $\sigma(t)$ instead, about 0.269 at $-1$. The two dimmers keep a small negative reading.

![ReLU, exact GELU and SiLU on a common scale. A second plot enlarges the negative side, marking the lowest points of GELU and SiLU.](figures/ch12-values.svg)

Read the right panel from left to right. Starting far enough left, increasing the input initially makes the dimmed result **more negative**. The fraction being kept grows fast enough to outweigh the shrinking magnitude of the reading. Eventually the reading itself gets so close to zero that the output turns back up.

At the origin all three readings are zero. Cover the left panel’s vertical axis and try to infer which rule was used from that single value. Now imagine nudging the input a little to the left. One rule stays at zero. The other two move.

<!-- page -->

### 3.2 Look at the return path

The first picture answers “What number goes forward?” A graph of slopes answers another question. If the next layer sends back a derivative of 1, what derivative will this unit send to its own input?

![Slopes of ReLU, exact GELU and SiLU. Colors mark slopes below zero or above one. At zero the smooth curves meet at one half and ReLU has different one-sided slopes.](figures/ch12-slopes.svg)

Read three places on the graph.

* Near $t=-1$, GELU slopes down and SiLU slopes up. The same positive derivative arriving from the next layer will produce opposite signs at their inputs.
* At $t=0$, each smooth curve has slope $1/2$. The ReLU graph has a corner. The two open circles show the two one-sided slopes. For training we will use zero at this point, as PyTorch does for ReLU.
* Near $t=2$, both smooth slopes exceed 1. The fraction multiplying the input in the forward direction lies below 1, yet the derivative going back can grow.

The dimmer analogy explains that last result. Turning up the input changes the reading and also changes the setting of the dimmer. A derivative must account for both effects. The product rule adds them.

<!-- page -->

### 3.3 Let one feature adjust a second feature

Think of a mixing desk. One channel supplies a signal. Another controls its gain, the number that multiplies that signal. A gain of 0 silences it, a gain of 2 doubles it and a gain of $-1$ reverses the sign. The controls themselves can be computed from the same input.

**Swish** is another name used for the SiLU function at the setting we use here. A **gated linear unit** (GLU) combines two branches by multiplication. **SwiGLU** uses Swish on the gate branch. The lower branch supplies the value. A final projection mixes the products into an output.

![The same input x is projected by two matrices. Apply SiLU only to the gate input, multiply matching entries with the values, then apply the output matrix.](figures/ch12-branches.svg)

Return to Section 2.1. The gate inputs were $(0,-1)$ and the values were $(3,2)$. SiLU gives $(0,-0.26894142)$ to eight decimal places. Multiply matching entries to get $(0,-0.53788284)$. If the last column of weights is $(1,1)^\top$, where the superscript $\top$ turns a row into a column, the final answer is $0-0.53788284\approx-0.537883$.

The first value of 3 has disappeared from that answer. Remember it. When we ask what would happen if the first gate opened a little, that 3 will matter.

<!-- page -->

### 3.4 How do you plot a gate with two inputs?

One coordinate of SwiGLU takes a gate input $a$ and a value $b$. Call its output $z$. To plot a two-input rule on a sheet of paper, freeze one input and sweep the other. Each curve is a **slice**, the result along one such path.

![SwiGLU slices. Holding the value fixed gives scaled or reflected SiLU curves. Holding the gate input fixed gives lines through zero with different slopes.](figures/ch12-slices.svg)

**Left panel.** Fix $b$ first. At $b=1$ we recover SiLU. At $b=2$ the height of the curve doubles at every position. At $b=-1$ it flips across the horizontal axis. The slope with respect to $a$ flips too.

**Right panel.** Fix $a$ instead. If $a=1$, then the gain is about 0.731 and the output is a rising line in $b$. If $a=-1$, then the gain is about $-0.269$ and the line slopes down. At $a=0$ every value of $b$ produces zero.

> **A plot needs a caption.** A curve labeled only “SwiGLU versus input” is ambiguous. Which branch varied? What was the other branch doing? Both can vary together when the original input changes.

<!-- page -->

## 4. Formal definitions

### 4.1 Scalar activations

A **scalar activation** $f$ takes a real number $t$ and returns one real number $f(t)$. Applying it to a vector or matrix means applying the same rule separately to each entry. The activations below have no adjustable parameters of their own. They sit between calculations whose weights we can train.

| Function | Symbol and definition | Multiplier applied to $t$ |
|:--|:--|:--|
| ReLU | $R(t)=\max(0,t)$ | 0 below zero, 1 above |
| Exact GELU | $G(t)=t\Phi(t)$ | Standard normal area |
| SiLU | $S(t)=t\sigma(t)$ | Logistic sigmoid |

Here $\max(0,t)$ means the larger of the two numbers. All three functions return zero at zero. A function is **smooth** here if its derivatives of all orders exist and are continuous. GELU and SiLU are smooth. ReLU consists of two straight pieces with different slopes at their meeting point.

A **monotone nondecreasing** function satisfies $f(u)\le f(v)$ whenever $u<v$. ReLU has this property. Consider instead $-2<-1$. Using the table from Section 2,

$$
\begin{aligned}
G(-2)&\approx(-2)(0.022750)=-0.045500,\\
G(-1)&\approx(-1)(0.158655)=-0.158655.
\end{aligned}
$$

So $G(-2)>G(-1)$. The order of the outputs is reversed. For SiLU, $S(-2)\approx-0.238406$ and $S(-1)\approx-0.268941$, which also reverses the order. Smoothness alone says nothing about the direction of motion.

**Names in papers and code.** [Hendrycks and Gimpel’s GELU materials](https://github.com/hendrycks/GELUs) distinguish the exact function and several approximations. Swish can refer to the family $t\sigma(\beta t)$, in which a constant $\beta$ controls how quickly the sigmoid changes. This chapter fixes $\beta=1$, giving SiLU. We use $S$ for that one-input function throughout.

<!-- page -->

### 4.2 Exact and approximate GELU

The word **exact** describes the mathematical definition a program targets. A **floating-point** calculation stores a finite number of digits, so even the exact formula incurs rounding. An approximation deliberately replaces the defining formula with a different function that stays close over inputs of interest.

To compute $\Phi$, we can use a standard library function called the **complementary error function**. Its definition for a real argument $v$ is

$$
\operatorname{erfc}(v)=\frac{2}{\sqrt{\pi}}\int_v^\infty e^{-u^2}\,du.
$$

Section 5 derives $\Phi(t)=\tfrac12\operatorname{erfc}(-t/\sqrt2)$. This will let us build GELU with Python’s `math` module and NumPy.

The BERT code uses the **hyperbolic tangent**, a smooth function between $-1$ and $1$ given by

$$
\tanh(u)=\frac{e^u-e^{-u}}{e^u+e^{-u}}.
$$

Define the constants $c=\sqrt{2/\pi}$ and $k=0.044715$. With $u(t)=c(t+kt^3)$, the **tanh approximation** is

$$
\widetilde G(t)=\tfrac12 t\,[1+\tanh(u(t))].
$$

The tilde marks the approximation. These constants specify the published formula. We will differentiate that formula directly. The small cubic correction $kt^3$ enters only in this approximation.

At $t=1$ the inner number is $\sqrt{2/\pi}(1+0.044715)\approx0.833562$. Its hyperbolic tangent is about 0.682384. This gives $\widetilde G(1)\approx0.841192$, compared with $G(1)\approx0.841345$. A difference in the fourth decimal place is easy to overlook when checking a single prediction.

> **Reproduction rule.** Record the formula used by a saved model. In PyTorch, `approximate="none"` and `approximate="tanh"` choose different functions. A derivative test must use the same choice on both sides of the comparison.

<!-- page -->

### 4.3 A gate is a function of two arguments

For one hidden coordinate, let $a$ be the **gate input**, $b$ the **value**, and $z$ the result of multiplying the gate’s output by that value. Both arguments can be any real numbers. A sigmoid gate gives $\sigma(a)b$. A SwiGLU coordinate uses

$$
z=T(a,b)=S(a)b=a\sigma(a)b.
$$

Only the inner fraction $\sigma(a)$ stays between zero and one. The actual gain is $S(a)$. At $a=-1$ it is negative. At $a=2$ it is about $2(0.880797)=1.761594$, enough to amplify the value.

Take one input row $x$ with $d$ features. For a hidden width $k$ and output width $m$, define the bias-free SwiGLU block by

$$
a=xW_g,\qquad b=xW_v,\qquad z=S(a)\odot b,\qquad y=zW_o.
$$

Letters $a,b,z$ now denote rows. The scalar formula is applied at each position $j$, so $z_j=S(a_j)b_j$. The **output projection** $W_o$ combines the hidden entries into $m$ outputs. This is the feedforward arrangement called SwiGLU in Noam Shazeer’s [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), with the Swish setting fixed at one.

| Object | Shape | Job |
|:--|:--|:--|
| $x$ | $1\times d$ | Starting features |
| $W_g$ and $W_v$ | $d\times k$ each | Produce two hidden rows |
| $a,b,z$ | $1\times k$ each | Gate inputs, values and products |
| $W_o$ | $k\times m$ | Read the products |
| $y$ | $1\times m$ | Return the results |

In the linked Llama code, `w1` supplies the gate inputs, `w3` supplies the values and `w2` reads the products. Numbering alone can be misleading. Follow the data through the multiplication.

<!-- page -->

### 4.4 What a layer receives and what it returns

A **batch** stacks $n$ examples into a matrix $X$ of shape $n\times d$. Denote the three intermediate tables by $A,B,Z$. Row $i$ refers to example $i$, column $j$ to hidden unit $j$ and column $\ell$ of the output to output coordinate $\ell$. Let $p$ index input features. Then

$$
\begin{aligned}
A&=XW_g, &A_{ij}&=\sum_{p=1}^{d}X_{ip}(W_g)_{pj},\\
B&=XW_v, &B_{ij}&=\sum_{p=1}^{d}X_{ip}(W_v)_{pj},\\
Z&=S(A)\odot B, &Z_{ij}&=S(A_{ij})B_{ij},\\
Y&=ZW_o, &Y_{i\ell}&=\sum_{j=1}^{k}Z_{ij}(W_o)_{j\ell}.
\end{aligned}
$$

All three intermediate tables have shape $n\times k$. The output $Y$ has shape $n\times m$. An ordinary one-hidden-layer block with activation $f$ instead computes $Y=f(XW)W_o$, where $W$ is a single input projection. We will compare the numbers of weights in these two arrangements.

To follow learning backward, assume a scalar loss $L$ has already been evaluated. For any table $C$, write $\nabla_C L$ for the table with entries $\partial L/\partial C_{ij}$. This object has the same shape as $C$. Define

$$
D=\nabla_Y L,\qquad Q=\nabla_Z L.
$$

Here $D$ is the derivative arriving at the block’s output and $Q$ is the derivative arriving at its hidden products. For one product $z$, use the lowercase $q=\partial L/\partial z$.

A **local derivative** describes a single operation like $S'(a)$. A **backward multiplier** is the value used to pass a derivative through that operation. Where the derivative exists they agree. At a corner we must state a choice. For ReLU we will use $R'_{\rm back}(0)=0$ and keep the mathematical derivative at zero undefined.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 ReLU and the choice at zero

Write out the two pieces of $R(t)=\max(0,t)$. For $t<0$, a sufficiently small change $\epsilon$ leaves $t+\epsilon$ negative. Both outputs are zero. For $t>0$ a sufficiently small change leaves both inputs positive, so the outputs are the inputs themselves.

$$
\frac{R(t+\epsilon)-R(t)}{\epsilon}
=\begin{cases}
(0-0)/\epsilon=0 & t<0,\\
(t+\epsilon-t)/\epsilon=1 & t>0.
\end{cases}
$$

At $t=0$, approach first from the left and then from the right. For $\epsilon<0$ the fraction is $(0-0)/\epsilon=0$. For $\epsilon>0$ it is $(\epsilon-0)/\epsilon=1$. A single limiting value would have to equal both. Hence $R'(0)$ does not exist.

Our backward multiplier is $R'_{\rm back}(t)=\mathbf1[t>0]$. An **indicator** $\mathbf1[E]$ equals 1 if the condition $E$ holds and 0 otherwise. Given $z=R(t)$ and arriving derivative $q$, the signal we send to $t$ is $q\,\mathbf1[t>0]$.

**What can make a unit stop learning?** On row $i$ suppose $t_i=x_iw+c$ with shared weight $w$ and bias $c$. Let $q_i$ be the derivative with respect to $R(t_i)$, including any averaging. Since $\partial t_i/\partial w=x_i$ and $\partial t_i/\partial c=1$, add the contributions through all $n$ rows.

$$
\frac{\partial L}{\partial w}=\sum_{i=1}^n q_i\mathbf1[t_i>0]x_i,\qquad
\frac{\partial L}{\partial c}=\sum_{i=1}^n q_i\mathbf1[t_i>0].
$$

For rows at zero these expressions use our convention. If all the inputs to this unit stay nonpositive on the whole training set, both sums vanish. Plain gradient descent cannot change these parameters through this path. A single inactive row tells us much less. An update from a different row could bring it back into the active region.

<!-- page -->

### 5.2 Obtain GELU from a random threshold

Imagine drawing a standard normal threshold $N$ and keeping the entire reading $t$ if $N\le t$, otherwise returning zero. For fixed $t$, the switch $M=\mathbf1[N\le t]$ is 1 with probability $\Phi(t)$ and 0 with probability $1-\Phi(t)$.

An **expectation** $\mathbb E$ is a probability-weighted average of possible values. The random output is $Mt$. Averaging its two possibilities gives

$$
\mathbb E[Mt]=t\Pr(M=1)+0\Pr(M=0)
=t\Phi(t)+0[1-\Phi(t)]=G(t).
$$

This gives a probability interpretation of the forward value. Ordinary GELU computes the average directly. At $t=-1$ it returns approximately $-0.158655$ on every call. A random switch would instead return $-1$ or 0. Exercise 4 asks what averaging does to a squared loss.

**Turn the area into a library call.** The symmetry $\Phi(t)=1-\Phi(-t)$ gives the area from $-t$ to infinity. Replace the integration variable $v$ by $\sqrt2\,u$. The lower endpoint changes from $-t$ to $-t/\sqrt2$, the upper remains infinite, and $dv=\sqrt2\,du$.

$$
\begin{aligned}
\Phi(t)&=\int_{-t}^\infty\frac{1}{\sqrt{2\pi}}e^{-v^2/2}\,dv\\
&=\int_{-t/\sqrt2}^\infty\frac{\sqrt2}{\sqrt{2\pi}}
        e^{-(\sqrt2\,u)^2/2}\,du\\
&=\frac1{\sqrt\pi}\int_{-t/\sqrt2}^\infty e^{-u^2}\,du\\
&=\tfrac12\operatorname{erfc}(-t/\sqrt2).
\end{aligned}
$$

This expression is particularly helpful far to the left. At $t=-10$ the area is roughly $7.62\times10^{-24}$. Computing $1-\Phi(10)$ in common floating-point formats gives zero because $\Phi(10)$ has already rounded to 1. Directly computing the small area avoids that subtraction.

<!-- page -->

### 5.3 Why a smooth activation can reverse a derivative

Increasing the upper limit of the bell-curve integral from $t$ to $t+\epsilon$ adds a strip of signed area. Divide its area by its width.

$$
\frac{\Phi(t+\epsilon)-\Phi(t)}{\epsilon}
=\frac1\epsilon\int_t^{t+\epsilon}\phi(u)\,du.
$$

This is the average height across the strip. The density is continuous, so as the strip shrinks the average approaches $\phi(t)$. This is the fundamental theorem of calculus applied to the CDF. Thus $\Phi'(t)=\phi(t)$.

Apply the product rule to $G(t)=t\Phi(t)$.

$$
G'(t)=1\cdot\Phi(t)+t\cdot\Phi'(t)=\Phi(t)+t\phi(t).
$$

The first term says how fast the output would change if the retained fraction stayed fixed. The second term measures the change in the fraction itself. For a negative input that second term is negative. Using the rounded table entries at $t=-1$,

$$
G'(-1)\approx0.158655-0.241971=-0.083316.
$$

Conversely, at $t=1$, $G'(1)\approx0.841345+0.241971=1.083316$. At zero we have $G'(0)=1/2+0\cdot\phi(0)=1/2$.

**Follow the sign into a weight.** Suppose $t=wx$, $x=2$, $w=-1/2$ and $q=\partial L/\partial G(t)=3$. Then

$$
\begin{aligned}
t&=(-1/2)(2)=-1,\\
\partial L/\partial t&=qG'(t)\approx3(-0.083316)=-0.249948,\\
\partial L/\partial w&=(\partial L/\partial t)x\approx-0.499896.
\end{aligned}
$$

With learning rate $0.01$, the new weight is approximately $-0.5-0.01(-0.499896)=-0.49500104$. Increasing the weight makes the input less negative. Locally that lowers the activation, exactly the direction favored by a positive $q$. The learning rate must be small enough for the local slope to remain a useful guide.

<!-- page -->

### 5.4 Locate the dip in the GELU curve

The **second derivative** $G''$ is the derivative of $G'$. Its sign tells us where the slope is increasing or decreasing. First differentiate the density. The exponent $-t^2/2$ has derivative $-t$, so

$$
\phi'(t)=\frac1{\sqrt{2\pi}}e^{-t^2/2}(-t)=-t\phi(t).
$$

Apply the product rule to the second term of $G'$.

$$
\begin{aligned}
G''(t)&=\Phi'(t)+1\cdot\phi(t)+t\phi'(t)\\
&=\phi(t)+\phi(t)-t^2\phi(t)=(2-t^2)\phi(t).
\end{aligned}
$$

The density is positive. Thus $G'$ increases for $-\sqrt2<t<\sqrt2$ and decreases outside that interval. In particular $G'$ rises from a negative value at $-1$ to a positive value at zero. Because it is continuous and strictly increasing there, it crosses zero exactly once between them.

Could there be another crossing? For $t\le-\sqrt2$, $G'$ decreases from a limiting value of zero as we move in from the far left. Indeed $\Phi(t)$ approaches zero and $t\phi(t)$ approaches zero because the exponential decay dominates $|t|$. To check this, for $u\ge0$ the difference $e^u-u$ starts at 1 and has derivative $e^u-1\ge0$. Thus $e^{t^2/2}\ge t^2/2$, so $|t|e^{-t^2/2}\le2/|t|$ for $t\ne0$. The bound tends to zero. Hence $G'$ is negative there. For $-\sqrt2<t\le-1$ it increases up to the still negative $G'(-1)$. For $t\ge0$, $\Phi(t)>0$ and $t\phi(t)\ge0$. The crossing we found is the unique minimum of $G$.

**Bisection** locates a root by repeatedly halving an interval and keeping the half whose endpoints have opposite signs. Start with $[-1,0]$.

| Midpoint $t$ | $G'(t)$, rounded | Retain |
|--:|--:|:--|
| $-0.5$ | $0.132505$ | $[-1,-0.5]$ |
| $-0.75$ | $0.000774$ | $[-1,-0.75]$ |
| $-0.875$ | $-0.047261$ | $[-0.875,-0.75]$ |

Continuing gives $t\approx-0.751792$ and $G(t)\approx-0.169971$. A zero gradient can occur at this particular input even though there is no flat interval like ReLU’s negative half-line.

<!-- page -->

### 5.5 Differentiate the tanh approximation

Let $h(u)=\tanh(u)$. Divide numerator and denominator in its definition by $e^{-u}$ and write $v=e^{2u}$. Then $h=(v-1)/(v+1)$ and $dv/du=2v$.

To differentiate a reciprocal, start with $w\cdot(1/w)=1$ for $w\ne0$. Differentiating with respect to $w$ gives $1/w+w(1/w)'=0$, so $(1/w)'=-1/w^2$. Now apply the product rule to $(v-1)(v+1)^{-1}$.

$$
\begin{aligned}
\frac{dh}{dv}
 &=\frac1{v+1}-\frac{v-1}{(v+1)^2}
 =\frac{v+1-v+1}{(v+1)^2}=\frac{2}{(v+1)^2},\\
\frac{dh}{du}&=\frac2{(v+1)^2}(2v)=\frac{4v}{(v+1)^2}.
\end{aligned}
$$

Subtract the square of $h$ from 1 to simplify.

$$
1-h^2=\frac{(v+1)^2-(v-1)^2}{(v+1)^2}
=\frac{v^2+2v+1-v^2+2v-1}{(v+1)^2}
=\frac{4v}{(v+1)^2}.
$$

Thus $dh/du=1-h^2$. Returning to $u=c(t+kt^3)$, differentiate $t^3=t\cdot t^2$ to get $t^2+2t^2=3t^2$. Therefore $du/dt=c(1+3kt^2)$. Combine the paths through the outer product.

$$
\begin{aligned}
\widetilde G(t)&=\tfrac12 t[1+h(u)],\\
\widetilde G'(t)&=\tfrac12[1+h(u)]+\tfrac12 t\,\frac{dh}{du}\frac{du}{dt}\\
 &=\tfrac12[1+h(u)]+\tfrac12 t(1-h(u)^2)c(1+3kt^2).
\end{aligned}
$$

The approximation has slope $1/2$ at zero because $h(0)=0$ and the second term contains $t$. At $t=1$ the slope is about $1.082964$. Using unrounded inputs, the exact slope is about $1.083315$. In Section 7 we will test both the outputs and the derivatives across an interval.

<!-- page -->

### 5.6 From sigmoid to SiLU

Write $p=\sigma(t)=(1+e^{-t})^{-1}$. Use the reciprocal rule from the last page. Differentiating $e^{-t}$ contributes a minus sign from the exponent.

$$
\begin{aligned}
p'&=-(1+e^{-t})^{-2}(-e^{-t})
=\frac{e^{-t}}{(1+e^{-t})^2},\\
1-p&=\frac{1+e^{-t}-1}{1+e^{-t}}
=\frac{e^{-t}}{1+e^{-t}},\\
p(1-p)&=\frac{1}{1+e^{-t}}\frac{e^{-t}}{1+e^{-t}}=p'.
\end{aligned}
$$

Multiply $t$ by $p$ and apply the product rule.

$$
\begin{aligned}
S(t)&=tp,\\
S'(t)&=p+tp'=p+tp(1-p)=p[1+t(1-p)].
\end{aligned}
$$

At $t=-1$ this gives $p[1-(1-p)]=p^2\approx0.072329$. At $t=-2$, the bracket is $1-2(1-p)=2p-1$, which is negative because $p=\sigma(-2)<1/2$. Thus SiLU also has a dip, farther left than GELU’s.

**Find the minimum.** Because $p>0$, the derivative vanishes exactly when $1+t(1-p)=0$. Multiplying numerator and denominator of $1-p$ by $e^t$ gives $1-p=1/(1+e^t)$. Solve for the root.

$$
1+\frac{t}{1+e^t}=0
\quad\Longleftrightarrow\quad
1+e^t+t=0.
$$

The expression on the right has derivative $e^t+1>0$ and increases from a negative value at $-2$ to a positive one at $-1$. There is just one crossing. Its sign is the sign of $S'$, so this crossing is a minimum. Bisection gives $t\approx-1.278465$ and $S(t)\approx-0.278465$.

At $t=0$ the derivative is $p[1+0]=1/2$. At $t=2$ both terms are positive and $S'(2)\approx1.090784$. The logistic fraction and the SiLU slope are different quantities.

<!-- page -->

### 5.7 Separate the two SwiGLU derivatives

Take one coordinate $z=T(a,b)=S(a)b$. First hold $b$ fixed. Then $b$ is a constant multiplier. Next hold $a$ fixed, so $S(a)$ is the constant. With $p=\sigma(a)$,

$$
\begin{aligned}
\frac{\partial z}{\partial a}&=bS'(a)=bp[1+a(1-p)],\\
\frac{\partial z}{\partial b}&=S(a)\frac{db}{db}=S(a)=ap.
\end{aligned}
$$

Let $q=\partial L/\partial z$ be the derivative arriving from later operations. Multiply it by each partial derivative to send the signal back through both branches.

$$
\frac{\partial L}{\partial a}=qbS'(a),\qquad
\frac{\partial L}{\partial b}=qS(a).
$$

These derivatives have different reasons to vanish. Use $S(0)=0$ and $S'(0)=1/2$ to check the three special cases.

| Inputs | Product $z$ | Gate signal | Value signal |
|:--|--:|:--|:--|
| $a=0,\ b\ne0$ | 0 | $qb/2$ | 0 |
| $a\ne0,\ b=0$ | 0 | 0 | $qS(a)$ |
| $a=b=0$ | 0 | 0 | 0 |

For example, the gate at $a=0$ can receive a nonzero signal if $q$ and $b$ are both nonzero. This answers the opening puzzle. An output of zero tells us very little about the next update unless we know why the product vanished.

**If the same input feeds both branches**, changing that input can change both factors. For scalar $x$ with $a=xu$ and $b=xv$ for fixed weights $u,v$, the total derivative is

$$
\begin{aligned}
\frac{dL}{dx}
&=\frac{\partial L}{\partial a}\frac{da}{dx}
 +\frac{\partial L}{\partial b}\frac{db}{dx}\\
&=qbS'(a)u+qS(a)v.
\end{aligned}
$$

The two contributions can reinforce or cancel each other. A test of one partial derivative alone cannot tell us the derivative along a path where both coordinates change.

<!-- page -->

### 5.8 Move the derivatives through the output matrix

We now compute the derivatives of a whole batch without drawing a separate arrow for each entry. Recall that $Y=ZW_o$ and that $D_{i\ell}=\partial L/\partial Y_{i\ell}$ is known. The output coordinate is

$$
Y_{i\ell}=\sum_{j=1}^k Z_{ij}(W_o)_{j\ell}.
$$

**One output weight.** The weight $(W_o)_{j\ell}$ influences column $\ell$ of $Y$ on every row. Its coefficient in row $i$ is $Z_{ij}$. Multiply by the derivative arriving at that output, then add across rows.

$$
\begin{aligned}
\frac{\partial L}{\partial (W_o)_{j\ell}}
&=\sum_{i=1}^n D_{i\ell}
\frac{\partial Y_{i\ell}}{\partial (W_o)_{j\ell}}
=\sum_{i=1}^n D_{i\ell}Z_{ij}\\
&=\sum_{i=1}^n(Z^\top)_{ji}D_{i\ell}
=(Z^\top D)_{j\ell}.
\end{aligned}
$$

The transpose swaps rows with columns, so $(Z^\top)_{ji}=Z_{ij}$. In matrix form $\nabla_{W_o}L=Z^\top D$. The product has shape $(k\times n)(n\times m)=k\times m$, the shape of $W_o$.

**One hidden product.** The entry $Z_{ij}$ influences all $m$ outputs of row $i$. Its coefficient in output $\ell$ is $(W_o)_{j\ell}$. This time we sum across output coordinates.

$$
\begin{aligned}
Q_{ij}
&=\frac{\partial L}{\partial Z_{ij}}
=\sum_{\ell=1}^m D_{i\ell}\frac{\partial Y_{i\ell}}{\partial Z_{ij}}\\
&=\sum_{\ell=1}^m D_{i\ell}(W_o)_{j\ell}
=\sum_{\ell=1}^m D_{i\ell}(W_o^\top)_{\ell j}.
\end{aligned}
$$

This is $Q=DW_o^\top$, with shape $(n\times m)(m\times k)=n\times k$. Each entry $Q_{ij}$ is exactly the scalar $q$ needed for one use of Section 5.7.

<!-- page -->

### 5.9 Split the products and rejoin at the input

Name the two derivative tables $P=\nabla_A L$ and $V=\nabla_B L$. The capital $V$ here holds derivatives with respect to the values, while $W_v$ holds the value weights. Each product uses just one gate and one value, so there is no sum in this step.

$$
P=Q\odot B\odot S'(A),\qquad V=Q\odot S(A).
$$

**Find both weight gradients.** In $A_{ij}=\sum_p X_{ip}(W_g)_{pj}$, the coefficient of gate weight $(W_g)_{pj}$ is $X_{ip}$. Every row uses this weight. The coefficient of $(W_v)_{pj}$ in $B_{ij}$ is also $X_{ip}$. Add the two sets of contributions separately.

$$
\begin{aligned}
\frac{\partial L}{\partial(W_g)_{pj}}
 &=\sum_{i=1}^n P_{ij}X_{ip}
 =\sum_{i=1}^n(X^\top)_{pi}P_{ij}=(X^\top P)_{pj},\\
\frac{\partial L}{\partial(W_v)_{pj}}
 &=\sum_{i=1}^n V_{ij}X_{ip}
 =\sum_{i=1}^n(X^\top)_{pi}V_{ij}=(X^\top V)_{pj}.
\end{aligned}
$$

Both results have shape $d\times k$. Averages already included in $D$ pass through these products. Dividing again would shrink the gradients.

**Find the input gradient.** Each input entry $X_{ip}$ affects all $k$ units through both branches. For the gate path its coefficient in $A_{ij}$ is $(W_g)_{pj}$, and for the value path its coefficient in $B_{ij}$ is $(W_v)_{pj}$. Sum over the affected units and paths.

$$
\begin{aligned}
\frac{\partial L}{\partial X_{ip}}
&=\sum_{j=1}^k P_{ij}(W_g)_{pj}+\sum_{j=1}^k V_{ij}(W_v)_{pj}\\
&=(PW_g^\top)_{ip}+(VW_v^\top)_{ip},\\
\nabla_XL&=PW_g^\top+VW_v^\top.
\end{aligned}
$$

Each term has shape $n\times d$. If $X$ came from an earlier layer, this sum is the derivative that layer receives. Keep all three weight matrices fixed until the calculation is complete.

<!-- page -->

### 5.10 Compare like sizes

A **parameter budget** is a limit on the number of stored adjustable quantities. Suppose the widths of the input and output are $d$ and $m$. Ignore biases. Let $h$ be the number of ordinary ReLU or GELU hidden coordinates and $k$ the number of SwiGLU products.

| Block | Input weights | Output weights | Total |
|:--|--:|--:|--:|
| Ordinary | $dh$ | $hm$ | $h(d+m)$ |
| SwiGLU | $dk+dk$ | $km$ | $k(2d+m)$ |

Each entry follows from multiplying the row and column counts of a matrix. For equal totals, solve

$$
k(2d+m)=h(d+m)
\quad\Longrightarrow\quad
k=h\frac{d+m}{2d+m}.
$$

The familiar factor of two thirds applies when $m=d$. Substitution gives $k=h(d+d)/(2d+d)=h(2d)/(3d)=2h/3$. This is the arithmetic behind reducing the hidden width when adding a second input projection. Implementations may then round the width or apply another multiplier.

For example, use $d=m=6$ and $h=12$. The ordinary count is $6(12)+12(6)=72+72=144$. At the same hidden width the gate would require $72+72+72=216$ weights. Instead choose $k=2(12)/3=8$. Its count is $6(8)+6(8)+8(6)=48+48+48=144$.

**What if the result is fractional?** A number of units must be an integer. Under a hard limit, round down to an allowable width, then recalculate the actual count. When $m\ne d$, use the full fraction. Exercise 5 works through this case with a width restriction.

> **What this comparison controls.** Equal counts give equal numbers of scalar weights. They do not ensure equal execution time, memory use during training or prediction quality. The gated block also computes a second table of hidden inputs and a product. Measure any resource on which a real decision depends.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — A tie before the first step

A model has one adjustable weight $w$, input $x=2$ and target $r=1$. Let $t=wx$, $y=f(t)$ and $L=(y-1)^2/2$. Use $w=0$ and learning rate $\eta=1/4$. Try ReLU, exact GELU and SiLU in turn.

**Step 1. Predict.** For every model $t=0(2)=0$ and $y=f(0)=0$. The initial cost is $(0-1)^2/2=1/2$. The derivative arriving at the activation is $y-1=-1$.

**Step 2. Differentiate.** The input multiplier is $\partial t/\partial w=2$, so the weight gradient is $(-1)f'(0)(2)$. For ReLU use its chosen backward multiplier 0. Both smooth functions have derivative $1/2$ at zero.

| Activation | Weight gradient | New weight | New $t$ |
|:--|:--|:--|:--|
| ReLU | $-1(0)2=0$ | $0-0/4=0$ | 0 |
| GELU | $-1(1/2)2=-1$ | $0-(-1)/4=1/4$ | $1/2$ |
| SiLU | $-1(1/2)2=-1$ | $0-(-1)/4=1/4$ | $1/2$ |

**Step 3. Evaluate the updated models.** At $t=1/2$, a normal area table gives $\Phi(1/2)\approx0.691462$. The sigmoid is $1/(1+e^{-1/2})\approx0.622459$. The next outputs and losses are

$$
\begin{aligned}
R(0)&=0,& L_R&=(0-1)^2/2=0.5,\\
G(1/2)&\approx0.345731,& L_G&\approx(0.345731-1)^2/2=0.214034,\\
S(1/2)&\approx0.311230,& L_S&\approx(0.311230-1)^2/2=0.237202.
\end{aligned}
$$

The smooth units made exactly the same first weight change. Their next predictions differ because a slope at a single point describes only local behavior. The ReLU unit stays at its starting weight on every repetition of this one-row experiment.

<!-- page -->

### Example 2 · Easy to medium — Which way is zero?

Suppose a model should output zero. It produces $G(-2)\approx-0.0455$. A colleague suggests moving the input toward zero. Let the input itself be the trainable scalar $t$, with $L(t)=G(t)^2/2$. What does gradient descent actually do?

**Step 1. Compute the local slope.** Use the negative tail area $\Phi(-2)\approx0.02275013$ and height $\phi(-2)\approx0.05399097$.

$$
\begin{aligned}
G(-2)&\approx(-2)(0.02275013)\approx-0.04550026,\\
G'(-2)&\approx0.02275013-2(0.05399097)\approx-0.08523181.
\end{aligned}
$$

**Step 2. Follow the two signs.** The derivative of $y^2/2$ with respect to $y$ is $y$. Here $y=G(t)$, so

$$
\begin{aligned}
L'(t)&=G(t)G'(t),\\
L'(-2)&\approx(-0.04550026)(-0.08523181)\approx0.00387807.
\end{aligned}
$$

**Step 3. Move and check.** Choose $\eta=1$. The new input is $-2-1(0.00387807)=-2.00387807$. It has moved **away** from zero. The new left-tail area is approximately $0.022542$. Multiplying by the new input gives an output near $-0.045171$.

$$
\begin{aligned}
L_{\rm old}&\approx(-0.04550026)^2/2\approx0.00103514,\\
L_{\rm new}&\approx(-0.04517054)^2/2\approx0.00102019.
\end{aligned}
$$

The output moved toward zero while the input moved farther away. Look at the negative half of the GELU curve again. The low point near $-0.752$ separates two ways to reduce the magnitude of a negative output. From $-2$ a small move to the left helps. From $-0.5$ the slope is positive, so a small move to the right helps. The exact zero at $t=0$ still gives the smallest possible loss.

<!-- page -->

### Example 3 · Medium — A gain that reverses the update

A SwiGLU coordinate receives $a=\ln3$ and $b=-2$. The derivative arriving at the product is $q=4$. Compute the product and both partial derivatives of the loss. Which input would increase under gradient descent?

**Step 1. Compute the sigmoid without rounding.** Put $r=\ln3$. Then $e^{-r}=1/3$, giving $p=1/(1+1/3)=3/4$. The gate’s gain is $S(r)=3r/4$. The output is

$$
z=S(r)b=\frac{3r}{4}(-2)=-\frac{3r}{2}\approx-1.647918.
$$

**Step 2. Compute the slope before multiplication by the value.**

$$
\begin{aligned}
S'(r)&=p+rp(1-p)\\
&=\tfrac34+r(\tfrac34)(1-\tfrac34)\\
&=\tfrac34+\tfrac{3r}{16}\approx0.955990.
\end{aligned}
$$

**Step 3. Send the derivative to the branches.** The derivative arriving at the gain is $qb=4(-2)=-8$. The derivative reaching the gate input must also pass through $S'$.

$$
\begin{aligned}
\frac{\partial L}{\partial a}
&=-8\left(\tfrac34+\tfrac{3r}{16}\right)=-6-\tfrac{3r}2
\approx-7.647918,\\
\frac{\partial L}{\partial b}
&=qS(r)=4(\tfrac{3r}4)=3r\approx3.295837.
\end{aligned}
$$

**Step 4. Interpret the signs.** If $a$ and $b$ themselves were independent parameters, a step of size $0.01$ would change them by approximately $+0.076479$ and $-0.032958$. Increasing $a$ increases the gain here, making a negative product more negative. Decreasing the already negative value also reduces the product. Both changes agree with $q>0$, which favors a smaller $z$ locally.

A positive derivative at the output need not give positive derivatives at both inputs. In a full network, the input projections add another stage between these signals and the weights.

<!-- page -->

### Example 4 · Medium to hard — Same printed output, opposite slopes

Test exact and approximate GELU at $t=-0.752$. A display showing only three decimal places reports $-0.170$ for both. Use more digits near the minimum because two terms in each derivative nearly cancel.

**Exact formula.** A numerical normal table gives $\Phi(t)\approx0.2260255294$ and $\phi(t)\approx0.3006854632$. Multiply and add.

$$
\begin{aligned}
G(t)&\approx-0.752(0.2260255294)=-0.1699711981,\\
G'(t)&\approx0.2260255294-0.752(0.3006854632)\\
&\approx0.2260255294-0.2261154684=-0.0000899390.
\end{aligned}
$$

**Approximate formula.** Squaring gives $0.565504$ and multiplying by $-0.752$ again gives $-0.425259008$. With $c=\sqrt{2/\pi}\approx0.79788456$,

$$
\begin{aligned}
u&=c[-0.752+0.044715(-0.425259008)]\approx-0.615181329,\\
h&=\tanh(u)\approx-0.547764083,\\
u'&=c[1+3(0.044715)(0.565504)]\approx0.858411712,\\
\widetilde G(t)&\approx\tfrac12(-0.752)(1-0.547764083)
\approx-0.170040705.
\end{aligned}
$$

Now compute the two terms in the slope.

$$
\begin{aligned}
\tfrac12(1+h)&\approx0.226117958,\\
\tfrac12 t(1-h^2)u'
&\approx(-0.376)(1-0.547764083^2)(0.858411712)\\
&\approx-0.225919280,\\
\widetilde G'(t)&\approx0.226117958-0.225919280=0.000198678.
\end{aligned}
$$

If $q=1$, an update to $t$ goes right for the exact formula and left for the approximation. Both slopes are tiny. The example shows how a small absolute difference can reverse a sign near a minimum. It gives no evidence of a large difference in the performance of a trained model.

<!-- page -->

### Example 5 · Hard — Trace all three weight matrices

Use the projections from Section 2.1. The output has one coordinate. Suppose the next calculation sends back $D=[1]$. This could arise from half squared error with the prediction one unit above the target.

$$
X=\begin{bmatrix}2&-1\end{bmatrix},\quad
W_g=\begin{bmatrix}1&0\\2&1\end{bmatrix},\quad
W_v=\begin{bmatrix}1&1\\-1&0\end{bmatrix},\quad
W_o=\begin{bmatrix}1\\1\end{bmatrix}.
$$

**Step 1. Keep the intermediate values.** Write $p=\sigma(-1)=1/(1+e)\approx0.26894142$. Then $S(-1)=-p$ and $S'(-1)=p^2$. Here and on the next page we write a single matrix row as a pair.

$$
\begin{aligned}
A&=(2-2,\ 0-1)=(0,-1),\\
B&=(2+1,\ 2+0)=(3,2),\\
S(A)&=(0,-p),\qquad S'(A)=(1/2,p^2),\\
Z&=(0\cdot3,-p\cdot2)=(0,-2p),\\
Y&=[0(1)+(-2p)(1)]=[-2p]\approx[-0.537883].
\end{aligned}
$$

**Step 2. Read the output path backward.** Each hidden coordinate contributes to the output with weight 1. The first output weight receives no derivative since its hidden product is zero.

$$
\nabla_{W_o}L=Z^\top D=\begin{bmatrix}0\\-2p\end{bmatrix}[1]
=\begin{bmatrix}0\\-2p\end{bmatrix},\qquad
Q=DW_o^\top=[1]\begin{bmatrix}1&1\end{bmatrix}=(1,1).
$$

**Step 3. Split the two paths.**

$$
\begin{aligned}
P&=(1,1)\odot(3,2)\odot(1/2,p^2)=(3/2,2p^2),\\
V&=(1,1)\odot(0,-p)=(0,-p).
\end{aligned}
$$

The first product contributed nothing to the output. Its gate input now receives a derivative of $3/2$. The factor of 3 that seemed to disappear in the forward pass has returned.

<!-- page -->

### Example 5 continued · Rejoin the paths

**Step 4. Form the input weight gradients.** Multiply the input column by each derivative row. One input example makes each entry a single product.

$$
\begin{aligned}
\nabla_{W_g}L
&=\begin{bmatrix}2\\-1\end{bmatrix}\begin{bmatrix}3/2&2p^2\end{bmatrix}
 =\begin{bmatrix}3&4p^2\\-3/2&-2p^2\end{bmatrix}\\
&\approx\begin{bmatrix}3&0.289318\\-1.5&-0.144659\end{bmatrix},\\
\nabla_{W_v}L
&=\begin{bmatrix}2\\-1\end{bmatrix}\begin{bmatrix}0&-p\end{bmatrix}
 =\begin{bmatrix}0&-2p\\0&p\end{bmatrix}\\
&\approx\begin{bmatrix}0&-0.537883\\0&0.268941\end{bmatrix}.
\end{aligned}
$$

**Step 5. Return a derivative to the input.** Transpose the original weight matrices, then multiply each by the corresponding derivative row from the left.

$$
\begin{aligned}
PW_g^\top
&=(3/2,2p^2)\begin{bmatrix}1&2\\0&1\end{bmatrix}\\
&=(3/2+0,\ 3+2p^2),\\
VW_v^\top
&=(0,-p)\begin{bmatrix}1&-1\\1&0\end{bmatrix}\\
&=(0-p,\ 0+0),\\
\nabla_XL&=(3/2-p,\ 3+2p^2)\approx(1.231059,3.144659).
\end{aligned}
$$

**Step 6. Check the first coordinate without matrices.** Increase $x_1$ by a small amount $\epsilon$. The gate inputs change by $(\epsilon,0)$ and the values by $(\epsilon,\epsilon)$. The first product changes by approximately $(3/2)\epsilon+0\epsilon$. The second changes by $0+(-p)\epsilon$. Adding gives $(3/2-p)\epsilon$, as predicted. Keeping just the gate branch would have returned 1.5 for the first derivative.

<!-- page -->

### Example 6 · Hard — Ten zero outputs in a row

Connect ten copies of a scalar unit in a chain. Write $u_0$ for the input and $u_j=f(u_{j-1})$ for the result after unit $j$. There are no biases, and every connecting weight equals 1. Start at $u_0=0$. Take the loss $L=(u_{10}-1)^2/2$.

**Step 1. Follow the zeros forward.** For any of our three scalar activations $f(0)=0$. If a unit receives zero it therefore sends zero to the next. Repeating gives $u_1=\cdots=u_{10}=0$. The loss is $1/2$ in every case and $\partial L/\partial u_{10}=0-1=-1$.

**Step 2. Take two backward steps.** For GELU and SiLU the slope at every intermediate value is $1/2$.

$$
\begin{aligned}
\frac{\partial L}{\partial u_9}
 &=\frac{\partial L}{\partial u_{10}}f'(u_9)=(-1)(1/2)=-1/2,\\
\frac{\partial L}{\partial u_8}
 &=\frac{\partial L}{\partial u_9}f'(u_8)=(-1/2)(1/2)=-1/4.
\end{aligned}
$$

**Step 3. Count the factors.** After $j$ backward steps the signal is $-(1/2)^j$. The next step multiplies by another $1/2$, giving $-(1/2)^{j+1}$. Ten steps bring us to

$$
\frac{\partial L}{\partial u_0}=-\frac1{2^{10}}=-\frac1{1024}\approx-0.000977.
$$

With the chosen ReLU convention, the very first backward multiplication gives $(-1)(0)=0$. Every later backward signal in that chain remains zero.

**Step 4. Change one assumption.** For the smooth functions let $u_j=f(2u_{j-1})$. The forward values are still zero. The local slope with respect to $u_{j-1}$ is $f'(0)2=(1/2)2=1$, so the input gradient is now $-1$. The activation’s slope is only one factor in a layer’s derivative. Chapter 14 explores the effect of weight scales in larger networks.

<!-- page -->

## 7. Python · Inspect a unit, then train a block

### 7.1 NumPy from scratch · Values

Run the blocks in order in one notebook. Use NumPy and CPU PyTorch, plus Matplotlib for the plots. The arrays hold ordinary 64-bit floating-point numbers. We will use finite, moderate inputs with absolute values at most 100 in the scalar tests. No training data needs to be downloaded.

NumPy’s `logaddexp(a, b)` evaluates $\ln(e^a+e^b)$ while avoiding a large intermediate exponential. Since $\ln\sigma(t)=-\ln(1+e^{-t})$, exponentiating the negative of `logaddexp(0, -t)` gives the sigmoid. The standard library’s `erfc` acts on a single number. `np.vectorize` applies it to each entry for convenience on these small arrays.

```python
import math
import numpy as np

erfc = np.vectorize(math.erfc, otypes=[float])

def cdf(t):
    t = np.asarray(t, dtype=float)
    return 0.5 * erfc(-t / math.sqrt(2))

def density(t):
    t = np.asarray(t, dtype=float)
    return np.exp(-0.5*t*t) / math.sqrt(2*math.pi)

def sigmoid(t):
    t = np.asarray(t, dtype=float)
    return np.exp(-np.logaddexp(0., -t))

def relu(t):
    return np.maximum(0., t)

def gelu(t):
    return t * cdf(t)

def silu(t):
    return t * sigmoid(t)

def swiglu(a, b):
    if np.shape(a) != np.shape(b):
        raise ValueError("Match gate and value shapes")
    return silu(a) * b
```

The product checks the shapes to prevent an accidental multiplication of every gate by every value. Pass numbers or floating-point NumPy arrays. Our reference implementation favors visible formulas over speed on large arrays.

<!-- page -->

### 7.2 NumPy · Slopes and signs

The ReLU routine below returns our training multiplier at the corner. In the SiLU derivative, $\sigma(-t)=1/(1+e^t)=1-\sigma(t)$. Evaluating the small tail directly avoids subtracting a number close to one from one.

```python
def d_relu(t):
    return (np.asarray(t) > 0).astype(float)

def d_gelu(t):
    return cdf(t) + t * density(t)

def d_silu(t):
    return sigmoid(t) * (1. + t * sigmoid(-t))

def gate_backward(a, b, q):
    if not (np.shape(a) == np.shape(b) == np.shape(q)):
        raise ValueError("Match gate, value and signal shapes")
    return q * b * d_silu(a), q * silu(a)

points = np.array([-2., -1., 0., 1., 2.])
print(" t       R       G       S      dR      dG      dS")
for t in points:
    row = (relu(t), gelu(t), silu(t),
           d_relu(t), d_gelu(t), d_silu(t))
    print(f"{t:2.0f}" + "".join(f"{z:8.4f}" for z in row))
da, db = gate_backward(0., 3., 1.)
print("at (0, 3)", float(da), float(db))
```

Expected output

```text
 t       R       G       S      dR      dG      dS
-2  0.0000 -0.0455 -0.2384  0.0000 -0.0852 -0.0908
-1  0.0000 -0.1587 -0.2689  0.0000 -0.0833  0.0723
 0  0.0000  0.0000  0.0000  0.0000  0.5000  0.5000
 1  1.0000  0.8413  0.7311  1.0000  1.0833  0.9277
 2  2.0000  1.9545  1.7616  1.0000  1.0852  1.0908
at (0, 3) 1.5 0.0
```

Compare the middle row’s three outputs with its three backward multipliers. The two smooth functions have identical first-order behavior there. At $-1$ their derivatives have opposite signs.

In the final line the upstream derivative is 1. Only the gate sees a signal. Change the inputs to $a=3$, $b=0$ and predict the two derivatives before running the line again.

<!-- page -->

### 7.3 NumPy · Compare the GELU formulas

Use the constants from Section 4.2. The variable `h` is the hyperbolic tangent and `du` is the derivative of its input with respect to `t`. Return both the approximate value and its own derivative.

```python
def approx_gelu(t):
    c, k = math.sqrt(2/math.pi), 0.044715
    u = c * (t + k*t**3)
    h = np.tanh(u)
    du = c * (1 + 3*k*t**2)
    value = 0.5 * t * (1 + h)
    slope = 0.5 * (1 + h) + 0.5 * t * (1 - h*h) * du
    return value, slope

grid = np.linspace(-5., 5., 10001)
approx, derivative = approx_gelu(grid)
for tag, exact, estimate in [
    ("value", gelu(grid), approx),
    ("slope", d_gelu(grid), derivative)
]:
    diff = np.abs(exact - estimate)
    print(tag, f"largest sampled error {diff.max():.8f}")

t = -0.752
a, da = approx_gelu(t)
print(f"exact  {gelu(t):.9f} {d_gelu(t):.9f}")
print(f"approx {a:.9f} {da:.9f}")
assert d_gelu(t) < 0 < da
```

Expected output

```text
value largest sampled error 0.00047324
slope largest sampled error 0.00086845
exact  -0.169971198 -0.000089939
approx -0.170040705 0.000198679
```

`linspace` includes both endpoints by default. The 10,001 positions form 10,000 intervals of length $10/10000=0.001$. The largest absolute difference found on this grid is a measurement on those points. Proving an upper bound on every real input would require a different argument.

Using relative error alone near a zero slope can be misleading. Dividing a tiny error by an even smaller reference value can produce a huge ratio. The last two lines expose both the magnitude and the sign.

<!-- page -->

### 7.3 continued · Locate both minima

An evenly spaced plot can hide the true turning point. We know from Sections 5.4 and 5.6 that each smooth slope changes sign once in a particular interval. Keep a left endpoint with negative slope and a right endpoint with nonnegative slope. At every midpoint, select the half that preserves this condition.

```python
def minimum_input(slope, left, right, rounds=40):
    if not (left < right and slope(left) < 0 <= slope(right)):
        raise ValueError("Need negative then nonnegative slope")
    for _ in range(rounds):
        middle = (left + right) / 2
        if slope(middle) < 0:
            left = middle
        else:
            right = middle
    return (left + right) / 2

g_min = minimum_input(d_gelu, -1., 0.)
s_min = minimum_input(d_silu, -2., -1.)
print(f"GELU  {g_min:.6f} {gelu(g_min):.6f}")
print(f"SiLU  {s_min:.6f} {silu(s_min):.6f}")
assert abs(d_gelu(g_min)) < 1e-11
assert abs(d_silu(s_min)) < 1e-11
```

Expected output

```text
GELU  -0.751792 -0.169971
SiLU  -1.278465 -0.278465
```

Each starting interval has width 1. One round gives width $1/2$, two rounds give $1/4$, and $j$ rounds give $2^{-j}$. In exact arithmetic the midpoint is at most half the final interval width from the root. With 40 rounds the distance is at most $2^{-41}\approx4.55\times10^{-13}$. Floating-point rounding eventually limits how far this argument can be taken in code.

The two output columns are the input at the minimum and the value there. Use them to check the dots in Section 3.1. A zero slope by itself need not identify a minimum. We used the change from negative to positive slope and our earlier analysis of the rest of each curve.

<!-- page -->

### 7.4 NumPy and Matplotlib · Draw the four comparisons

The top row plots values and slopes. For the ReLU slope, draw two separate horizontal segments so the plotting program never connects them across the jump. The bottom row varies one SwiGLU input at a time.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
values, slopes, gates, amounts = axes.flat
t = np.linspace(-4., 4., 801)

for name, f, df in [("ReLU", relu, d_relu),
                    ("GELU", gelu, d_gelu),
                    ("SiLU", silu, d_silu)]:
    line, = values.plot(t, f(t), label=name)
    color = line.get_color()
    if name == "ReLU":
        for mask in (t < 0, t > 0):
            slopes.plot(t[mask], df(t[mask]), color=color)
        slopes.plot([0, 0], [0, 1], "o", color=color,
                    markerfacecolor="white", label=name)
    else:
        slopes.plot(t, df(t), color=color, label=name)

a = np.linspace(-3., 3., 601)
b = np.linspace(-2., 2., 401)
for v in [-1, 1, 2]:
    gates.plot(a, swiglu(a, np.full_like(a, v)),
               label=f"b={v}")
for u in [-1, 0, 1]:
    amounts.plot(b, swiglu(np.full_like(b, u), b),
                 label=f"a={u}")

for ax, xlabel, ylabel in zip(
    axes.flat, ["t", "t", "a", "b"],
    ["Output", "Slope", "SwiGLU output", "SwiGLU output"]
):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.2)
    ax.legend()
fig.tight_layout()
plt.show()
```

`full_like` fills an array of the same shape as the varying input with a fixed value. Check the bottom right panel. The curve for $a=0$ should be horizontal at zero, and the other two lines should cross there.

<!-- page -->

### 7.5 NumPy · The whole SwiGLU calculation

Pass the three matrices as a tuple in gate, value, output order. Our functions take two-dimensional arrays, even for one example. The input and three weight arrays use the row convention from Section 4.

```python
def block(X, weights):
    Wg, Wv, Wo = weights
    if any(t.ndim != 2 or min(t.shape) == 0
           for t in (X, Wg, Wv, Wo)):
        raise ValueError("Use nonempty matrices")
    if (Wg.shape != Wv.shape or X.shape[1] != Wg.shape[0]
            or Wg.shape[1] != Wo.shape[0]):
        raise ValueError("Check projection widths")
    A, B = X @ Wg, X @ Wv
    Z = swiglu(A, B)
    return Z @ Wo, (X, A, B, Z, Wg, Wv, Wo)

def backward(D, saved):
    X, A, B, Z, Wg, Wv, Wo = saved
    if D.shape != (len(X), Wo.shape[1]):
        raise ValueError("Need one signal per output")
    Q = D @ Wo.T
    P, V = gate_backward(A, B, Q)
    dX = P @ Wg.T + V @ Wv.T
    return dX, (X.T @ P, X.T @ V, Z.T @ D)
```

The tuple `saved` keeps the forward quantities needed to compute derivatives. It holds references to the original arrays. Editing a weight in place between the two calls could change the answer. Later we will construct a fresh tuple of updated weights.

**Check the axes.** `@` multiplies matrices and sums over the shared dimension. `*` in the gate multiplies corresponding entries. `.T` transposes a two-dimensional array. The transpose of `Wo` first maps the final signals back to hidden coordinates. The transposes of `Wg` and `Wv` then take the separate branch signals back to the input.

The backward function receives `D` explicitly. It can therefore serve different losses, as long as we pass the derivative of the particular loss we actually used.

<!-- page -->

### 7.6 NumPy · Reproduce Example 5

Use an incoming gradient of one and compare every entry of the three weight gradients, including those that should be zero. Keep full precision in the tests. Rounding is for display.

```python
X1 = np.array([[2., -1.]])
W1 = (np.array([[1., 0.], [2., 1.]]),
      np.array([[1., 1.], [-1., 0.]]),
      np.ones((2, 1)))

def close(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, rtol=0., atol=tol)

Y1, saved1 = block(X1, W1)
dx1, grads1 = backward(np.ones_like(Y1), saved1)
p = 1 / (1 + math.e)
close(Y1, [[-2*p]])
close(dx1, [[1.5-p, 3+2*p*p]])
close(grads1[0], [[3., 4*p*p], [-1.5, -2*p*p]])
close(grads1[1], [[0., -2*p], [0., p]])
close(grads1[2], [[0.], [-2*p]])

for name, arr in zip(("Y", "dX", "dWg", "dWv", "dWo"),
                     (Y1, dx1, *grads1)):
    print(name, arr.round(6))
```

Expected output

```text
Y [[-0.537883]]
dX [[1.231059 3.144659]]
dWg [[ 3.        0.289318]
 [-1.5      -0.144659]]
dWv [[ 0.       -0.537883]
 [ 0.        0.268941]]
dWo [[ 0.      ]
 [-0.537883]]
```

The first column of `dWv` is zero. The first column of `dWg` has entries 3 and $-1.5$. Both statements trace back to a product whose gate is zero while its value is 3. If both columns vanish, look for an extra multiplication by the output of the gate.

<!-- page -->

### 7.7 NumPy · Check a rectangular block numerically

A square weight matrix can conceal a mistaken transpose. Use three input features, two hidden products and two outputs. Specify a target matrix $C$ and a loss averaged over all $N$ output entries. For a prediction matrix $Y$ with $n$ rows and $m$ columns, $N=nm$.

$$
L=\frac1{2N}\sum_{i=1}^n\sum_{\ell=1}^m(Y_{i\ell}-C_{i\ell})^2,
\qquad D_{i\ell}=\frac{2(Y_{i\ell}-C_{i\ell})}{2N}
=\frac{Y_{i\ell}-C_{i\ell}}{N}.
$$

Each derivative contains one term because the other entries are held fixed. `Y.size` is the number of entries. Use a **central difference**, the slope between parameter settings a small distance $\epsilon$ below and above the original value.

```python
X = np.array([[1., 0., -1.], [.5, 1., 0.],
              [0., -1., .5], [1., 1., 1.]])
target = np.array([[.5, -.5], [1., 0.],
                   [-.5, .5], [0., 1.]])
start = (np.array([[.5, -.5], [-1., .5], [0., 1.]]),
         np.array([[1., 0.], [.5, 1.], [-.5, .5]]),
         np.array([[1., -.5], [.5, 1.]]))

def evaluate(X, weights, target):
    Y, saved = block(X, weights)
    if Y.shape != target.shape:
        raise ValueError("Target shape must match predictions")
    residual = Y - target
    loss = .5 * np.mean(residual**2)
    dx, grads = backward(residual / Y.size, saved)
    return loss, Y, dx, grads
```

There are $4(3)=12$ input entries. The weights add $3(2)+3(2)+2(2)=16$ more. We can check all 28 derivatives with 56 evaluations. The input stays fixed during training, but verifying its derivative tests the two paths we added together.

<!-- page -->

### 7.7 continued · Perturb one entry at a time

The **numerical gradient** uses only the sampled costs. For one entry $w$, the distance between $w+\epsilon$ and $w-\epsilon$ is $2\epsilon$. Divide the cost difference by that distance.

```python
def differences(X, weights, target, eps=1e-5):
    arrays = (X, *weights)
    result = []
    for group, array in enumerate(arrays):
        estimate = np.zeros_like(array)
        for position in np.ndindex(array.shape):
            costs = []
            for shift in (eps, -eps):
                trial = [a.copy() for a in arrays]
                trial[group][position] += shift
                Y, _ = block(trial[0], trial[1:])
                costs.append(.5 * np.mean((Y - target)**2))
            estimate[position] = (costs[0] - costs[1])/(2*eps)
        result.append(estimate)
    return result

initial, _, dx, grads = evaluate(X, start, target)
numeric = differences(X, start, target)
for analytic, estimate in zip((dx, *grads), numeric):
    close(analytic, estimate, tol=1e-8)
print(sum(g.size for g in numeric), "entries checked")
print(f"initial cost {initial:.8f}")
```

Expected output

```text
28 entries checked
initial cost 0.11379940
```

`np.ndindex` visits every pair of row and column positions in a matrix. The list of copies ensures each evaluation starts from the same parameters. In particular, the second shift starts at the original entry, so it reaches $w-\epsilon$.

Take care with the step size. If it is large, the slope across the interval may differ significantly from the local derivative. If it is extremely small, the two rounded losses may become indistinguishable. For these data $10^{-5}$ gives agreement within our absolute tolerance of $10^{-8}$. This local test supplements the algebra.

<!-- page -->

### 7.8 NumPy · Take 60 training steps

Train all 16 weights. Use **full-batch** gradient descent, which computes a single gradient from the mean over all rows before each update. A **checkpoint** here records the parameters, cost, predictions and derivatives after a given number of updates.

```python
def train_np(X, weights, target, steps, rate):
    records = []
    for step in range(steps + 1):
        cost, Y, dx, grads = evaluate(X, weights, target)
        records.append((weights, cost, Y, dx, grads))
        if step < steps:
            weights = tuple(w - rate*g
                            for w, g in zip(weights, grads))
    return records

steps, rate = 60, .2
run = train_np(X, start, target, steps, rate)
for step in (0, 1, 2, 10, 30, 60):
    cost = run[step][1]
    print(f"step {step:2}  cost {cost:.7f}")
print("final predictions")
print(run[-1][2].round(4))
assert run[-1][1] < run[0][1]
```

Expected output

```text
step  0  cost 0.1137994
step  1  cost 0.1105181
step  2  cost 0.1083052
step 10  cost 0.0995926
step 30  cost 0.0899663
step 60  cost 0.0846712
final predictions
[[ 0.5471 -0.4311]
 [-0.0582  0.3255]
 [-0.2999  0.3928]
 [ 0.2546  0.9247]]
```

Record zero describes the starting point. The last iteration evaluates the weights after 60 updates and stops before changing them again. The same old weights supplied every derivative in one step. These details matter when two implementations disagree by one iteration.

Compare the final predictions with the four target rows. A lower average cost does not imply that every element equals its target. This experiment checks the mechanics of training. The four examples were used to set the weights, so their loss gives no independent estimate of performance on new inputs.

<!-- page -->

### 7.9 PyTorch · Use the library functions as independent checks

A **tensor** is a multidimensional array. With `requires_grad=True`, PyTorch tracks operations on a tensor so **automatic differentiation** can compute derivatives from the recorded operations. We use 64-bit CPU tensors to keep rounding errors small.

The four library functions below act separately on each entry. For a list of inputs $t_j$, differentiate the scalar sum $\sum_j f(t_j)$ with respect to each entry. Only $f(t_j)$ depends on $t_j$, so the derivative at position $j$ is exactly $f'(t_j)$, or the library’s chosen backward multiplier at a corner.

```python
import torch
from torch import nn
import torch.nn.functional as F

def tensor(array, grad=False):
    return torch.tensor(array, dtype=torch.float64,
                        device="cpu", requires_grad=grad)

def as_np(tensor_value):
    return tensor_value.detach().numpy()

def compare(fn, expected, slopes):
    t = tensor(grid, grad=True)
    out = fn(t)
    derivative, = torch.autograd.grad(out.sum(), t)
    close(as_np(out), expected)
    close(as_np(derivative), slopes)

compare(F.relu, relu(grid), d_relu(grid))
compare(F.gelu, gelu(grid), d_gelu(grid))
compare(F.silu, silu(grid), d_silu(grid))
compare(lambda t: F.gelu(t, approximate="tanh"),
        approx, derivative)
print("4 functions checked at", grid.size, "positions each")
```

Expected output

```text
4 functions checked at 10001 positions each
```

The trailing comma in `derivative, = ...` extracts one result from a tuple. The name inside `compare` is local to that function. The last call passes the NumPy derivative array from Section 7.3. `detach` lets us inspect a tensor without making the conversion part of the derivative calculation.

The test includes zero. That comparison checks the agreed ReLU convention. A symmetric numerical difference across the same corner would give $1/2$.

<!-- page -->

### 7.10 PyTorch · Build the two branches

A **module** is a reusable computation that can own trainable weights. Registering the three projections as attributes of `nn.Module` lets the optimizer discover their parameters. The `forward` method describes what happens when we call the model.

```python
class GatedBlock(nn.Module):
    def __init__(self, weights):
        super().__init__()
        Wg, Wv, Wo = weights

        def projection(W):
            d, k = W.shape
            layer = nn.Linear(d, k, bias=False,
                              dtype=torch.float64)
            with torch.no_grad():
                layer.weight.copy_(tensor(W.T))
            return layer

        self.gate = projection(Wg)
        self.value = projection(Wv)
        self.out = projection(Wo)

    def forward(self, x):
        a = self.gate(x)
        b = self.value(x)
        return self.out(F.silu(a) * b)

    def matrices(self, gradients=False):
        for layer in (self.gate, self.value, self.out):
            w = layer.weight
            yield as_np(w.grad if gradients else w).T

model = GatedBlock(start)
print("weights", sum(w.numel() for w in model.parameters()))
print("output shape", tuple(model(tensor(X)).shape))
```

Expected output

```text
weights 16
output shape (4, 2)
```

`nn.Linear` stores the weights of each output unit as a row. Its operation is $x$ times the transpose of the stored matrix, so we copy $W^\top$ into it. `torch.no_grad()` suppresses derivative recording while initializing the weights. The `matrices` method returns the original orientation, one matrix at a time. This matters for both the weights and their gradients.

The model uses `F.silu` for one branch. The library function `F.glu` would use a sigmoid gate and a different input layout. It implements a different operation.

<!-- page -->

### 7.11 PyTorch · Compare all 61 checkpoints

The **optimizer** updates weights from the derivatives stored in `.grad`. Choose `SGD`, short for stochastic gradient descent, with no extra update terms. We give it all four rows on each step, so here it performs the same full-batch update as NumPy.

Calling `backward` on a scalar cost fills the derivatives. They accumulate by default. Clear the weight derivatives each time and create a fresh input tensor to collect just that step’s input derivatives.

```python
opt = torch.optim.SGD(model.parameters(), lr=rate)
C = tensor(target)
for step, record in enumerate(run):
    weights, cost, Y, dx, grads = record
    opt.zero_grad(set_to_none=True)
    xt = tensor(X, grad=True)
    pred = model(xt)
    loss = .5 * (pred - C).square().mean()
    loss.backward()

    close(as_np(pred), Y)
    close(loss.item(), cost)
    close(as_np(xt.grad), dx)
    for a, b in zip(model.matrices(), weights):
        close(a, b)
    for a, b in zip(model.matrices(gradients=True), grads):
        close(a, b)

    if step < steps:
        opt.step()

print(len(run), "checkpoints agree")
print(f"final cost {loss.item():.7f}")
```

Expected output

```text
61 checkpoints agree
final cost 0.0846712
```

The optimizer receives `model.parameters()`, so computing `xt.grad` never changes the four input rows. The final call to `backward` checks derivatives without triggering a further weight update.

**Read the second prediction closely.** Its first coordinate is still negative even though the target is 1. Both implementations agree on this error. Agreement verifies the calculation, while the target tells us how well this particular training run fitted the data.

<!-- page -->

### 7.12 PyTorch · Why two projections may look like one

Some programs store $W_g$ and $W_v$ next to one another in one wide matrix. **Concatenation** joins the columns to form $[W_g\ W_v]$, which has $d$ rows and $2k$ columns. Multiplication works one column at a time, so

$$
X[W_g\ W_v]=[XW_g\ \ XW_v]=[A\ \ B].
$$

We can calculate both tables together, split the result into equal parts and recover the same network. The code below assumes the first half contains the gate inputs.

```python
with torch.no_grad():
    xt = tensor(X)
    gate, value, out = tuple(model.matrices())
    wide = torch.cat((tensor(gate), tensor(value)), dim=1)
    pair = xt @ wide
    a, b = pair.chunk(2, dim=-1)
    packed = (F.silu(a) * b) @ tensor(out)
    wrong = (F.silu(b) * a) @ tensor(out)
    close(as_np(packed), as_np(model(xt)))
    print("packed shape", tuple(pair.shape))
    print("swapping changes the answer",
          not torch.allclose(wrong, packed))
```

Expected output

```text
packed shape (4, 4)
swapping changes the answer True
```

`dim=1` joins columns of the two-dimensional weight matrices. `dim=-1` selects the last dimension of the output to split. Each hidden row of length four becomes two rows of length two, aligned by column.

Why can swapping change the result if multiplication is commutative? For one coordinate the intended product is $ab\sigma(a)$ and the swapped product is $ab\sigma(b)$. Their difference is $ab[\sigma(a)-\sigma(b)]$. If either input is zero or the inputs are equal, the mistake is invisible. Include unequal, nonzero gate and value inputs in a test.

<!-- page -->

## 8. Common mistakes

### 8.1 Mistaking a value for a derivative

**“The gate is closed, so it cannot learn.”** At $a=0$ and $b=3$, the product is zero, yet $\partial T/\partial a=3/2$. At $a=3$ and $b=0$, it is the other branch that receives a signal. Inspect the two factors and the upstream derivative before diagnosing a zero product.

**“The output was scaled down, so the gradient must shrink.”** At $t=1$, GELU multiplies the input by about 0.841. Its derivative is about 1.083. One number describes the gain at the current input. The other includes how the gain changes. In a plot of a function through the origin, compare the slope of the line from the origin to the point with the slope of the tangent at the point.

**“A sigmoid inside the gate makes it a probability.”** The fraction $\sigma(a)$ is between zero and one. The coefficient applied to $b$ is $a\sigma(a)$, which can be negative or greater than one. At $a=2$ and $b=5$ the result is about $1.761594(5)=8.80797$. A rule that clips this result to 5 would change the model.

**“A negative derivative means the code is wrong.”** A decreasing activation can convert a positive upstream signal into a negative parameter gradient. At $t=-1$ a negative slope is expected for exact GELU. Try two close inputs either side of the point to check the direction of the change.

**“One negative ReLU input kills the unit.”** A unit that is inactive on one row may be active on another. Check the distribution of its preactivations across the whole batch. If the features feeding the unit change during training, previously inactive rows can move into its positive region. Exercise 1 gives a three-row example with shared weights.

**“All the smooth alternatives preserve every signal.”** The smooth curves have minima with zero slope. On the far negative side their slopes can be extremely small. Even repeated slopes of $1/2$ reduce a derivative by a factor of 1,024 over ten identical stages.

<!-- page -->

### 8.2 Testing the wrong calculation

**Check the GELU setting.** A saved model may specify the tanh approximation. Testing its forward values against exact GELU will show small systematic errors. Compare the code that defines the function before increasing the numerical tolerance. If a hand-coded backward pass uses the exact formula while the forward pass uses tanh, the pair describes two different functions.

**Separate the corner from ordinary points.** A central difference of ReLU at $t=0$ gives $[R(\epsilon)-R(-\epsilon)]/(2\epsilon)=\epsilon/(2\epsilon)=1/2$ for $\epsilon>0$. One-sided slopes give 0 and 1. Check the chosen convention at the corner directly. Perform smooth derivative tests away from it.

**Keep both branches.** An implementation of `F.silu(x)` returns the scalar activation applied entry by entry. A SwiGLU block also needs a second projected value, a product and, in our design, an output projection. Check whether “hidden size” refers to the number of products or the width before splitting a packed array.

**Check the reduction in a loss.** In the training example, four rows and two outputs give eight squared differences. Half the mean squared error divides their sum by 16. Differentiating cancels the factor of two, leaving a divisor of 8. A program that sums outputs and averages only over rows returns gradients twice as large.

**Use asymmetric tests.** Two identical projection matrices hide a branch swap. A one-row batch can hide incorrect summation over examples. An all-zero input can hide nearly everything. Try a nonsquare matrix, unequal branches, mixed signs and a batch containing more than one row.

**Inspect the input derivative.** It is possible to calculate the three weight gradients correctly and forget one contribution to the input. In that case an isolated block may appear to train normally, but a layer before it will learn from an incomplete signal. Compare the input derivative with a small change in an actual input coordinate.

> **A quick debugging routine.** Save the input, gate input, value, product and output of one forward pass. Compare those arrays in order. Start the backward comparison with the same arriving derivative. Stop at the first disagreement and test that operation by itself.

<!-- page -->

## 9. Ten exercises

Use $R(t)=\max(0,t)$ with backward multiplier zero at $t=0$. Write $G(t)=t\Phi(t)$ for exact GELU, where $\Phi$ and $\phi$ are the standard normal cumulative distribution function and density. Use $\sigma(t)=1/(1+e^{-t})$, $S(t)=t\sigma(t)$ and $T(a,b)=S(a)b$. In $T$, $a$ is the gate input and $b$ is the value.

The [full solutions](#solutions-to-the-ten-exercises) follow the mini project.

### Easy · Read the output and the local slope

**1. A quiet row wakes up.** Three rows share a weight $w$ and bias $c$. The output on row $i$ is $h_i=R(wx_i+c)$. Start at $w=1$, $c=0$. The table gives the derivative of the loss $L$ with respect to each output, including any averaging.

| Row $i$ | Input $x_i$ | $\partial L/\partial h_i$ |
|:--:|--:|--:|
| 1 | $-2$ | 1 |
| 2 | 0 | $-4$ |
| 3 | 3 | 2 |

Find the three outputs and both parameter gradients. Take a simultaneous gradient descent step of size $1/4$ and recompute the outputs. Which row turns positive despite sending no gradient to the parameters?

**2. Which way does the curve go?** Use $\Phi(1)\approx0.841345$ and $\phi(1)\approx0.241971$. The standard normal density is symmetric about zero. Find $G(-1)$, $G(1)$ and both slopes. Estimate the change in each output if its input increases by $0.01$. Where does a positive input change cause a negative output change?

**3. Swapped wires.** Let $r=\ln3$. Compare $T(-r,r)$ with $T(r,-r)$ exactly. Which has greater absolute value and by what factor? Would a test using only pairs $(t,t)$ catch an accidental exchange of the two input wires?

<!-- page -->

### Medium · Trace a design decision

**4. A coin flip in the hidden layer.** A random switch $M$ equals 1 with probability $p=\Phi(t)$ and 0 otherwise. Compare the random output $U=Mt$ with the fixed output $G(t)$. For a target $y$ use loss $\ell(u)=(u-y)^2/2$.

Show that the two outputs have the same mean. Find the difference between the expected random loss and the fixed loss for general $t,y$. Compute both losses at $t=1$, $y=1/2$. In this question an expected loss is the sum of the two possible losses weighted by their probabilities.

**5. The width must fit.** A bias-free layer sends 12 inputs through 20 GELU units to 8 outputs. Its parameter count is the entire budget for a replacement SwiGLU layer. Both gate and value projections read the same 12 inputs. The hidden width must be a positive multiple of four.

Find the largest permitted width and the number of unused parameters. For five input rows, give the shapes for computing both branches in one matrix multiplication, then splitting and combining them. Recalculate the maximum width if each of the three new projections also needs a bias per output, with the budget unchanged.

**6. A missing derivative.** Only $a$ is trainable. Set $b=3$, $z=T(a,b)$ and $L=(z-1)^2/2$. Start at $a=-2$. A programmer evaluates $z$ correctly but treats $\sigma(a)$ as a constant during differentiation. Calculate the true and mistaken derivatives of $L$ with respect to $a$. Which way does each update move $a$? Check the new loss for both steps at learning rate $0.1$.

**7. Two zero outputs.** A bias-free SwiGLU layer has one hidden coordinate. Let $r=\ln3$ and use

$$
X=\begin{bmatrix}1&1\\1&-1\end{bmatrix},\quad
W_g=\begin{bmatrix}r/2\\r/2\end{bmatrix},\quad
W_v=\begin{bmatrix}1\\-1\end{bmatrix},\quad W_o=[2].
$$

Take $A=XW_g$, $B=XW_v$, $Z=S(A)\odot B$, $Y=ZW_o$. Here $\odot$ multiplies matching entries. Minimize $L=((Y_1-1)^2+(Y_2+1)^2)/2$, where $Y_i$ is row $i$’s single prediction. Find all weight gradients. Explain how the two examples teach different branches. Take one simultaneous step of size $1/8$ and compute both new predictions.

<!-- page -->

### Hard · Test a claim about learning

**8. Can zero gradients hide a better solution?** Fit $z=T(a,b)$ to the target 1 by minimizing $L(a,b)=(z-1)^2/2$. Start with both real parameters at zero.

Show that both gradients vanish and that changing either parameter alone leaves the loss unchanged. Prove that the origin is a **saddle point**, a stationary point with both larger and smaller losses arbitrarily close by. Try $(a,b)=(u,u)$ and $(u,-u)$ for $0<u<1$. Find a pair with zero loss. If you restart at $(0,1)$, compute one step with learning rate 1 and test whether it lowers the loss.

**9. Match the bend near zero.** Consider a fast substitute $F_k(t)=t\sigma(kt)$ for GELU, with a constant $k>0$. The first derivative gives the slope. The second derivative measures how quickly that slope changes.

Show that every $k$ gives the same value and first derivative as $G$ at zero. Choose $k$ to match the second derivative there as well. Compare the resulting approximation with $k=1.702$ at $t=1$. Does the closer match near zero ensure a smaller error at 1?

**10. What happens to the mean?** Let $Z$ here denote a single standard normal random variable with density $\phi(z)=e^{-z^2/2}/\sqrt{2\pi}$. For $s>0$, the input $sZ$ has mean zero. Its expected output under a function $f$ is

$$
\mathbb E[f(sZ)]=\int_{-\infty}^{\infty}f(sz)\phi(z)\,dz.
$$

Derive the mean outputs of ReLU and exact GELU as functions of $s$. Compare them at $s=1$. Find the ratio of the GELU mean to the ReLU mean as $s$ approaches zero from above and as $s$ grows without bound.

You may use $\phi'(z)=-z\phi(z)$, $\Phi'(z)=\phi(z)$ and the fact that a probability density integrates to 1. For GELU try integration by parts, the product rule written as $\int u v'\,dz=uv-\int u'v\,dz$.

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Two questions.** What does a unit output? How does that output change when we move its input? Given an arriving derivative $q$, multiply by the local slope to pass the derivative through a single-input unit. Sum the contributions from different paths to a shared input.

| Rule | Output | Backward multiplier |
|:--|:--|:--|
| ReLU | $\max(0,t)$ | $\mathbf1[t>0]$ by convention |
| Exact GELU | $t\Phi(t)$ | $\Phi(t)+t\phi(t)$ |
| SiLU | $t\sigma(t)$ | $\sigma(t)[1+t(1-\sigma(t))]$ |

Here $\Phi$ is standard normal area, $\phi$ its density and $\sigma(t)=1/(1+e^{-t})$. ReLU has no derivative at zero. GELU and SiLU both have slope $1/2$ there. The smooth functions can have negative slopes and slopes above 1. The derivative of a product includes the change in each factor.

**SwiGLU.** For gate input $a$, value $b$ and $S(t)=t\sigma(t)$,

$$
z=S(a)b,\qquad \partial L/\partial a=qbS'(a),\qquad
\partial L/\partial b=qS(a),\qquad q=\partial L/\partial z.
$$

At $a=0$ the product is zero and the gate can still receive $qb/2$. At $a=b=0$ neither branch receives a first derivative through this product.

**A batch.** Compute $A=XW_g$, $B=XW_v$, $Z=S(A)\odot B$, $Y=ZW_o$. With $D=\nabla_Y L$ and $Q=DW_o^\top$, put $P=Q\odot B\odot S'(A)$ and $V=Q\odot S(A)$. The weight gradients are $X^\top P$, $X^\top V$ and $Z^\top D$ respectively for $W_g,W_v,W_o$. The input receives $PW_g^\top+VW_v^\top$.

**Check the design.** For input width $d$, output width $m$ and no biases, $h$ ordinary hidden entries cost $h(d+m)$ weights. A gate with $k$ products costs $k(2d+m)$. Check the actual width, branch order and GELU variant before comparing two programs.

**Check the claim.** Equal predictions can mask different slopes. Equal training errors can mask different behavior on new data. The next experiment tests both ideas with a multiplication problem.

<!-- page -->

### Mini project · A meter that must multiply

Imagine a laboratory meter that takes two signed readings. The first measures a force along a straight track. The second measures velocity along the same track. We want the rate at which the force transfers energy, called **power**. In this one-dimensional example it equals force times velocity. Use numbers expressed in fixed units and call the readings $x_1,x_2$. Our target is $r=x_1x_2$.

We know the physical rule, so we can test a prediction anywhere we choose. In a real meter with reliable readings we could simply multiply them. Here we will deliberately give three small networks only four calibration examples.

| Force $x_1$ | Velocity $x_2$ | Required result |
|--:|--:|--:|
| $-1$ | $-1$ | 1 |
| $-1$ | 1 | $-1$ |
| 1 | $-1$ | $-1$ |
| 1 | 1 | 1 |

**Your task.** Build three candidate features using ReLU, exact GELU and SwiGLU. For each feature $H(x_1,x_2)$, keep the internal weights fixed and fit a single multiplier $\alpha$ so that $\hat r=\alpha H(x_1,x_2)$ matches the calibration data. Predict what will happen at $(1/2,1/2)$ and $(2,2)$ before running the evaluation.

**Decide how to test before fitting.** Use a grid with spacing $1/4$. The first group of new pairs is inside or on the square $[-1,1]^2$, excluding the four calibration corners. The second group lies in the larger square $[-2,2]^2$ but outside the first square. The second group tests **extrapolation**, predicting beyond the range of the fitted examples.

For each group report the **mean absolute error**, the sum of absolute differences divided by the number of pairs, and the **worst absolute error**, the largest such difference. Then explain why the curves separate.

> **Scope.** We choose the hidden features using knowledge of the problem. The only learned quantity in each candidate is the final multiplier. This is an experiment in what those features express. It cannot rank the three architectures on unrelated tasks.

<!-- page -->

### Mini project · Choose the hidden features

**Two ordinary networks.** Write $u=x_1+x_2$ and $v=x_1-x_2$. If the readings have the same sign, the sum tends to have the larger magnitude. With opposite signs, the difference tends to have the larger magnitude. To treat a number and its negative symmetrically, add the responses to both signs.

For either $f=R$ or $f=G$, write $E_f(t)=f(t)+f(-t)$ and define $H_f=E_f(u)-E_f(v)$. The four hidden inputs $(u,-u,v,-v)$ come from one matrix,

$$
(x_1,x_2)
\begin{bmatrix}1&-1&1&-1\\1&-1&-1&1\end{bmatrix}
=(x_1+x_2,-x_1-x_2,x_1-x_2,-x_1+x_2).
$$

Apply $f$ to the four entries. Weights $(1,1,-1,-1)$ on the results give $H_f$. For ReLU one of $t,-t$ is nonnegative and the other is nonpositive, so $E_R(t)=|t|$. For GELU, use $\Phi(-t)=1-\Phi(t)$.

$$
\begin{aligned}
E_G(t)&=t\Phi(t)+(-t)\Phi(-t)\\
      &=t\Phi(t)-t[1-\Phi(t)]=t[2\Phi(t)-1].
\end{aligned}
$$

**A gated network.** Since a gate can multiply features, try giving it the first reading as the gate input and the second reading as the value. One such product would retain a factor $\sigma(x_1)$. Use two gates with opposite inputs and the same value, then subtract.

$$
H_T=S(x_1)x_2-S(-x_1)x_2.
$$

To see the wiring explicitly, the two gate columns read $x_1$ and $-x_1$, while both value columns read $x_2$.

$$
W_g=\begin{bmatrix}1&-1\\0&0\end{bmatrix},\quad
W_v=\begin{bmatrix}0&0\\1&1\end{bmatrix},\quad
W_o=\begin{bmatrix}1\\-1\end{bmatrix}.
$$

The subscript $T$ identifies the gated candidate. Keep the difference of SiLU terms intact until you have tested the predictions.

<!-- page -->

### Mini project · Fit exactly one number

On the four calibration rows, write $H_i$ for a fixed feature and $r_i$ for the target. Minimize half the sum of squared errors. Differentiate each term, holding $H_i$ fixed.

$$
\begin{aligned}
L(\alpha)&=\tfrac12\sum_{i=1}^4(\alpha H_i-r_i)^2,\\
L'(\alpha)&=\tfrac12\sum_{i=1}^4 2(\alpha H_i-r_i)H_i\\
&=\alpha\sum_i H_i^2-\sum_i H_i r_i.
\end{aligned}
$$

Set $L'(\alpha)=0$. When at least one $H_i$ differs from zero the sum of squares is positive. Adding $\sum_i H_ir_i$ to both sides and dividing by $\sum_i H_i^2$ yields

$$
\alpha=\frac{\sum_i H_i r_i}{\sum_i H_i^2}.
$$

The derivative is an increasing straight line with slope $\sum_i H_i^2>0$, so the loss decreases before this root and increases after it. This establishes the minimum.

**Check by hand.** At the two equal-sign corners $u=\pm2$ and $v=0$. At the other two $u=0$ and $v=\pm2$. Since $E_f(0)=0$ and $E_f(-2)=E_f(2)$, the ordinary models have $H_i=E_f(2)r_i$. Write $c=E_f(2)$. All four $r_i^2=1$, so the fitted multiplier is $4c/(4c^2)=1/c$.

* ReLU gives $c=|2|=2$ and $\alpha_R=1/2$.
* GELU gives $c=2[2\Phi(2)-1]\approx2[2(0.97724987)-1]=1.90899948$, so $\alpha_G\approx0.523835$.
* For SwiGLU at $(1,1)$, $H_T=S(1)-S(-1)\approx0.731059+0.268941=1$. Swapping the sign of either reading reverses the sign of this feature. Thus its four values are the targets, giving $\alpha_T=4/4=1$.

All three fits agree at the corners. At $x_1=x_2=1/2$, the correct power is $1/4$. The ReLU prediction is already $|1|/2=1/2$. What about the other two?

<!-- page -->

### Mini project · Fit in NumPy

Continue the notebook from Section 7. The function `features` returns three columns in the order ReLU, GELU, SwiGLU. The output weights combine the ordinary hidden features by adding the first two responses and subtracting the other two.

```python
mix = np.array([[1., -1., 1., -1.],
                [1., -1., -1., 1.]])
read = np.array([1., 1., -1., -1.])
meter = (np.array([[1., -1.], [0., 0.]]),
         np.array([[0., 0.], [1., 1.]]),
         np.array([[1.], [-1.]]))

def features(X):
    t = X @ mix
    gated, _ = block(X, meter)
    return np.column_stack((relu(t) @ read,
                            gelu(t) @ read, gated[:, 0]))

def power(X):
    return X[:, 0] * X[:, 1]

cal = np.array([[-1., -1.], [-1., 1.],
                [1., -1.], [1., 1.]])
H, r = features(cal), power(cal)
den = (H*H).sum(axis=0)
assert (den > 0).all()
alpha = (H.T @ r) / den
print("multipliers", alpha.round(6))
print("largest calibration errors")
print(np.abs(H*alpha - r[:, None]).max(axis=0).round(8))
probes = np.array([[.5, .5], [2., 2.]])
print("predictions on the two probes")
print((features(probes) * alpha).round(6))
```

Expected output

```text
multipliers [0.5      0.523835 1.      ]
largest calibration errors
[0. 0. 0.]
predictions on the two probes
[[0.5      0.357616 0.25    ]
 [2.       2.095206 4.      ]]
```

The product `H.T @ r` gives one numerator per feature. `axis=0` sums down the four calibration rows for each column separately. A single multiplication by `alpha` uses the corresponding fitted number in each column. Freeze these three numbers before checking any new readings.

<!-- page -->

### Mini project · Separate familiar and larger readings

The short grid has nine levels per axis, hence $9^2-4=77$ new pairs after removing the four calibration rows. The full grid has 17 levels per axis, so $17^2-9^2=289-81=208$ pairs lie outside the short grid.

```python
levels = np.arange(-8, 9) / 4
pairs = np.array([(a, b) for a in levels for b in levels])
known = (np.abs(pairs) == 1).all(axis=1)
small = (np.abs(pairs) <= 1).all(axis=1)
inside = small & ~known
outside = ~small
assert (known.sum(), inside.sum(), outside.sum()) == (4, 77, 208)

predictions = features(pairs) * alpha
errors = np.abs(predictions - power(pairs)[:, None])
for name, mask in [("inside", inside), ("outside", outside)]:
    print(name, int(mask.sum()))
    for label, e in zip(("ReLU", "GELU", "SwiGLU"),
                        errors[mask].T):
        print(f"{label:7} mean {e.mean():.6f}"
              f"  worst {e.max():.6f}")
assert errors[:, 2].max() < 1e-12
```

Expected output

```text
inside 77
ReLU    mean 0.064935  worst 0.250000
GELU    mean 0.060333  worst 0.118264
SwiGLU  mean 0.000000  worst 0.000000
outside 208
ReLU    mean 0.600962  worst 2.000000
GELU    mean 0.464727  worst 1.904794
SwiGLU  mean 0.000000  worst 0.000000
```

The test `.all(axis=1)` requires both coordinates to pass. A mask selects rows where its condition is true. The symbol `~` takes the opposite Boolean value and `&` requires two conditions together. Thus `small & ~known` includes the edges of the small square and excludes the corners.

For the ReLU model, the worst error in the smaller group is 0.25. At $(2,2)$ its output is $|4|/2=2$, missing the target of 4 by 2. The gated network’s measured errors round to zero in both groups. We still need to decide whether this last finding is an accident of the grid.

<!-- page -->

### Mini project · Explain the curves

To look beyond the corners, follow the diagonal $x_1=x_2=t$ with $t\ge0$. The sum is $2t$ and the difference is zero. The target is $t^2$.

![All three fitted networks agree at t equal to one. The ReLU and GELU predictions separate from the true product and the SwiGLU curve for smaller and larger readings.](figures/ch12-calibration.svg)

For ReLU, multiply the hidden output $|2t|$ by $1/2$ to get $t$. For GELU, substitute the fitted multiplier and simplify.

$$
\hat r_G(t,t)=\frac{2t[2\Phi(2t)-1]}{2[2\Phi(2)-1]}
=t\frac{2\Phi(2t)-1}{2\Phi(2)-1}.
$$

At $t=1/2$, this gives $0.5(0.682689)/0.954500\approx0.357616$. At $t=2$ it gives about 2.095206. For large positive $t$ the fraction approaches a constant, while the target continues to grow quadratically.

The three models even differ in their slopes at the shared calibration point $t=1$. ReLU here gives 1. For GELU the numerator before scaling is $G(2t)+G(-2t)$, so its derivative is $2G'(2t)-2G'(-2t)$. At 1 this gives the fitted slope $2\alpha_G[G'(2)-G'(-2)]\approx2(0.523835)(1.085232+0.085232)\approx1.2263$. The correct slope is $2t=2$. These are derivatives along the diagonal, where **both** inputs move.

<!-- page -->

### Mini project · Prove the result and check it in PyTorch

For any real $t$, $\sigma(-t)=1-\sigma(t)$. Use this identity to remove the sigmoid factors in the difference of two SiLU outputs.

$$
\begin{aligned}
S(t)-S(-t)
&=t\sigma(t)-(-t)\sigma(-t)\\
&=t[\sigma(t)+\sigma(-t)]\\
&=t[\sigma(t)+1-\sigma(t)]=t.
\end{aligned}
$$

Thus $H_T=x_2[S(x_1)-S(-x_1)]=x_1x_2$ for all real inputs. The fitted $\alpha_T=1$ preserves this identity. Along the diagonal the output is exactly $t^2$ and has slope 2 at 1. This conclusion comes from the formula, beyond what even a very fine grid can establish.

Repeat the fit with PyTorch’s built-in activations and the module from Section 7.10. Use automatic differentiation to test the diagonal slopes. Index `j` selects a candidate column.

```python
device_model = GatedBlock(meter)

def torch_features(x):
    t = x @ tensor(mix)
    return torch.column_stack((
        F.relu(t) @ tensor(read), F.gelu(t) @ tensor(read),
        device_model(x)[:, 0]))

with torch.no_grad():
    Ht = torch_features(tensor(cal))
    alpha_t = (Ht.T @ tensor(r)) / (Ht*Ht).sum(dim=0)
    fitted = torch_features(tensor(pairs)) * alpha_t
    close(as_np(alpha_t), alpha)
    close(as_np(fitted), predictions)

for j, name in enumerate(("ReLU", "GELU", "SwiGLU")):
    t = tensor(1., grad=True)
    row = torch.stack((t, t)).reshape(1, 2)
    output = torch_features(row)[0, j] * alpha_t[j]
    slope, = torch.autograd.grad(output, t)
    print(name, f"slope {slope.item():.6f}")
```

Expected output

```text
ReLU slope 1.000000
GELU slope 1.226259
SwiGLU slope 2.000000
```

Both coordinates in `row` come from the same scalar `t`. PyTorch adds the two contributions automatically. Holding the second coordinate fixed would answer a different question.

<!-- page -->

### Mini project · Write the calibration report

A good report states what was adjustable, what data were used, which claims follow from testing and which follow from mathematics. Here is a compact example.

**Finding.** With one fitted multiplier per model, all three designs reproduced the four calibration readings. On 77 new pairs in the original range, their mean absolute errors were about 0.06494 for ReLU, 0.06033 for GELU and zero to displayed precision for SwiGLU. On 208 larger-range pairs, the first two errors rose to about 0.60096 and 0.46473. The SwiGLU construction still gave the product to numerical precision.

**Explanation.** The first two models use the difference between responses to a sum and a difference. These responses grow roughly linearly at large magnitudes. The last model has a multiplication built into its hidden features. Pairing opposite gate inputs cancels the sigmoid factors, leaving the required product. We selected that wiring deliberately.

**Limit.** A new set of trainable projections, different hidden widths or a new target could change the comparison. In particular, the fit never had to discover that the two gate inputs should be opposites. Four corner measurements alone cannot identify a unique rule between those measurements.

### A final test · Change one connection

What happens if the second gate receives $-2x_1$ instead of $-x_1$? Before fitting a new multiplier, compare the two calibration cases $(1,1)$ and $(-1,1)$. The changed feature is $x_2[S(x_1)-S(-2x_1)]$.

$$
\begin{aligned}
H(1,1)&\approx0.731059-(-0.238406)=0.969465,\\
H(-1,1)&\approx-0.268941-1.761594=-2.030535.
\end{aligned}
$$

The first row would need a multiplier of $1/0.969465$. The second needs $(-1)/(-2.030535)=1/2.030535$. Those numbers are different. A single multiplier cannot even recover all the calibration answers now. A product in the architecture creates an opportunity. The actual weights decide which relationship the model expresses.

<!-- page -->

## Solutions to the ten exercises

### 1. A quiet row wakes up

Write $t_i=wx_i+c$ for the input to ReLU. At the starting parameters $t_i=1x_i+0=x_i$. Let $d_i$ be 1 when $t_i>0$ and 0 otherwise. This includes the specified backward choice at the corner. Multiply each arriving derivative by $d_i$ to get the signal $g_i$ for $t_i$.

| Row | $t_i$ | $h_i=R(t_i)$ | $d_i$ | $g_i$ |
|:--:|--:|--:|--:|:--|
| 1 | $-2$ | 0 | 0 | $1(0)=0$ |
| 2 | 0 | 0 | 0 | $-4(0)=0$ |
| 3 | 3 | 3 | 1 | $2(1)=2$ |

The coefficient of $w$ in $t_i$ is $x_i$ and that of $c$ is 1. Sum the contributions because all rows use the same parameters.

$$
\begin{aligned}
\frac{\partial L}{\partial w}&=\sum_{i=1}^3 g_i x_i=0(-2)+0(0)+2(3)=6,\\
\frac{\partial L}{\partial c}&=\sum_{i=1}^3 g_i=0+0+2=2.
\end{aligned}
$$

Here the derivative symbols describe the chosen backward calculation. At a corner the ordinary derivative need not exist. Subtract one quarter of each result.

$$
w_{\rm new}=1-\tfrac14(6)=-\tfrac12,\qquad
c_{\rm new}=0-\tfrac14(2)=-\tfrac12.
$$

The next input to ReLU is $-x_i/2-1/2$. Row 1 gives $1-1/2=1/2$, row 2 gives $0-1/2=-1/2$ and row 3 gives $-3/2-1/2=-2$. ReLU returns $(1/2,0,0)$ in row order.

**Row 1 wakes up.** Its own contribution was zero. Row 3 changed the shared weight enough to reverse its sign. A zero signal from one example tells us very little about what the same unit will do after the batch update.

<!-- page -->

### 2. Which way does the curve go?

Reflection about zero leaves the density unchanged, giving $\phi(-1)=\phi(1)\approx0.241971$. The area to the left of $-1$ equals the area to the right of 1. Thus $\Phi(-1)=1-\Phi(1)\approx0.158655$.

Compute the values and use the product rule $G'(t)=\Phi(t)+t\phi(t)$.

$$
\begin{aligned}
G(-1)&\approx(-1)(0.158655)=-0.158655,\\
G(1)&\approx(1)(0.841345)=0.841345,\\
G'(-1)&\approx0.158655-0.241971=-0.083316,\\
G'(1)&\approx0.841345+0.241971=1.083316.
\end{aligned}
$$

For a small input change $\Delta t$, the output change is approximately $G'(t)\Delta t$. Using $\Delta t=0.01$ gives $-0.00083316$ at $-1$ and $0.01083316$ at 1. Near $-1$, increasing the input moves the output downward. Near 1 the output rises a little faster than the input. A positive multiplier $\Phi(t)$ can coexist with a negative slope because the multiplier itself changes.

### 3. Swapped wires

The natural logarithm reverses the exponential, so $e^r=3$ and $e^{-r}=1/3$. Substitute these into the sigmoid.

$$
\sigma(-r)=\frac{1}{1+3}=\tfrac14,\qquad
\sigma(r)=\frac{1}{1+1/3}=\tfrac34.
$$

The product of the two inputs is always $-r^2$ here. Which input reaches the sigmoid determines the remaining factor.

$$
T(-r,r)=(-r)\tfrac14 r=-\tfrac{r^2}{4},\qquad
T(r,-r)=r\tfrac34(-r)=-\tfrac{3r^2}{4}.
$$

The second absolute value divided by the first is $(3r^2/4)/(r^2/4)=3$. Exchanging the wires on $(t,t)$ gives the identical pair, so even a thousand such tests could miss the error. One unequal pair such as $(-r,r)$ catches it.

<!-- page -->

### 4. A coin flip in the hidden layer

**Compare the means.** With probability $p$ the random output is $t$. With probability $1-p$ it is zero. The mean is $pt+(1-p)0=pt=t\Phi(t)=G(t)$. A fixed quantity always equals its own mean.

**Average the losses.** For the random switch compute the loss separately on the two possible outputs. Expand each square.

$$
\begin{aligned}
\mathbb E[\ell(U)]
&=p\,\frac{(t-y)^2}{2}+(1-p)\frac{(0-y)^2}{2}\\
&=\tfrac12[p(t^2-2ty+y^2)+(1-p)y^2]\\
&=\tfrac12[pt^2-2pty+py^2+y^2-py^2]\\
&=\tfrac12[pt^2-2pty+y^2].
\end{aligned}
$$

For the fixed output, first average the signal and then square the error.

$$
\ell(G(t))=\tfrac12(pt-y)^2=\tfrac12[p^2t^2-2pty+y^2].
$$

Subtract. Both terms containing $y$ cancel.

$$
\mathbb E[\ell(U)]-\ell(G(t))
=\tfrac12(pt^2-p^2t^2)=\tfrac12p(1-p)t^2.
$$

All three factors $p$, $1-p$ and $t^2$ are nonnegative. For finite $t$, a standard normal variable has positive probability on either side of $t$, so $0<p<1$. Equality then requires $t=0$.

**At $t=1$ and $y=1/2$.** Either outcome, 0 or 1, lies exactly $1/2$ from the target. Both incur loss $(1/2)^2/2=1/8$, so the expected random loss is $0.125$. Exact GELU gives $G(1)\approx0.841345$. Its loss is

$$
\frac{(0.841345-0.5)^2}{2}
=\frac{0.341345^2}{2}\approx0.058258.
$$

The gap is approximately $0.125-0.058258=0.066742$. Matching a mean activation alone does not ensure the same training objective.

<!-- page -->

### 5. The width must fit

An input-to-hidden matrix with 12 inputs and 20 units has $12(20)=240$ weights. The output matrix adds $20(8)=160$. The budget is $240+160=400$ numbers.

**No biases.** At hidden width $k$, both $W_g$ and $W_v$ need $12k$ entries. The output matrix $W_o$ needs $8k$. The total is $12k+12k+8k=32k$. Dividing $32k\le400$ by 32 gives $k\le12.5$. The largest positive multiple of four that fits is 12. It uses $32(12)=384$ parameters and leaves $400-384=16$ unused.

**One multiplication.** Make a wider weight matrix by placing the gate columns first and the value columns second. Call it $C=[W_g\ W_v]$. Each column of $XC$ is the product of $X$ with that column of $C$. Consequently $XC=[XW_g\ XW_v]=[A\ B]$.

| Array or operation | Shape |
|:--|:--|
| Five inputs $X$ | $5\times12$ |
| Joined weights $C$ | $12\times24$ |
| Combined result $XC$ | $5\times24$ |
| First 12 columns $A$ and last 12 columns $B$ | $5\times12$ each |
| $Z=S(A)\odot B$ | $5\times12$ |
| $W_o$ | $12\times8$ |
| $Y=ZW_o$ | $5\times8$ |

The two branch outputs multiply entry by entry, leaving 12 hidden coordinates. Joining the weight matrices changes the organization of the computation while preserving every parameter.

**Add biases.** Now we need $k$ gate biases, $k$ value biases and eight output biases. The new condition is

$$
32k+2k+8\le400
\ \Longrightarrow\ 34k\le392
\ \Longrightarrow\ k\le392/34\approx11.53.
$$

At width 12 the total would be $34(12)+8=416$, too many. The preceding allowed width is 8. It uses $34(8)+8=280$ parameters and leaves $400-280=120$ unused.

<!-- page -->

### 6. A missing derivative

Put $p=\sigma(a)$. At $a=-2$, $p=1/(1+e^2)\approx0.119203$. The prediction is $z=3ap\approx3(-2)(0.119203)\approx-0.715218$. Differentiating the squared error gives $q=\partial L/\partial z=z-1\approx-1.715218$. The initial loss is approximately $1.470986$.

**Correct calculation.** A change to $a$ changes both factors of $a\sigma(a)$. The sigmoid derivative is $p(1-p)$. By the product rule,

$$
\begin{aligned}
\frac{dz}{da}
&=3[p+ap(1-p)]\\
&\approx3[0.119203-2(0.119203)(0.880797)]\\
&\approx-0.272353.
\end{aligned}
$$

The chain rule gives $\partial L/\partial a=q(dz/da)\approx(-1.715218)(-0.272353)\approx0.467144$. Descent decreases $a$.

**Mistaken calculation.** Freezing $p$ retains only $3p\approx0.357609$ for the prediction slope. Multiplying by $q$ gives approximately $-1.715218(0.357609)\approx-0.613377$. Descent with this value increases $a$.

For either proposed derivative $D$, compute $a_{\rm new}=-2-0.1D$. Then use the full formula $z_{\rm new}=3a_{\rm new}/(1+e^{-a_{\rm new}})$ and $L_{\rm new}=(z_{\rm new}-1)^2/2$. The table rounds after computing each column with full precision.

| Rule | $a_{\rm new}$ | $z_{\rm new}$ | $L_{\rm new}$ |
|:--|--:|--:|--:|
| Product rule | $-2.046714$ | $-0.702339$ | $1.448979$ |
| Frozen sigmoid | $-1.938662$ | $-0.731621$ | $1.499256$ |

The true step lowers the cost, while the missing term reverses the update and raises the cost. The programmer’s forward values were correct in both runs. This is a reason to test derivatives independently of predictions.

<!-- page -->

### 7. Two zero outputs

**Forward pass.** Multiply each row of $X$ by each weight column.

$$
A=\begin{bmatrix}r/2+r/2\\r/2-r/2\end{bmatrix}
=\begin{bmatrix}r\\0\end{bmatrix},\qquad
B=\begin{bmatrix}1-1\\1+1\end{bmatrix}
=\begin{bmatrix}0\\2\end{bmatrix}.
$$

Since $\sigma(r)=3/4$, we have $S(r)=3r/4$ and $S(0)=0$. The hidden products are $(3r/4)0=0$ and $0(2)=0$. Multiplying both by the output weight 2 gives $Y_1=Y_2=0$. The loss is $((-1)^2+1^2)/2=1$.

**Work back to the two branches.** Write $d_i=\partial L/\partial Y_i$. Differentiating the two squared terms gives $d_1=Y_1-1=-1$ and $d_2=Y_2+1=1$. The output weight derivative is $Z_1d_1+Z_2d_2=0(-1)+0(1)=0$. Since each $Y_i=2Z_i$, the arriving derivatives are $q_1=2d_1=-2$ and $q_2=2d_2=2$.

Use $\partial L/\partial A_i=q_i B_i S'(A_i)$ and $\partial L/\partial B_i=q_i S(A_i)$. The derivative $S'(0)=\sigma(0)+0\sigma'(0)=1/2$ will matter on row 2.

| Row | Gate input derivative | Value derivative |
|:--:|:--|:--|
| 1 | $(-2)0S'(r)=0$ | $(-2)(3r/4)=-3r/2$ |
| 2 | $2(2)(1/2)=2$ | $2(0)=0$ |

Row 1 has a nonzero gate multiplier and a zero value. Changing the value immediately changes the product. Row 2 has a zero gate multiplier and a nonzero value. Here it is the gate input that can move the product. A zero product tells us too little to decide which weights can learn.

<!-- page -->

### 7 continued · Update the weights together

**Weight derivatives.** Each weight multiplies one input coordinate. Multiply each branch’s derivative column by $X^\top$ to sum the input-weighted contributions of both examples.

$$
\begin{aligned}
\nabla_{W_g}L
&=\begin{bmatrix}1&1\\1&-1\end{bmatrix}
\begin{bmatrix}0\\2\end{bmatrix}
=\begin{bmatrix}0+2\\0-2\end{bmatrix}
=\begin{bmatrix}2\\-2\end{bmatrix},\\
\nabla_{W_v}L
&=\begin{bmatrix}1&1\\1&-1\end{bmatrix}
\begin{bmatrix}-3r/2\\0\end{bmatrix}
=\begin{bmatrix}-3r/2+0\\-3r/2-0\end{bmatrix}
=\begin{bmatrix}-3r/2\\-3r/2\end{bmatrix}.
\end{aligned}
$$

Subtract one eighth of each gradient. A tilde marks the updated weights and resulting values.

$$
\widetilde W_g=\begin{bmatrix}r/2-1/4\\r/2+1/4\end{bmatrix},\qquad
\widetilde W_v=\begin{bmatrix}1+3r/16\\-1+3r/16\end{bmatrix},\qquad
\widetilde W_o=[2].
$$

**Check the predictions.** The first row of $X$ adds the two entries of each column. The second takes their difference.

$$
\begin{aligned}
\widetilde A_1&=r/2-1/4+r/2+1/4=r,&
\widetilde B_1&=1-1+6r/16=3r/8,\\
\widetilde A_2&=r/2-1/4-r/2-1/4=-1/2,&
\widetilde B_2&=1+1+3r/16-3r/16=2.
\end{aligned}
$$

The two predictions become

$$
\begin{aligned}
\widetilde Y_1&=2(3r/4)(3r/8)=9r^2/16\approx0.678909,\\
\widetilde Y_2&=2S(-1/2)(2)=\frac{-2}{1+e^{1/2}}\approx-0.755081.
\end{aligned}
$$

Both predictions move toward their targets. Insert them into the original loss.

$$
\begin{aligned}
\widetilde L&\approx[(0.678909-1)^2+(-0.755081+1)^2]/2\\
&=[(-0.321091)^2+(0.244919)^2]/2\approx0.081542.
\end{aligned}
$$

The loss fell from 1 to about $0.082$ even though the output weight stayed fixed. Each example had a path through which it could improve.

<!-- page -->

### 8. Can zero gradients hide a better solution?

**Check the axes.** Since $S(0)=0$, setting $a=0$ gives $z=0$ for every $b$. Setting $b=0$ also gives $z=0$ for every $a$. Both axes therefore have the constant loss $(0-1)^2/2=1/2$. Differentiating along each axis at the origin gives zero.

We can also verify this by the chain rule. At the origin $z-1=-1$ and $S'(0)=1/2$, so

$$
\begin{aligned}
\frac{\partial L}{\partial a}&=(z-1)bS'(a)=(-1)0(1/2)=0,\\
\frac{\partial L}{\partial b}&=(z-1)S(a)=(-1)0=0.
\end{aligned}
$$

**Change both coordinates.** With $0<u<1$, put $p=u^2\sigma(u)$. Since $0<u^2<1$ and $0<\sigma(u)<1$, we have $0<p<1$.

- At $(u,u)$ the prediction is $p$. Now $0<1-p<1$, so the loss $(1-p)^2/2$ is less than $1/2$.
- At $(u,-u)$ the prediction is $-p$. Now $1+p>1$, so the loss $(1+p)^2/2$ exceeds $1/2$.

Each pair has distance $\sqrt{u^2+u^2}=\sqrt2\,u$ from the origin. We can make that distance arbitrarily small by shrinking $u$. Thus the origin is a saddle point. To achieve zero loss, choose $a=1$ and $b=1+e^{-1}$. Their prediction is $(1+e^{-1})/(1+e^{-1})=1$.

**Restart.** At $(0,1)$ the loss remains $1/2$, but the derivative for $a$ becomes $(-1)(1)(1/2)=-1/2$ and the second parameter still has zero derivative. A step of size 1 gives $(0-(-1/2),1-0)=(1/2,1)$. The prediction is $0.5/(1+e^{-0.5})\approx0.311230$. The loss falls to $(0.311230-1)^2/2\approx0.237202$.

<!-- page -->

### 9. Match the bend near zero

For any twice differentiable function $P$, write $f(t)=tP(t)$. Differentiate the product once and then differentiate both terms.

$$
\begin{aligned}
f'(t)&=P(t)+tP'(t),\\
f''(t)&=P'(t)+P'(t)+tP''(t)=2P'(t)+tP''(t).
\end{aligned}
$$

At zero, $f(0)=0$, $f'(0)=P(0)$ and $f''(0)=2P'(0)$. The terms multiplied by $t$ vanish. Apply these facts twice.

**Exact GELU.** Use $P(t)=\Phi(t)$. Half the standard normal density lies to the left of zero, so $\Phi(0)=1/2$. Its derivative is the density itself, giving $\Phi'(0)=\phi(0)=1/\sqrt{2\pi}$. Therefore

$$
G(0)=0,\quad G'(0)=1/2,\quad G''(0)=2/\sqrt{2\pi}.
$$

**Sigmoid substitute.** Use $P(t)=\sigma(kt)$. Here $P(0)=1/(1+e^0)=1/2$. The chain rule gives $P'(t)=k\sigma(kt)(1-\sigma(kt))$, so $P'(0)=k(1/2)(1-1/2)=k/4$. Thus

$$
F_k(0)=0,\quad F_k'(0)=1/2,\quad F_k''(0)=2(k/4)=k/2.
$$

Match the second derivatives by solving $k/2=2/\sqrt{2\pi}$. Multiply both sides by 2 to get $k=4/\sqrt{2\pi}\approx1.595769$.

**Check at 1.** Since $F_k(1)=1/(1+e^{-k})$, we can compare both choices with $G(1)\approx0.841345$.

| $k$ | $F_k(1)$ | Absolute error |
|:--|--:|--:|
| $4/\sqrt{2\pi}$ | 0.831426 | 0.009919 |
| 1.702 | 0.845796 | 0.004451 |

The second choice has the smaller error here. Matching more derivatives at zero controls local behavior. This example shows why we must still test the approximation over the inputs we expect to see.

<!-- page -->

### 10. What happens to the mean?

**ReLU.** Since $s>0$, negative $z$ gives zero and positive $z$ gives $sz$. Integrate only the positive half. The identity $\phi'(z)=-z\phi(z)$ converts the integrand to a derivative. In the bracket notation $[f(z)]_a^b$ we subtract the value at the lower endpoint from the value at the upper endpoint, taking limits at infinity.

$$
\begin{aligned}
\mathbb E[R(sZ)]
&=\int_0^\infty sz\phi(z)\,dz\\
&=-s\int_0^\infty\phi'(z)\,dz
=-s[\phi(z)]_0^\infty\\
&=-s(0-\phi(0))=\frac{s}{\sqrt{2\pi}}.
\end{aligned}
$$

We used $\phi(0)=1/\sqrt{2\pi}$ and $\phi(z)\to0$ as $z\to\infty$ because $e^{-z^2/2}\to0$.

**GELU.** Its multiplier $\Phi(sz)$ varies with the input. Write the expectation over the whole real line and again replace $z\phi(z)$ by $-\phi'(z)$.

$$
\mathbb E[G(sZ)]=s\int_{-\infty}^{\infty} z\Phi(sz)\phi(z)\,dz
=-s\int_{-\infty}^{\infty}\Phi(sz)\phi'(z)\,dz.
$$

For integration by parts choose $u=\Phi(sz)$ and $v=\phi(z)$. By the chain rule $u'=s\phi(sz)$. Apply the product rule $(uv)'=u'v+uv'$ and move the $u'v$ term across before integrating.

$$
\begin{aligned}
\mathbb E[G(sZ)]
 &=-s[\Phi(sz)\phi(z)]_{-\infty}^{\infty}
   +s\int_{-\infty}^{\infty}s\phi(sz)\phi(z)\,dz\\
 &=s^2\int_{-\infty}^{\infty}\phi(sz)\phi(z)\,dz.
\end{aligned}
$$

At either endpoint, $\phi(z)$ tends to zero and $0\le\Phi(sz)\le1$. Their product therefore tends to zero at both ends. This explains why the entire boundary term disappeared.

<!-- page -->

### 10 continued · Integrate the remaining density

Multiplying the densities adds their exponents. Put $c=\sqrt{1+s^2}$, which is positive.

$$
\begin{aligned}
\phi(sz)\phi(z)
&=\frac{e^{-s^2z^2/2}e^{-z^2/2}}{2\pi}
=\frac{e^{-(1+s^2)z^2/2}}{2\pi}\\
&=\frac{1}{\sqrt{2\pi}}\frac{e^{-(cz)^2/2}}{\sqrt{2\pi}}
=\frac{1}{\sqrt{2\pi}}\phi(cz).
\end{aligned}
$$

Change variables to $u=cz$. Then $du=c\,dz$, so $dz=du/c$. Positive $c$ leaves the limits at negative and positive infinity. The integral of the standard normal density is 1.

$$
\begin{aligned}
\mathbb E[G(sZ)]
&=\frac{s^2}{\sqrt{2\pi}}\int_{-\infty}^{\infty}\phi(cz)\,dz\\
&=\frac{s^2}{c\sqrt{2\pi}}\int_{-\infty}^{\infty}\phi(u)\,du
=\frac{s^2}{\sqrt{2\pi}\sqrt{1+s^2}}.
\end{aligned}
$$

**Compare.** At $s=1$ the ReLU mean is $1/\sqrt{2\pi}\approx0.398942$ and the GELU mean is $1/(\sqrt{2\pi}\sqrt2)=1/(2\sqrt\pi)\approx0.282095$. Both means are positive even though the original signal had mean zero.

Divide the GELU mean by the ReLU mean. Cancel the shared factor $s/\sqrt{2\pi}$ to obtain $s/\sqrt{1+s^2}$. As $s$ approaches zero from above, the numerator tends to zero and the denominator tends to 1. The ratio tends to zero. For large positive $s$, divide both numerator and denominator by $s$ to get $1/\sqrt{1+1/s^2}$. This tends to 1 as $s$ grows without bound.

> **Bridge to Chapter 13.** We have passed derivatives through a product, two projections and a shared input. Chapter 13 turns those steps into a general procedure. You will build backpropagation from scratch and check whether each parameter receives every contribution it should.
